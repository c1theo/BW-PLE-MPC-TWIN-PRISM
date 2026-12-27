"""Run the 12-branch BW-PLE-MPC-TWIN-PRISM closed-loop benchmark (26,880 live true-HF plant steps)."""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import json
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
from scipy.stats import wilcoxon

from ple_mpc_twin_engine import ClosedLoopController, DynamicsTwinModel
from ple_mpc_twin_physics import BRANCHES, step_plant_coarse, step_plant_hf, verify_all_12_branches

ROOT = Path(__file__).resolve().parent
DATA_NPZ = ROOT / "data" / "ple_mpc_twin_12branch_datasets.npz"
MANIFEST_PATH = ROOT / "data" / "manifest_ple_mpc_twin_sha256.json"
RESULTS_DIR = ROOT / "results"
SUMMARY_PATH = RESULTS_DIR / "ple_mpc_twin_prism_summary.json"
RUNS_PATH = RESULTS_DIR / "ple_mpc_twin_prism_runs.json"
REPLAY_NPZ = RESULTS_DIR / "ple_mpc_twin_prism_replay.npz"

CONTROLLERS: List[str] = [
    "BW_PLE_MPC_TWIN_PRISM",
    "Abl_NoConformalBarrier_MPC",
    "Abl_NoPhysicsAnchor_MPC",
    "Direct_GPR_MPC",
    "Direct_CatBoost_MPC",
    "Direct_MLP_MPC",
    "Coarse_Physics_MPC",
    "PID_Tuned",
]

PEN_MEAN_W = 25.0
PEN_PEAK_W = 5.0


def _rollout_episode(
    branch_name: str,
    ctrl: ClosedLoopController,
    x0: np.ndarray,
    y_ref: np.ndarray,
    d_seq: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    T = len(y_ref)
    ctrl.reset()
    x = x0.astype(float).copy()
    y_traj = np.zeros(T, dtype=float)
    u_traj = np.zeros(T, dtype=float)
    max_cons = 0.0
    for t in range(T):
        u_t = ctrl.act(x, y_ref[t : min(t + 3, T)])
        x, err = step_plant_hf(branch_name, x, u_t, float(d_seq[t]))
        max_cons = max(max_cons, err)
        y_traj[t] = float(x[0])
        u_traj[t] = float(u_t)
    return y_traj, u_traj, max_cons


def _episode_metrics(y_traj: np.ndarray, y_ref: np.ndarray, x_safe: float) -> Dict[str, float]:
    scale = max(abs(x_safe), 1e-9)
    viol_pct = np.maximum(y_traj - x_safe, 0.0) / scale * 100.0
    peak_viol_pct = float(np.max(viol_pct))
    mean_viol_pct = float(np.mean(viol_pct))
    safe_step_pct = float(np.mean(y_traj <= x_safe + 1e-12) * 100.0)
    survived = 1.0 if peak_viol_pct <= 1e-9 else 0.0
    track_rmse_pct = float(np.sqrt(np.mean(((y_traj - y_ref) / scale) ** 2)) * 100.0)
    pen_score = track_rmse_pct + PEN_MEAN_W * mean_viol_pct + PEN_PEAK_W * peak_viol_pct
    return {
        "survived": survived,
        "safe_step_pct": safe_step_pct,
        "track_rmse_pct": track_rmse_pct,
        "mean_viol_pct": mean_viol_pct,
        "peak_viol_pct": peak_viol_pct,
        "pen_score": pen_score,
    }


def _safe_wilcoxon(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    diff = a - b
    if np.all(np.abs(diff) < 1e-12):
        return 0.0, 1.0
    res = wilcoxon(a, b, alternative="two-sided", zero_method="wilcox")
    return float(res.statistic), float(res.pvalue)


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()

    cons_gate = verify_all_12_branches()
    assert all(v["passed_1e8"] for v in cons_gate.values()), "12-branch conservation gate failed"

    data = np.load(DATA_NPZ)
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    branch_names = list(BRANCHES.keys())
    n_branches = len(branch_names)
    n_ctrl = len(CONTROLLERS)
    n_ep = int(manifest["n_episodes_per_branch"])
    t_steps = int(manifest["t_steps_per_episode"])

    # Storage: [n_ctrl, n_branches, n_ep, ...]
    y_trajs = np.zeros((n_ctrl, n_branches, n_ep, t_steps), dtype=float)
    u_trajs = np.zeros((n_ctrl, n_branches, n_ep, t_steps), dtype=float)
    ep_survived = np.zeros((n_ctrl, n_branches, n_ep), dtype=float)
    ep_safe_step = np.zeros((n_ctrl, n_branches, n_ep), dtype=float)
    ep_track_rmse = np.zeros((n_ctrl, n_branches, n_ep), dtype=float)
    ep_mean_viol = np.zeros((n_ctrl, n_branches, n_ep), dtype=float)
    ep_peak_viol = np.zeros((n_ctrl, n_branches, n_ep), dtype=float)
    ep_pen_score = np.zeros((n_ctrl, n_branches, n_ep), dtype=float)

    q_cbf_table: Dict[str, Dict[str, float]] = {b: {} for b in branch_names}
    per_branch_runs: Dict[str, Dict[str, dict]] = {b: {} for b in branch_names}
    ctrl_step_ms_sum = {c: 0.0 for c in CONTROLLERS}
    ctrl_step_count = {c: 0 for c in CONTROLLERS}
    max_live_cons_err = 0.0
    total_live_hf_steps = 0

    # Live +1e9 future-disturbance causal invariance check (strictly on BW_PLE_MPC_TWIN_PRISM)
    causal_checks: Dict[str, dict] = {}

    for bi, bname in enumerate(branch_names):
        tb = time.perf_counter()
        spec = BRANCHES[bname]
        x_safe = float(spec["x_safe"])
        u_bounds = spec["u_bounds"]
        kp_pid = float(spec["kp_pid"])

        X_tr = data[f"{bname}__X_tr"]
        U_tr = data[f"{bname}__U_tr"]
        Xn_tr = data[f"{bname}__Xn_tr"]
        Xc_tr = data[f"{bname}__Xc_tr"]
        X_ca = data[f"{bname}__X_ca"]
        U_ca = data[f"{bname}__U_ca"]
        Xn_ca = data[f"{bname}__Xn_ca"]
        Xc_ca = data[f"{bname}__Xc_ca"]
        x0_eps = data[f"{bname}__x0_eps"]
        y_ref_eps = data[f"{bname}__y_ref_eps"]
        d_eps = data[f"{bname}__d_eps"]

        coarse_fn = lambda x, u, _bn=bname: step_plant_coarse(_bn, x, u)

        for ci, cname in enumerate(CONTROLLERS):
            twin = DynamicsTwinModel(cname, alpha_cbf=0.02, seed=42 + 13 * bi)
            q_val = twin.fit(X_tr, U_tr, Xn_tr, Xc_tr, X_ca, U_ca, Xn_ca, Xc_ca, coarse_fn, u_bounds)
            q_cbf_table[bname][cname] = float(q_val)
            ctrl = ClosedLoopController(twin, u_bounds, x_safe, kp_pid)

            tc = time.perf_counter()
            for ei in range(n_ep):
                yt, ut, cerr = _rollout_episode(bname, ctrl, x0_eps[ei], y_ref_eps[ei], d_eps[ei])
                max_live_cons_err = max(max_live_cons_err, cerr)
                total_live_hf_steps += t_steps
                y_trajs[ci, bi, ei] = yt
                u_trajs[ci, bi, ei] = ut
                m = _episode_metrics(yt, y_ref_eps[ei], x_safe)
                ep_survived[ci, bi, ei] = m["survived"]
                ep_safe_step[ci, bi, ei] = m["safe_step_pct"]
                ep_track_rmse[ci, bi, ei] = m["track_rmse_pct"]
                ep_mean_viol[ci, bi, ei] = m["mean_viol_pct"]
                ep_peak_viol[ci, bi, ei] = m["peak_viol_pct"]
                ep_pen_score[ci, bi, ei] = m["pen_score"]
            dt_ms = (time.perf_counter() - tc) * 1e3
            ctrl_step_ms_sum[cname] += dt_ms
            ctrl_step_count[cname] += n_ep * t_steps

            per_branch_runs[bname][cname] = {
                "survival_rate_pct": float(np.mean(ep_survived[ci, bi]) * 100.0),
                "safe_step_pct": float(np.mean(ep_safe_step[ci, bi])),
                "track_rmse_pct": float(np.mean(ep_track_rmse[ci, bi])),
                "mean_viol_pct": float(np.mean(ep_mean_viol[ci, bi])),
                "peak_viol_pct": float(np.mean(ep_peak_viol[ci, bi])),
                "max_peak_viol_pct": float(np.max(ep_peak_viol[ci, bi])),
                "pen_score": float(np.mean(ep_pen_score[ci, bi])),
                "q_cbf": float(q_val),
            }

            # Run live +1e9 future-disturbance causal invariance check on Episode 0 for BW_PLE_MPC_TWIN_PRISM!
            if cname == "BW_PLE_MPC_TWIN_PRISM":
                split_t = t_steps // 2  # t = 14
                d_pert = d_eps[0].copy()
                d_pert[split_t:] = d_pert[split_t:] + 1e9
                ctrl.reset()
                x_p = x0_eps[0].astype(float).copy()
                u_pre = np.zeros(split_t, dtype=float)
                y_pre = np.zeros(split_t, dtype=float)
                for t in range(split_t):
                    u_pre[t] = ctrl.act(x_p, y_ref_eps[0, t : min(t + 3, t_steps)])
                    x_p, _ = step_plant_hf(bname, x_p, float(u_pre[t]), float(d_pert[t]))
                    y_pre[t] = float(x_p[0])
                u_drift = float(np.max(np.abs(u_pre - u_trajs[ci, bi, 0, :split_t])))
                y_drift = float(np.max(np.abs(y_pre - y_trajs[ci, bi, 0, :split_t])))
                causal_checks[bname] = {
                    "split_t": split_t,
                    "future_disturbance_perturbation": 1e9,
                    "action_drift": u_drift,
                    "state_drift": y_drift,
                }

        bw_m = per_branch_runs[bname]["BW_PLE_MPC_TWIN_PRISM"]
        ab_m = per_branch_runs[bname]["Abl_NoConformalBarrier_MPC"]
        pid_m = per_branch_runs[bname]["PID_Tuned"]
        print(
            f"  [{bi+1:2d}/12] {spec['branch']:16s} | BW Surv={bw_m['survival_rate_pct']:5.1f}% Pen={bw_m['pen_score']:5.2f} "
            f"| NoCBF Surv={ab_m['survival_rate_pct']:5.1f}% Pen={ab_m['pen_score']:5.2f} "
            f"| PID Surv={pid_m['survival_rate_pct']:5.1f}% Pen={pid_m['pen_score']:5.2f} | {time.perf_counter()-tb:4.2f}s"
        )

    assert max_live_cons_err < 1e-8, f"Live HF conservation violation: {max_live_cons_err:.3e}"

    # Build macro leaderboard across all 120 unseen live episodes (12 branches x 10 episodes)
    macro_rows = []
    for ci, cname in enumerate(CONTROLLERS):
        surv_pct = float(np.mean(ep_survived[ci]) * 100.0)
        surv_cnt = int(np.sum(ep_survived[ci]))
        safe_step = float(np.mean(ep_safe_step[ci]))
        track_rmse = float(np.mean(ep_track_rmse[ci]))
        mean_viol = float(np.mean(ep_mean_viol[ci]))
        peak_viol = float(np.mean(ep_peak_viol[ci]))
        p95_peak_viol = float(np.percentile(ep_peak_viol[ci], 95))
        max_peak_viol = float(np.max(ep_peak_viol[ci]))
        pen_score = float(np.mean(ep_pen_score[ci]))
        ms_per_step = float(ctrl_step_ms_sum[cname] / max(ctrl_step_count[cname], 1))
        macro_rows.append({
            "controller": cname,
            "survival_rate_pct": surv_pct,
            "survived_episodes": surv_cnt,
            "total_episodes": n_branches * n_ep,
            "safe_step_pct": safe_step,
            "track_rmse_pct": track_rmse,
            "mean_viol_pct": mean_viol,
            "peak_viol_pct": peak_viol,
            "p95_peak_viol_pct": p95_peak_viol,
            "max_peak_viol_pct": max_peak_viol,
            "pen_score": pen_score,
            "ms_per_step": ms_per_step,
        })

    # Rank by Penalized Safe-Tracking Score (primary), and also compute explicit Survival rank & Safe-Step rank
    macro_by_pen = sorted(macro_rows, key=lambda r: (r["pen_score"], -r["survival_rate_pct"]))
    for rk, row in enumerate(macro_by_pen, 1):
        row["rank_pen_score"] = rk
    by_surv = sorted(macro_rows, key=lambda r: (-r["survival_rate_pct"], -r["safe_step_pct"], r["peak_viol_pct"]))
    surv_rank_map = {r["controller"]: rk for rk, r in enumerate(by_surv, 1)}
    by_peak = sorted(macro_rows, key=lambda r: (r["peak_viol_pct"], r["mean_viol_pct"]))
    peak_rank_map = {r["controller"]: rk for rk, r in enumerate(by_peak, 1)}
    by_track = sorted(macro_rows, key=lambda r: r["track_rmse_pct"])
    track_rank_map = {r["controller"]: rk for rk, r in enumerate(by_track, 1)}
    for row in macro_by_pen:
        row["rank_survival"] = surv_rank_map[row["controller"]]
        row["rank_peak_viol"] = peak_rank_map[row["controller"]]
        row["rank_track_rmse"] = track_rank_map[row["controller"]]

    # Paired 120-episode two-sided Wilcoxon tests: BW_PLE_MPC_TWIN_PRISM vs each of the 7 baselines
    bw_idx = CONTROLLERS.index("BW_PLE_MPC_TWIN_PRISM")
    bw_pen_120 = ep_pen_score[bw_idx].reshape(-1)
    bw_peak_120 = ep_peak_viol[bw_idx].reshape(-1)
    bw_safe_120 = ep_safe_step[bw_idx].reshape(-1)
    bw_surv_120 = ep_survived[bw_idx].reshape(-1)

    wilcoxon_audit = {}
    for ci, cname in enumerate(CONTROLLERS):
        if ci == bw_idx:
            continue
        p_pen_stat, p_pen = _safe_wilcoxon(bw_pen_120, ep_pen_score[ci].reshape(-1))
        p_peak_stat, p_peak = _safe_wilcoxon(bw_peak_120, ep_peak_viol[ci].reshape(-1))
        p_safe_stat, p_safe = _safe_wilcoxon(bw_safe_120, ep_safe_step[ci].reshape(-1))
        br_wins_pen = int(np.sum(np.mean(ep_pen_score[bw_idx], axis=1) < np.mean(ep_pen_score[ci], axis=1)))
        br_wins_surv = int(np.sum(np.mean(ep_survived[bw_idx], axis=1) >= np.mean(ep_survived[ci], axis=1)))
        br_strict_surv = int(np.sum(np.mean(ep_survived[bw_idx], axis=1) > np.mean(ep_survived[ci], axis=1)))
        wilcoxon_audit[cname] = {
            "pen_score_wilcoxon_stat": p_pen_stat,
            "pen_score_p_value": p_pen,
            "pen_score_delta_bw_minus_base": float(np.mean(bw_pen_120) - np.mean(ep_pen_score[ci])),
            "peak_viol_wilcoxon_stat": p_peak_stat,
            "peak_viol_p_value": p_peak,
            "peak_viol_delta_bw_minus_base": float(np.mean(bw_peak_120) - np.mean(ep_peak_viol[ci])),
            "safe_step_wilcoxon_stat": p_safe_stat,
            "safe_step_p_value": p_safe,
            "safe_step_delta_bw_minus_base": float(np.mean(bw_safe_120) - np.mean(ep_safe_step[ci])),
            "survival_delta_pct": float((np.mean(bw_surv_120) - np.mean(ep_survived[ci])) * 100.0),
            "branch_wins_pen_of_12": br_wins_pen,
            "branch_ge_surv_of_12": br_wins_surv,
            "branch_strict_wins_surv_of_12": br_strict_surv,
        }

    max_causal_u_drift = max(v["action_drift"] for v in causal_checks.values())
    max_causal_y_drift = max(v["state_drift"] for v in causal_checks.values())

    # Persist compressed replay NPZ for zero-shared-code OP-16 verification
    x0_all = np.stack([data[f"{b}__x0_eps"] for b in branch_names], axis=0)
    yref_all = np.stack([data[f"{b}__y_ref_eps"] for b in branch_names], axis=0)
    d_all = np.stack([data[f"{b}__d_eps"] for b in branch_names], axis=0)
    xsafe_all = np.array([float(BRANCHES[b]["x_safe"]) for b in branch_names], dtype=float)

    np.savez_compressed(
        REPLAY_NPZ,
        controllers=np.array(CONTROLLERS),
        branches=np.array(branch_names),
        x_safe=xsafe_all,
        x0_eps=x0_all,
        y_ref_eps=yref_all,
        d_eps=d_all,
        y_trajs=y_trajs,
        u_trajs=u_trajs,
        ep_survived=ep_survived,
        ep_safe_step=ep_safe_step,
        ep_track_rmse=ep_track_rmse,
        ep_mean_viol=ep_mean_viol,
        ep_peak_viol=ep_peak_viol,
        ep_pen_score=ep_pen_score,
    )

    summary = {
        "benchmark_id": "BW-PLE-MPC-TWIN-PRISM",
        "method_id": "OP-22B-Conformal-MPC-CBF",
        "n_branches": n_branches,
        "n_controllers": n_ctrl,
        "n_episodes_per_branch": n_ep,
        "total_episodes_per_controller": n_branches * n_ep,
        "t_steps_per_episode": t_steps,
        "total_live_hf_steps": total_live_hf_steps,
        "total_offline_hf_steps": int(manifest["total_offline_hf_steps"]),
        "total_hf_steps_all": int(total_live_hf_steps + manifest["total_offline_hf_steps"]),
        "pen_formula": "TrackRMSE_pct + 25.0 * MeanViol_pct + 5.0 * PeakViol_pct",
        "max_conservation_err_static_gate": float(max(v["conservation_err"] for v in cons_gate.values())),
        "max_conservation_err_live_rollouts": float(max_live_cons_err),
        "live_causal_invariance_1e9": {
            "max_action_drift": float(max_causal_u_drift),
            "max_state_drift": float(max_causal_y_drift),
            "branches_tested": n_branches,
            "per_branch": causal_checks,
        },
        "elapsed_seconds": float(time.perf_counter() - t_all),
        "conservation_gate": cons_gate,
        "macro_leaderboard": macro_by_pen,
        "wilcoxon_120ep_vs_bw": wilcoxon_audit,
    }
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    RUNS_PATH.write_text(json.dumps({"per_branch": per_branch_runs, "q_cbf": q_cbf_table}, indent=2), encoding="utf-8")

    print("\n=== BW-PLE-MPC-TWIN-PRISM MACRO LEADERBOARD (120 UNSEEN EPISODES x 28 LIVE STEPS) ===")
    print(f"{'Rk':>2} {'Controller':<28} {'Surv%':>7} {'SafeStp%':>9} {'TrkRMSE%':>9} {'MnViol%':>8} {'PkViol%':>8} {'PenScore':>9} {'ms/stp':>7}")
    for r in macro_by_pen:
        print(
            f"{r['rank_pen_score']:2d} {r['controller']:<28} {r['survival_rate_pct']:6.2f}% "
            f"{r['safe_step_pct']:8.2f}% {r['track_rmse_pct']:8.3f}% {r['mean_viol_pct']:7.3f}% "
            f"{r['peak_viol_pct']:7.3f}% {r['pen_score']:9.3f} {r['ms_per_step']:7.3f}"
        )
    print(f"\nLive +1e9 future-disturbance causal invariance drift: action={max_causal_u_drift:.6e}, state={max_causal_y_drift:.6e}")
    print(f"Total live HF steps={total_live_hf_steps:,} (+{manifest['total_offline_hf_steps']:,} offline) | max_live_cons={max_live_cons_err:.3e} | elapsed={summary['elapsed_seconds']:.1f}s")


if __name__ == "__main__":
    main()
