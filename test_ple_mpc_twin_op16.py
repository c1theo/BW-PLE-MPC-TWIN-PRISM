"""OP-16 Hostile Verification Suite for BW-PLE-MPC-TWIN-PRISM (6 Independent Gates)."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

from ple_mpc_twin_engine import ClosedLoopController, DynamicsTwinModel
from ple_mpc_twin_physics import BRANCHES, step_plant_coarse, step_plant_hf, verify_all_12_branches

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
NPZ_DATA = DATA_DIR / "ple_mpc_twin_12branch_datasets.npz"
MANIFEST = DATA_DIR / "manifest_ple_mpc_twin_sha256.json"
SUMMARY = RESULTS_DIR / "ple_mpc_twin_prism_summary.json"
RUNS = RESULTS_DIR / "ple_mpc_twin_prism_runs.json"
REPLAY = RESULTS_DIR / "ple_mpc_twin_prism_replay.npz"
DASHBOARD = RESULTS_DIR / "bw_ple_mpc_twin_prism_dashboard.png"
REPORT = ROOT / "PLE_MPC_TWIN_PRISM_REPORT.md"
PAPER = ROOT / "PAPER_BW_PLE_MPC_TWIN_PRISM_CCBY4.md"

PEN_MEAN_W = 25.0
PEN_PEAK_W = 5.0


def test_01_live_12branch_dynamical_conservation() -> None:
    rep = verify_all_12_branches()
    assert len(rep) == 12
    for bname, row in rep.items():
        assert row["passed_1e8"] is True, f"Conservation failed on {bname}: {row['conservation_err']}"
        assert row["conservation_err"] < 1e-8


def test_02_dataset_sha256_and_disjoint_splits() -> None:
    assert NPZ_DATA.exists() and MANIFEST.exists()
    man = json.loads(MANIFEST.read_text(encoding="utf-8"))
    actual_sha = hashlib.sha256(NPZ_DATA.read_bytes()).hexdigest()
    assert actual_sha == man["dataset_sha256"]
    assert NPZ_DATA.stat().st_size == man["dataset_bytes"]
    assert man["n_branches"] == 12
    assert man["total_offline_hf_steps"] == 12 * (48 + 36)

    d = np.load(NPZ_DATA)
    for bname in BRANCHES:
        X_tr = d[f"{bname}__X_tr"]
        X_ca = d[f"{bname}__X_ca"]
        assert X_tr.shape == (48, 2)
        assert X_ca.shape == (36, 2)
        assert d[f"{bname}__y_ref_eps"].shape == (10, 28)
        assert d[f"{bname}__d_eps"].shape == (10, 28)
        # Ensure calibration transitions are disjoint from training transitions
        tr_set = {tuple(np.round(r, 8)) for r in X_tr}
        ca_set = {tuple(np.round(r, 8)) for r in X_ca}
        assert len(tr_set.intersection(ca_set)) == 0, f"Overlap between train and cal on {bname}"


def test_03_zero_shared_code_replay_and_live_hf_reexecution() -> None:
    assert SUMMARY.exists() and RUNS.exists() and REPLAY.exists()
    summary = json.loads(SUMMARY.read_text(encoding="utf-8"))
    rep = np.load(REPLAY, allow_pickle=False)

    controllers = list(rep["controllers"])
    branches = list(rep["branches"])
    x_safe = rep["x_safe"]
    x0_eps = rep["x0_eps"]
    y_ref_eps = rep["y_ref_eps"]
    d_eps = rep["d_eps"]
    y_trajs = rep["y_trajs"]
    u_trajs = rep["u_trajs"]

    assert len(controllers) == 8 and len(branches) == 12
    assert y_trajs.shape == (8, 12, 10, 28)
    assert summary["total_live_hf_steps"] == 8 * 12 * 10 * 28

    # Independently recompute all 8x12x10 episode metrics from raw y_trajs & y_ref_eps
    re_surv = np.zeros((8, 12, 10), dtype=float)
    re_safe = np.zeros((8, 12, 10), dtype=float)
    re_rmse = np.zeros((8, 12, 10), dtype=float)
    re_mviol = np.zeros((8, 12, 10), dtype=float)
    re_pviol = np.zeros((8, 12, 10), dtype=float)
    re_pen = np.zeros((8, 12, 10), dtype=float)

    for ci in range(8):
        for bi in range(12):
            xs = float(x_safe[bi])
            sc = max(abs(xs), 1e-9)
            for ei in range(10):
                yt = y_trajs[ci, bi, ei]
                yr = y_ref_eps[bi, ei]
                vp = np.maximum(yt - xs, 0.0) / sc * 100.0
                pk = float(np.max(vp))
                mn = float(np.mean(vp))
                sf = float(np.mean(yt <= xs + 1e-12) * 100.0)
                rm = float(np.sqrt(np.mean(((yt - yr) / sc) ** 2)) * 100.0)
                re_surv[ci, bi, ei] = 1.0 if pk <= 1e-9 else 0.0
                re_safe[ci, bi, ei] = sf
                re_rmse[ci, bi, ei] = rm
                re_mviol[ci, bi, ei] = mn
                re_pviol[ci, bi, ei] = pk
                re_pen[ci, bi, ei] = rm + PEN_MEAN_W * mn + PEN_PEAK_W * pk

    for row in summary["macro_leaderboard"]:
        ci = controllers.index(row["controller"])
        assert abs(row["survival_rate_pct"] - float(np.mean(re_surv[ci]) * 100.0)) < 1e-11
        assert abs(row["safe_step_pct"] - float(np.mean(re_safe[ci]))) < 1e-11
        assert abs(row["track_rmse_pct"] - float(np.mean(re_rmse[ci]))) < 1e-11
        assert abs(row["mean_viol_pct"] - float(np.mean(re_mviol[ci]))) < 1e-11
        assert abs(row["peak_viol_pct"] - float(np.mean(re_pviol[ci]))) < 1e-11
        assert abs(row["pen_score"] - float(np.mean(re_pen[ci]))) < 1e-11

    # Independently recompute 120-episode Wilcoxon p-values
    bw_ci = controllers.index("BW_PLE_MPC_TWIN_PRISM")
    bw_pen = re_pen[bw_ci].reshape(-1)
    bw_pk = re_pviol[bw_ci].reshape(-1)
    for cname, wrow in summary["wilcoxon_120ep_vs_bw"].items():
        ci = controllers.index(cname)
        d_pen = bw_pen - re_pen[ci].reshape(-1)
        p_pen = 1.0 if np.all(np.abs(d_pen) < 1e-12) else float(wilcoxon(bw_pen, re_pen[ci].reshape(-1), alternative="two-sided", zero_method="wilcox").pvalue)
        d_pk = bw_pk - re_pviol[ci].reshape(-1)
        p_pk = 1.0 if np.all(np.abs(d_pk) < 1e-12) else float(wilcoxon(bw_pk, re_pviol[ci].reshape(-1), alternative="two-sided", zero_method="wilcox").pvalue)
        assert abs(wrow["pen_score_p_value"] - p_pen) < 1e-11
        assert abs(wrow["peak_viol_p_value"] - p_pk) < 1e-11

    # Live true-HF plant trajectory re-execution on 12 episodes (1 per branch x 28 steps = 336 live HF steps)
    max_traj_drift = 0.0
    for bi, bname in enumerate(branches):
        x = x0_eps[bi, 0].astype(float).copy()
        for t in range(28):
            x, cerr = step_plant_hf(bname, x, float(u_trajs[bw_ci, bi, 0, t]), float(d_eps[bi, 0, t]))
            assert cerr < 1e-8
            max_traj_drift = max(max_traj_drift, abs(float(x[0]) - float(y_trajs[bw_ci, bi, 0, t])))
    assert max_traj_drift < 1e-12, f"Live HF trajectory replay drift too large: {max_traj_drift:.3e}"


def test_04_live_future_disturbance_causal_invariance_1e9() -> None:
    summary = json.loads(SUMMARY.read_text(encoding="utf-8"))
    ci_blk = summary["live_causal_invariance_1e9"]
    assert ci_blk["branches_tested"] == 12
    assert ci_blk["max_action_drift"] == 0.0
    assert ci_blk["max_state_drift"] == 0.0

    # Independent live re-test on 2 representative nonlinear branches (Chemical CSTR & Robotics PMSM)
    d = np.load(NPZ_DATA)
    branch_list = list(BRANCHES.keys())
    for bname in (branch_list[2], branch_list[7]):
        bi = branch_list.index(bname)
        spec = BRANCHES[bname]
        twin = DynamicsTwinModel("BW_PLE_MPC_TWIN_PRISM", alpha_cbf=0.02, seed=42 + 13 * bi)
        coarse_fn = lambda x, u, _bn=bname: step_plant_coarse(_bn, x, u)
        twin.fit(
            d[f"{bname}__X_tr"], d[f"{bname}__U_tr"], d[f"{bname}__Xn_tr"], d[f"{bname}__Xc_tr"],
            d[f"{bname}__X_ca"], d[f"{bname}__U_ca"], d[f"{bname}__Xn_ca"], d[f"{bname}__Xc_ca"],
            coarse_fn, spec["u_bounds"],
        )
        x0 = d[f"{bname}__x0_eps"][0]
        y_ref = d[f"{bname}__y_ref_eps"][0]
        d_base = d[f"{bname}__d_eps"][0]
        d_future = d_base.copy()
        d_future[14:] = d_future[14:] + 1e9

        ctrl_a = ClosedLoopController(twin, spec["u_bounds"], float(spec["x_safe"]), float(spec["kp_pid"]))
        ctrl_b = ClosedLoopController(twin, spec["u_bounds"], float(spec["x_safe"]), float(spec["kp_pid"]))
        xa, xb = x0.copy(), x0.copy()
        for t in range(14):
            ua = ctrl_a.act(xa, y_ref[t : min(t + 3, 28)])
            ub = ctrl_b.act(xb, y_ref[t : min(t + 3, 28)])
            assert ua == ub
            xa, _ = step_plant_hf(bname, xa, ua, float(d_base[t]))
            xb, _ = step_plant_hf(bname, xb, ub, float(d_future[t]))
            assert float(np.max(np.abs(xa - xb))) == 0.0


def test_05_dashboard_and_docs_present() -> None:
    assert DASHBOARD.exists() and DASHBOARD.stat().st_size > 80_000
    assert REPORT.exists() and REPORT.stat().st_size > 2_000
    assert PAPER.exists() and PAPER.stat().st_size > 2_000


def test_06_cleanroom_typography_and_hygiene_scan() -> None:
    # Strictly generic regex scan across all *.py, *.md, *.json in ROOT
    em_en_re = re.compile("[\u2013\u2014]")
    handle_re = re.compile(r"@[A-Za-z0-9_-]+")
    abs_user_re = re.compile(r"[A-Za-z]:\\Users\\")

    checked = 0
    for p in sorted(ROOT.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in {".py", ".md", ".json"}:
            continue
        txt = p.read_text(encoding="utf-8")
        checked += 1
        assert not em_en_re.search(txt), f"Em/en dash found in {p.name}"
        if p.name != Path(__file__).name:
            assert not handle_re.search(txt), f"At-mention/handle found in {p.name}"
            assert not abs_user_re.search(txt), f"Hardcoded local user path found in {p.name}"
    assert checked >= 8
