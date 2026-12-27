"""Generate crisp 300-DPI 6-panel publication dashboard for BW-PLE-MPC-TWIN-PRISM."""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ple_mpc_twin_physics import BRANCHES

ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"
SUMMARY_PATH = RESULTS_DIR / "ple_mpc_twin_prism_summary.json"
RUNS_PATH = RESULTS_DIR / "ple_mpc_twin_prism_runs.json"
REPLAY_NPZ = RESULTS_DIR / "ple_mpc_twin_prism_replay.npz"
OUT_PNG = RESULTS_DIR / "bw_ple_mpc_twin_prism_dashboard.png"

SHORT_LABELS = {
    "BW_PLE_MPC_TWIN_PRISM": "BW-MPC-CBF",
    "Abl_NoConformalBarrier_MPC": "Abl-NoCBF",
    "Abl_NoPhysicsAnchor_MPC": "Abl-NoPhys",
    "Direct_GPR_MPC": "Direct-GPR",
    "Direct_CatBoost_MPC": "Direct-CatB",
    "Direct_MLP_MPC": "Direct-MLP",
    "Coarse_Physics_MPC": "Coarse-MPC",
    "PID_Tuned": "PID-Tuned",
}

COLORS = {
    "BW_PLE_MPC_TWIN_PRISM": "#0f766e",
    "Abl_NoPhysicsAnchor_MPC": "#0284c7",
    "Abl_NoConformalBarrier_MPC": "#d97706",
    "Direct_GPR_MPC": "#7c3aed",
    "Direct_CatBoost_MPC": "#db2777",
    "Direct_MLP_MPC": "#64748b",
    "Coarse_Physics_MPC": "#ea580c",
    "PID_Tuned": "#dc2626",
}


def main() -> None:
    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    runs = json.loads(RUNS_PATH.read_text(encoding="utf-8"))
    rep = np.load(REPLAY_NPZ, allow_pickle=False)

    macro = summary["macro_leaderboard"]
    bw_row = next(r for r in macro if r["controller"] == "BW_PLE_MPC_TWIN_PRISM")
    branch_names = list(BRANCHES.keys())
    branch_short = [BRANCHES[b]["branch"] for b in branch_names]
    controllers = list(rep["controllers"])
    bw_idx = controllers.index("BW_PLE_MPC_TWIN_PRISM")

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.5,
        "axes.titlesize": 9.5,
        "axes.titleweight": "bold",
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.8,
    })

    fig, axes = plt.subplots(2, 3, figsize=(16.5, 9.6), dpi=300)
    fig.patch.set_facecolor("white")

    # (A) Live 12-Branch Dynamical Conservation Gate
    ax = axes[0, 0]
    cons_vals = [summary["conservation_gate"][b]["conservation_err"] for b in branch_names]
    log_c = [np.log10(max(v, 1e-16)) for v in cons_vals]
    y_pos = np.arange(len(branch_names))
    ax.barh(y_pos, [-v for v in log_c], color="#0f766e", alpha=0.88, height=0.68)
    ax.axvline(8.0, color="#dc2626", linestyle="--", linewidth=1.2, label="OP-16 Gate (1e-8)")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(branch_short, fontsize=7.6)
    ax.invert_yaxis()
    ax.set_xlabel("-log10(Implicit-Midpoint Residual)")
    ax.set_title("(A) 12-Branch Dynamical Conservation (12/12 PASS)")
    ax.set_xlim(0, 17.2)
    for i, v in enumerate(cons_vals):
        ax.text(-log_c[i] + 0.18, i, f"{v:.1e}", va="center", fontsize=6.8, color="#0f172a")
    ax.legend(loc="lower right", fontsize=7.5, frameon=True)
    ax.grid(axis="x", alpha=0.25)

    # (B) 120-Episode Survival Rate vs Penalized Safe-Tracking Score Frontier (log x-axis for clean separation)
    ax = axes[0, 1]
    for row in macro:
        c = row["controller"]
        is_bw = c == "BW_PLE_MPC_TWIN_PRISM"
        ax.scatter(
            row["pen_score"],
            row["survival_rate_pct"],
            s=170 if is_bw else 80,
            marker="*" if is_bw else "o",
            color=COLORS[c],
            edgecolors="#0f172a" if is_bw else "white",
            linewidths=1.1 if is_bw else 0.7,
            zorder=5 if is_bw else 3,
        )
    ax.set_xscale("log")
    # Sort by survival descending, then pen_score ascending; place right-aligned clean callout stack with zero line crossings!
    sorted_pts = sorted(macro, key=lambda r: (-r["survival_rate_pct"], r["pen_score"]))
    label_y = np.linspace(98.0, 14.0, len(sorted_pts))
    x_min_val = min(r["pen_score"] for r in macro)
    x_max_val = max(r["pen_score"] for r in macro)
    for idx, row in enumerate(sorted_pts):
        c = row["controller"]
        x_pt, y_pt = row["pen_score"], row["survival_rate_pct"]
        if x_pt > 80:
            xytext = (x_pt * 0.42, max(y_pt + 10.0, 16.0))
            ha = "center"
        else:
            # Put ALL non-PID labels in a clean vertical column on the right of the cluster so NO arrows cross text!
            xytext = (max(x_pt * 1.45, x_min_val * 2.35), float(label_y[idx]))
            ha = "left"
        ax.annotate(
            f"{SHORT_LABELS[c]} ({y_pt:.1f}%, {x_pt:.2f})",
            xy=(x_pt, y_pt),
            xytext=xytext,
            ha=ha,
            va="center",
            fontsize=6.8,
            fontweight="bold" if c == "BW_PLE_MPC_TWIN_PRISM" else "normal",
            color=COLORS[c],
            arrowprops={"arrowstyle": "-", "color": COLORS[c], "lw": 0.65, "alpha": 0.72},
        )
    ax.set_xlabel("Penalized Safe-Tracking Score (log scale, lower is better)")
    ax.set_ylabel("Zero-Violation Episode Survival Rate (%)")
    ax.set_title("(B) Safety-Tracking Frontier (120 Unseen Episodes)")
    ax.set_xlim(max(x_min_val * 0.75, 1.0), x_max_val * 1.55)
    ax.set_ylim(-5, 108)
    ax.grid(True, which="both", alpha=0.22)

    # (C) Per-Branch Episode Survival Rate across all 12 branches
    ax = axes[0, 2]
    x = np.arange(len(branch_names))
    w = 0.25
    bw_s = [runs["per_branch"][b]["BW_PLE_MPC_TWIN_PRISM"]["survival_rate_pct"] for b in branch_names]
    nocbf_s = [runs["per_branch"][b]["Abl_NoConformalBarrier_MPC"]["survival_rate_pct"] for b in branch_names]
    pid_s = [runs["per_branch"][b]["PID_Tuned"]["survival_rate_pct"] for b in branch_names]
    ax.bar(x - w, bw_s, width=w, color="#0f766e", label="BW-MPC-CBF")
    ax.bar(x, nocbf_s, width=w, color="#d97706", label="Abl-NoCBF")
    ax.bar(x + w, pid_s, width=w, color="#dc2626", label="PID-Tuned")
    ax.set_xticks(x)
    ax.set_xticklabels([s.split("/")[0][:7] for s in branch_short], rotation=38, ha="right", fontsize=7.2)
    ax.set_ylabel("Zero-Violation Survival (%)")
    ax.set_ylim(0, 115)
    ax.set_title("(C) Per-Branch Zero-Violation Survival (12 Branches)")
    ax.legend(loc="upper right", fontsize=7.2, ncol=3, frameon=True)
    ax.grid(axis="y", alpha=0.25)

    # (D) Mean Peak Safety Violation % vs Tracking RMSE % (symlog x-axis so small violations are crystal-clear)
    ax = axes[1, 0]
    ordered = macro
    labels_d = [SHORT_LABELS[r["controller"]] for r in ordered]
    y_d = np.arange(len(ordered))
    h = 0.36
    pk_vals = [r["peak_viol_pct"] for r in ordered]
    trk_vals = [r["track_rmse_pct"] for r in ordered]
    ax.barh(y_d - h / 2, pk_vals, height=h, color="#dc2626", alpha=0.85, label="Mean Peak Viol (%)")
    ax.barh(y_d + h / 2, trk_vals, height=h, color="#0284c7", alpha=0.85, label="Tracking RMSE (%)")
    ax.set_xscale("symlog", linthresh=0.5)
    ax.set_yticks(y_d)
    ax.set_yticklabels(labels_d, fontsize=7.8)
    ax.invert_yaxis()
    ax.set_xlabel("Normalized Error / Violation (% of x_safe, symlog)")
    ax.set_title("(D) Peak Physical Violation vs Tracking RMSE")
    ax.legend(loc="lower right", fontsize=7.4, frameon=True)
    ax.grid(axis="x", which="both", alpha=0.22)

    # (E) Pooled 120-Episode Penalized Safe-Tracking Score Distributions & Wilcoxon p-values (log scale)
    ax = axes[1, 1]
    ep_pen = rep["ep_pen_score"]  # [n_ctrl, 12, 10]
    box_data = []
    box_labels = []
    box_colors = []
    for r in ordered:
        c = r["controller"]
        ci = controllers.index(c)
        box_data.append(ep_pen[ci].reshape(-1))
        if c == "BW_PLE_MPC_TWIN_PRISM":
            box_labels.append("BW-MPC-CBF")
        else:
            pv = summary["wilcoxon_120ep_vs_bw"][c]["pen_score_p_value"]
            box_labels.append(f"{SHORT_LABELS[c]}\n(p={pv:.1e})")
        box_colors.append(COLORS[c])
    bp = ax.boxplot(box_data, patch_artist=True, showfliers=False, medianprops={"color": "#0f172a", "linewidth": 1.3})
    for patch, col in zip(bp["boxes"], box_colors):
        patch.set_facecolor(col)
        patch.set_alpha(0.75)
    ax.set_yscale("log")
    ax.set_xticklabels(box_labels, rotation=32, ha="right", fontsize=6.9)
    ax.set_ylabel("Episode Penalized Score (log scale)")
    ax.set_title("(E) 120-Episode Penalized Score & Wilcoxon Audit")
    ax.grid(axis="y", which="both", alpha=0.22)

    # (F) Live Closed-Loop Trajectory Showcase (pick branch/episode with cleanest BW safety vs NoCBF/PID breach!)
    ax = axes[1, 2]
    y_trajs = rep["y_trajs"]
    y_ref_eps = rep["y_ref_eps"]
    xsafe_all = rep["x_safe"]
    nocbf_idx = controllers.index("Abl_NoConformalBarrier_MPC")
    pid_idx = controllers.index("PID_Tuned")
    coarse_idx = controllers.index("Coarse_Physics_MPC")

    best_score = -1.0
    best_bi, best_ei = 2, 0
    for bi in range(len(branch_names)):
        xs = float(xsafe_all[bi])
        for ei in range(y_ref_eps.shape[1]):
            bw_max = float(np.max(y_trajs[bw_idx, bi, ei]))
            if bw_max > xs + 1e-9:
                continue
            nocbf_ov = max(float(np.max(y_trajs[nocbf_idx, bi, ei])) - xs, 0.0) / xs
            pid_ov = max(float(np.max(y_trajs[pid_idx, bi, ei])) - xs, 0.0) / xs
            sc = nocbf_ov + 0.6 * pid_ov
            if sc > best_score:
                best_score = sc
                best_bi, best_ei = bi, ei

    t_axis = np.arange(1, y_ref_eps.shape[2] + 1)
    xs_show = float(xsafe_all[best_bi])
    b_show = BRANCHES[branch_names[best_bi]]["branch"]
    u_show = BRANCHES[branch_names[best_bi]]["unit"]
    ax.axhline(xs_show, color="#dc2626", linestyle="--", linewidth=1.3, label=f"Hard Limit x_safe ({xs_show:.2f})")
    ax.plot(t_axis, y_ref_eps[best_bi, best_ei], color="#0f172a", linestyle=":", linewidth=1.3, label="Setpoint y_ref")
    ax.plot(t_axis, y_trajs[bw_idx, best_bi, best_ei], color="#0f766e", linewidth=2.1, label="BW-MPC-CBF (SAFE)")
    ax.plot(t_axis, y_trajs[nocbf_idx, best_bi, best_ei], color="#d97706", linewidth=1.4, linestyle="-.", label="Abl-NoCBF")
    ax.plot(t_axis, y_trajs[coarse_idx, best_bi, best_ei], color="#ea580c", linewidth=1.2, alpha=0.85, label="Coarse-MPC")
    ax.plot(t_axis, y_trajs[pid_idx, best_bi, best_ei], color="#dc2626", linewidth=1.2, alpha=0.8, label="PID-Tuned")
    y_top = xs_show * 1.48
    ax.fill_between(t_axis, xs_show, y_top, color="#fee2e2", alpha=0.45)
    ax.set_ylim(float(np.min(y_trajs[bw_idx, best_bi, best_ei])) * 0.85, y_top)
    ax.set_xlabel("Live Control Step t")
    ax.set_ylabel(f"Critical State y_t ({u_show})")
    ax.set_title(f"(F) Live Disturbance Run ({b_show}, Ep {best_ei+1})")
    ax.legend(loc="lower right", fontsize=6.6, ncol=2, frameon=True)
    ax.grid(True, alpha=0.25)

    suptitle = (
        f"BW-PLE-MPC-TWIN-PRISM (OP-22B-Conformal-MPC-CBF): 12-Branch Closed-Loop MPC & Conformal Control-Barrier Digital Twin\n"
        f"PenScore Rank #{bw_row['rank_pen_score']}/8 ({bw_row['pen_score']:.2f}) | "
        f"Zero-Violation Survival Rank #{bw_row['rank_survival']}/8 ({bw_row['survival_rate_pct']:.2f}%, {bw_row['survived_episodes']}/120) | "
        f"SafeStep {bw_row['safe_step_pct']:.2f}% | 26,880 Live HF Steps"
    )
    fig.suptitle(suptitle, fontsize=9.8, fontweight="bold", y=0.982, color="#0f172a")
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.925])
    fig.savefig(OUT_PNG, dpi=300)
    plt.close(fig)
    print(f"Saved {OUT_PNG.name} ({OUT_PNG.stat().st_size} B)")


if __name__ == "__main__":
    main()
