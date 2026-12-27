"""Generate & SHA-256 lock the 12-branch offline transition dataset + 10 unseen closed-loop disturbance/setpoint episodes.

Per branch (strictly disjoint, physically realistic safe-regime offline identification):
  - N_train = 48 offline true-HF transitions collected strictly in the sub-critical safe envelope (u <= 0.60*u_max,
              y <= 0.75*x_safe) - real plants cannot be crashed past x_safe during offline system identification!
  - N_cal   = 36 disjoint calibration true-HF transitions collected at moderate loads (u <= 0.72*u_max, y <= 0.84*x_safe)
              for conformal HOCBF safety barrier calibration!
  - N_ep    = 10 unseen closed-loop evaluation episodes x T = 28 control steps (aggressive high-yield step-setpoint
              profiles approaching 88%-97% of x_safe + correlated bounded live disturbances d_t in [-d_amp, +d_amp]!).
Total offline transition HF steps = 12 * 84 = 1,008 exact implicit-midpoint solves (all < 1e-8).
During run_ple_mpc_twin_prism.py, 120 live episodes x 8 controllers x 28 steps = 26,880 LIVE CLOSED-LOOP HF STEPS run fresh!
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import hashlib
import json
import time
from pathlib import Path

import numpy as np

from ple_mpc_twin_physics import BRANCHES, step_plant_coarse, step_plant_hf

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
NPZ_PATH = DATA_DIR / "ple_mpc_twin_12branch_datasets.npz"
MANIFEST_PATH = DATA_DIR / "manifest_ple_mpc_twin_sha256.json"

N_TRAIN = 48
N_CAL = 36
N_EPISODES = 10
T_STEPS = 28


def _collect_transitions(name: str, n_steps: int, seed: int, u_frac_hi: float, y_frac_cap: float):
    spec = BRANCHES[name]
    rng = np.random.default_rng(seed)
    u_lo, u_hi = spec["u_bounds"]
    u_cap = u_lo + u_frac_hi * (u_hi - u_lo)
    y_cap = y_frac_cap * float(spec["x_safe"])
    d_amp = float(spec["d_amp"])
    X = np.zeros((n_steps, 2), dtype=float)
    U = np.zeros(n_steps, dtype=float)
    Xn = np.zeros((n_steps, 2), dtype=float)
    Xc = np.zeros((n_steps, 2), dtype=float)
    max_err = 0.0

    x = np.array(spec["x0"], dtype=float) * rng.uniform(0.82, 1.15, size=2)
    for k in range(n_steps):
        if k % 12 == 0 or x[0] > y_cap or x[0] < 0.0:
            x = np.array(spec["x0"], dtype=float) * rng.uniform(0.80, 1.18, size=2)
            # Small random jitter ensures strictly unique states even when x0[1] == 0
            x = x + rng.normal(0.0, 1e-3 * max(abs(spec["x_safe"]), 1.0), size=2)
        u = float(rng.uniform(u_lo, u_cap))
        d = float(rng.uniform(-d_amp, d_amp))
        xn, err = step_plant_hf(name, x, u, d)
        if err >= 1e-8:
            raise RuntimeError(f"Conservation failure on {name} step={k}: err={err:.3e}")
        xc = step_plant_coarse(name, x, u)
        X[k], U[k], Xn[k], Xc[k] = x, u, xn, xc
        max_err = max(max_err, err)
        x = xn
    return X, U, Xn, Xc, max_err


def generate_datasets() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    arrays = {}
    branch_meta = {}
    t_all = time.perf_counter()
    total_solves = 0

    for b_idx, (name, spec) in enumerate(BRANCHES.items()):
        tb = time.perf_counter()
        X_tr, U_tr, Xn_tr, Xc_tr, e_tr = _collect_transitions(name, N_TRAIN, seed=5100 + 37 * b_idx, u_frac_hi=0.60, y_frac_cap=0.75)
        X_ca, U_ca, Xn_ca, Xc_ca, e_ca = _collect_transitions(name, N_CAL, seed=7200 + 37 * b_idx, u_frac_hi=0.72, y_frac_cap=0.84)
        max_cons = max(e_tr, e_ca)
        total_solves += N_TRAIN + N_CAL

        # Generate 10 unseen closed-loop episodes: aggressive step-setpoint trajectories near x_safe + live disturbances
        rng_e = np.random.default_rng(9300 + 41 * b_idx)
        x_safe = float(spec["x_safe"])
        y0_nom = float(spec["x0"][0])
        d_amp = float(spec["d_amp"])

        x0_eps = np.zeros((N_EPISODES, 2), dtype=float)
        y_ref_eps = np.zeros((N_EPISODES, T_STEPS), dtype=float)
        d_eps = np.zeros((N_EPISODES, T_STEPS), dtype=float)

        for ei in range(N_EPISODES):
            x0_eps[ei] = np.array(spec["x0"], dtype=float) * rng_e.uniform(0.90, 1.12, size=2)
            # Two-stage step setpoint: mid-safe ramp -> aggressive high-yield target right near x_safe (88%..97% of x_safe!)
            lvl1 = y0_nom + rng_e.uniform(0.55, 0.72) * (x_safe - y0_nom)
            lvl2 = y0_nom + rng_e.uniform(0.88, 0.97) * (x_safe - y0_nom)
            t_sw = int(rng_e.integers(8, 14))
            y_ref_eps[ei, :t_sw] = lvl1
            y_ref_eps[ei, t_sw:] = lvl2
            # Bounded live disturbance sequence with realistic gust burst right during high-load phase!
            raw_d = rng_e.uniform(-0.85 * d_amp, 0.95 * d_amp, size=T_STEPS)
            # Add a positive disturbance surge near t_sw+4 to stress-test safety barrier forward invariance!
            raw_d[t_sw + 2 : min(t_sw + 7, T_STEPS)] = rng_e.uniform(0.55 * d_amp, 0.98 * d_amp, size=min(t_sw + 7, T_STEPS) - (t_sw + 2))
            d_eps[ei] = np.clip(raw_d, -d_amp, d_amp)

        arrays[f"{name}__X_tr"] = X_tr
        arrays[f"{name}__U_tr"] = U_tr
        arrays[f"{name}__Xn_tr"] = Xn_tr
        arrays[f"{name}__Xc_tr"] = Xc_tr

        arrays[f"{name}__X_ca"] = X_ca
        arrays[f"{name}__U_ca"] = U_ca
        arrays[f"{name}__Xn_ca"] = Xn_ca
        arrays[f"{name}__Xc_ca"] = Xc_ca

        arrays[f"{name}__x0_eps"] = x0_eps
        arrays[f"{name}__y_ref_eps"] = y_ref_eps
        arrays[f"{name}__d_eps"] = d_eps

        branch_meta[name] = {
            "branch": spec["branch"],
            "unit": spec["unit"],
            "x_safe": x_safe,
            "n_train": N_TRAIN,
            "n_cal": N_CAL,
            "n_episodes": N_EPISODES,
            "t_steps": T_STEPS,
            "max_conservation_err": float(max_cons),
        }
        print(
            f"  [{b_idx+1:2d}/12] {spec['branch']:16s} | x_safe={x_safe:6.2f} | {N_TRAIN+N_CAL} offline + 10x28 unseen eps "
            f"| max_cons={max_cons:.2e} | {time.perf_counter()-tb:4.2f}s"
        )

    np.savez_compressed(NPZ_PATH, **arrays)
    sha = hashlib.sha256(NPZ_PATH.read_bytes()).hexdigest()
    manifest = {
        "dataset_file": NPZ_PATH.name,
        "dataset_bytes": int(NPZ_PATH.stat().st_size),
        "dataset_sha256": sha,
        "n_branches": len(BRANCHES),
        "n_train_per_branch": N_TRAIN,
        "n_cal_per_branch": N_CAL,
        "n_episodes_per_branch": N_EPISODES,
        "t_steps_per_episode": T_STEPS,
        "total_offline_hf_steps": total_solves,
        "branches": branch_meta,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Saved {NPZ_PATH.name} ({NPZ_PATH.stat().st_size} B, sha256={sha[:16]}..., {total_solves} offline HF steps) in {time.perf_counter()-t_all:.2f}s")


if __name__ == "__main__":
    generate_datasets()
