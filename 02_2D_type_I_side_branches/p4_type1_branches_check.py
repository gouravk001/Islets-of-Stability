"""
Side branches of the census type I copies (follow-up of p4_identification_check.py, 2026-11-30).

In the census (K <= 50) three type I copies (K_i = 15.58, 21.90, 40.79) have windows that end at X = (K - K_i) K_i ~ 2
and no area beyond X = 2.05, while the other four census copies and all eight copies found by continuation (K_i >= 53,
extend_copies.py, which passes trace-touching and pitchfork points systematically) have side branches that extend the
window to X ~ 6. The census finds orbits beyond such points only if it detects them directly at larger K (SI, S1,
"Branches and grouping"); p4_identification_check.py found that the branch born at K = 5 pi in the copy K_i = 15.58 was
detected (K = 15.71) but with a non-minimal period (8 instead of 4) and was discarded.

This script applies to every chain of each census type I copy exactly the bridging step that extend_copies.py applies
to the copies it finds: from the end K_f of the chain's window, Newton's method is restarted at K_f + d,
d = 1e-6, 1e-4, 1e-3, 3e-3, from the orbit point at K_f, unshifted or shifted by +-0.02 or +-0.005 in theta or +-0.02
in p; the first linearly stable solution of minimal period 4 within 0.05 of that point is continued (stability_window)
and, if its window ends beyond K_f, extends the window (at most five times in succession). Each chain's window is
first recomputed from its stored detection point with stability_window, as in the census grouping.
Output per copy: the census window end, the end reached with bridging (and X = (K_f - K_i) K_i), and the bridges.
For the copies that already have side branches this is a control: the bridging should reach the same X ~ 6.

Method choices: identical parameters to extend_copies.py (continuation step min(1e-3, 0.02/K), reach 3). Light,
single-threaded NumPy. Runs from any directory. Output: results/standard_map_2D/p4_type1_branches_check.json
"""
import os, sys  # noqa: E401  -- repository paths, see project_paths.py at the repository root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from project_paths import R2D, R4D  # noqa: E402,F401
# Repository version: this step was run on the census before the type I side branches were completed, i.e. on the
# files that p4_type1_branches_install.py later backed up into results/standard_map_2D/v2_backup/ (see README.md).
CENSUS0 = os.path.join(R2D, "v2_backup")
import json
import os

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")

import numpy as np  # noqa: E402

from fast_quadtree import find_periodic_orbit, is_minimal_period, stability_window, wrap  # noqa: E402

OUT = os.path.join(R2D, "p4_type1_branches_check.json")
Q = 4
D_STEPS = (1e-6, 1e-4, 1e-3, 3e-3)
OFFSETS = ((0, 0), (0.02, 0), (-0.02, 0), (0, 0.02), (0, -0.02), (0.005, 0), (-0.005, 0))


def bridge(xf, Kf, dK0):
    """extend_copies.py bridging loop; returns the final K_f and the list of bridges (K, x, new K_f)."""
    bridges = []
    for _ in range(5):
        nxt = None
        for d in D_STEPS:
            for off in OFFSETS:
                res2 = find_periodic_orbit(xf[0] + off[0], xf[1] + off[1], Kf + d, Q)
                if (res2 is not None and abs(np.trace(res2[1])) < 2
                        and is_minimal_period(res2[0], Kf + d, Q) and np.hypot(*wrap(res2[0] - xf)) < 0.05):
                    nxt = (res2[0], Kf + d)
                    break
            if nxt is not None:
                break
        if nxt is None:
            break
        _, Kf2, _, xf2 = stability_window(nxt[0], nxt[1], Q, dK0=dK0)
        if Kf2 <= Kf + 1e-9:
            break
        bridges.append(dict(K=float(nxt[1]), x=nxt[0].tolist(), Kf=float(Kf2)))
        Kf, xf = Kf2, xf2
    return Kf, bridges


def main():
    fin = json.load(open(os.path.join(CENSUS0, "islets_final.json")))
    copies = sorted([r for r in fin if r.get("family") == "type I (period 4)" and not r.get("extended")], key=lambda r: r["Ki"])
    out = []
    for r in copies:
        Ki0 = r["Ki"]
        dK0 = min(1e-3, 0.02 / Ki0)
        rows = []
        for m in r["members"]:
            Ki, Kf, xi, xf = stability_window(np.array(m["x"]), m["K"], Q, dK0=min(1e-3, 0.02 / m["K"]))
            Kf_b, br = bridge(np.array(xf), Kf, min(1e-3, 0.02 / m["K"]))
            rows.append(dict(K=m["K"], Ki=Ki, Kf=Kf, Kf_bridged=Kf_b, X_f=(Kf - Ki0) * Ki0, X_f_bridged=(Kf_b - Ki0) * Ki0,
                             bridges=br))
        Xc = (r["Kf"] - Ki0) * Ki0
        Xb = max(x["X_f_bridged"] for x in rows)
        out.append(dict(Ki=Ki0, Kf_census=r["Kf"], X_f_census=Xc, n_chains=r["n_chains"], X_f_bridged=Xb,
                        Kf_bridged=max(x["Kf_bridged"] for x in rows), chains=rows))
        print(f"type I K_i = {Ki0:.4f}: census X_f = {Xc:.3f} ({r['n_chains']} chains); with the bridging of extend_copies.py "
              f"X_f = {Xb:.3f}; bridges per chain {[len(x['bridges']) for x in rows]}", flush=True)
    with open(OUT, "w") as f:
        json.dump(dict(script="Phase1/p4_type1_branches_check.py", copies=out), f, indent=1)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
