"""
Leakage exponent vs observation time, from the checkpoints already stored in leakage.json and
leakage_small_eps.json: pooled alpha in  1 - L(T) = c_islet * eps^alpha  (eps <= 3e-3) at T = 1e4 ... 1e6.
"""
import os, sys  # noqa: E401  -- repository paths, see project_paths.py at the repository root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from project_paths import R2D, R4D  # noqa: E402,F401
import json
import os

import numpy as np

OUT = R4D


def norm(r, T0=1000):
    T = np.array(sorted(int(k) for k in r["counts"]))
    S = np.array([r["counts"][str(t)] for t in T], dtype=float)
    return T, S / np.interp(T0, T, S)


def main():
    runs = json.load(open(os.path.join(OUT, "leakage.json"))) + json.load(open(os.path.join(OUT, "leakage_small_eps.json")))
    ctrl = {r["label"]: norm(r) for r in runs if r["eps"] == 0.0}
    runs = [r for r in runs if r["eps"] > 0 and r["T_max"] == 1000000 and r["label"] in ctrl]
    out = {}
    for fam in ("accelerator", "type II"):
        labs = sorted({r["label"] for r in runs if r["label"].startswith(fam) and r["eps"] < 3e-3})
        out[fam] = {}
        for Tm in (1e4, 3e4, 1e5, 3e5, 1e6):
            rows = []
            for j, lab in enumerate(labs):
                Tc, Sc = ctrl[lab]
                for r in runs:
                    if r["label"] == lab and r["eps"] <= 3e-3:
                        T, S = norm(r)
                        loss = 1 - np.interp(Tm, T, S) / np.interp(Tm, Tc, Sc)
                        if loss > 0:
                            rows.append((j, np.log10(r["eps"]), np.log10(loss)))
            J = len(labs)
            X = np.zeros((len(rows), J + 1))
            y = np.zeros(len(rows))
            for k, (j, le, lv) in enumerate(rows):
                X[k, j] = 1
                X[k, J] = le
                y[k] = lv
            coef, *_ = np.linalg.lstsq(X, y, rcond=None)
            r_ = y - X @ coef
            cov = (r_ @ r_ / max(1, len(y) - J - 1)) * np.linalg.inv(X.T @ X)
            out[fam][f"{Tm:.0e}"] = dict(alpha=float(coef[J]), se=float(np.sqrt(cov[J, J])), n=len(y))
        print(f"{fam:12s} alpha(T): " + "  ".join(f"T={k}: {v['alpha']:.3f}±{v['se']:.3f}" for k, v in out[fam].items()))
    json.dump(out, open(os.path.join(OUT, "leakage_vs_T.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
