"""
Phase 3, item 3 (RESULTS_REGISTRY.md B8): is the two-factor scaling ell(T, eps) = eps^a G(T eps^b) determined by the
data? The fit is that of leakage_mechanism.collapse2 (which gave the paper's a = 0.40-0.60): a and b minimize the
mean relative spread of eps^-a ell at equal T eps^b over a log grid on the overlap of the runs (_spread), eps <= 3e-3,
ell = 1 - S_eps / S_0 from raw counts from T = 10. Here the same fit is repeated on
  (1) the stored rows of leakage_timescale.json (the paper's input; 60 checkpoints to 1e6),
  (2) group D of phase3_leak.py: the same points and K, reproducing those counts to <= 2 (R1 of phase3_leak_report),
      but counted at 101 checkpoints,
  (3) group A (other copies, 7 eps <= 3.16e-3, 5e4 points) up to T = 1e6 and up to 1e8,
each with the grid of collapse2 (12 points, b = 0.4 ... 1.6) and with that of phase3_leak_report R6 (16 points,
b = 0.3 ... 3.0). If a and b were determined by the data, these variants would agree within the quoted ranges (all
(a, b) with a spread within 10% of the smallest).

    python phase3_collapse_check.py      # -> phase3_results/p3_collapse_check.json   (light: NumPy, ~5 min)
"""
import os, sys  # noqa: E401  -- repository paths, see project_paths.py at the repository root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from project_paths import R2D, R4D  # noqa: E402,F401
import json
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
OUT = R4D
A_GRID = np.round(np.arange(0.0, 1.21, 0.05), 2)
GRIDS = {"collapse2": (12, np.round(np.arange(0.4, 1.61, 0.05), 2)),
         "report_R6": (16, np.round(np.arange(0.3, 3.01, 0.05), 2))}


def fit(rows, ngrid, bgrid):
    from leakage_mechanism import _spread
    table = {}
    for b in bgrid:
        lo = max(np.asarray(x["T"])[0] * x["eps"] ** b for x in rows)
        hi = min(np.asarray(x["T"])[-1] * x["eps"] ** b for x in rows)
        if hi <= lo:
            continue
        grid = np.logspace(np.log10(lo), np.log10(hi), ngrid)
        for a in A_GRID:
            table[(float(a), float(b))] = _spread(rows, a, b, grid)[0]
    best = min(table, key=table.get)
    near = [k for k, s in table.items() if s <= 1.1 * table[best]]
    return dict(a=best[0], b=best[1], spread=float(table[best]), a_range_10pct=[min(k[0] for k in near), max(k[0] for k in near)],
                b_range_10pct=[min(k[1] for k in near), max(k[1] for k in near)], spread_a05_b1=table.get((0.5, 1.0)))


def main():
    import phase3_leak_report as R
    rows, by = R.load()
    res = dict(method=__doc__.strip().split("\n\n")[1], stored={}, D={}, A_T1e6={}, A_T1e8={})
    old = json.load(open(os.path.join(OUT, "leakage_timescale.json")))
    for lab in ("accelerator n=1", "accelerator n=2", "accelerator n=4", "accelerator n=8"):
        rc = [x for x in old[lab]["rows"] if x["eps"] <= 3e-3 + 1e-12]
        res["stored"][lab] = {g: fit(rc, *GRIDS[g]) for g in GRIDS}
        D = [r for r in rows if r["label"] == lab and r["T_max"] == 1_000_000 and r["N"] == 100_000 and 0 < r["eps"] <= 3.2e-3]
        rcD = [dict(eps=r["eps"], T=r["T"], ell=np.maximum(1 - r["S"] / R.ctrl(by, r)["S"], 1e-12))
               for r in sorted(D, key=lambda x: x["eps"])]
        res["D"][lab] = {g: fit(rcD, *GRIDS[g]) for g in GRIDS}
        res["D"][lab]["n_checkpoints"] = int(len(D[0]["T"]))
        res["stored"][lab]["n_checkpoints"] = len(rc[0]["T"])
        print(lab, "stored", {g: (v["a"], v["b"]) for g, v in res["stored"][lab].items() if g in GRIDS},
              "D", {g: (v["a"], v["b"]) for g, v in res["D"][lab].items() if g in GRIDS}, flush=True)
    A = [r for r in rows if r["T_max"] == 100_000_000 and 0 < r["eps"] <= 3.2e-3]
    for lab in sorted({r["label"] for r in A}):
        for key, Tmax in (("A_T1e6", 1e6), ("A_T1e8", 1e8)):
            rc = []
            for r in sorted([x for x in A if x["label"] == lab], key=lambda x: x["eps"]):
                c = R.ctrl(by, r)
                sel = r["T"] <= Tmax
                rc.append(dict(eps=r["eps"], T=r["T"][sel], ell=np.maximum(1 - r["S"][sel] / c["S"][sel], 1e-12)))
            res[key][lab] = {g: fit(rc, *GRIDS[g]) for g in GRIDS}
            print(lab, key, {g: (v["a"], v["b"], round(v["spread"], 3)) for g, v in res[key][lab].items()}, flush=True)
    json.dump(res, open(os.path.join(OUT, "p3_collapse_check.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
