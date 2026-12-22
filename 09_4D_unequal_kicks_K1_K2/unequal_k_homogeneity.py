"""Degree of homogeneity of V_4(K_1, K_2) for unequal kicks (article Sect. 5.4).

Recomputes results/coupled_maps_4D/unequal_k_homogeneity.json from results/coupled_maps_4D/unequal_k.json (written by unequal_k.py):
at each coupling eps, the pairs (n_1, n_2) are grouped by the mode ratio n_2/n_1; for every group with at least two
pairs the degree is the slope of an unweighted least-squares fit of ln V_4 against ln K_1.
Output per eps: [ratio rounded to 4 decimals, number of pairs, slope rounded to 3 decimals].
This fit was first done by hand (RESULTS_REGISTRY.md); the script reproduces the stored file and, by default, only
compares with it (pass --write to overwrite the stored file).
"""
import os, sys  # noqa: E401  -- repository paths, see project_paths.py at the repository root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from project_paths import R2D, R4D  # noqa: E402,F401
import json
import os
import sys
from fractions import Fraction

import numpy as np

R = R4D


def homogeneity(rows):
    out = {}
    for eps in sorted({r["eps"] for r in rows}):
        groups = {}
        for r in rows:
            if r["eps"] == eps and r["V"] > 0:
                groups.setdefault(Fraction(r["n2"], r["n1"]), []).append(r)
        res = []
        for ratio in sorted(groups):
            g = groups[ratio]
            if len(g) < 2:
                continue
            slope = np.polyfit(np.log([r["K1"] for r in g]), np.log([r["V"] for r in g]), 1)[0]
            res.append([round(float(ratio), 4), len(g), round(float(slope), 3)])
        out[str(eps)] = res
    return out


if __name__ == "__main__":
    new = homogeneity(json.load(open(os.path.join(R, "unequal_k.json"))))
    path = os.path.join(R, "unequal_k_homogeneity.json")
    if "--write" in sys.argv:
        json.dump(new, open(path, "w"), indent=1)
    else:
        old = json.load(open(path))
        print("identical to the stored file" if old == new else f"DIFFERS\nstored: {old}\nnew:    {new}")
