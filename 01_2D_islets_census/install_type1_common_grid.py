"""
Install the type I area curves measured on the common grid X = (K - K_i)K_i = j/60, j = 1..138 (extend_to_500.py
measure, records flagged paper=True in results/standard_map_2D/islets_ext500_measured.json) into islets_measured.json, the
input of `islet_census.py report`. The stored type I curves were sampled on each copy's full window, which ends at
X = 2 in 3 copies and at X = 6 in 12 (side branches), i.e. three times more coarsely inside the islet for most copies.
Only A_curve, maxA, V and dK_area of the 15 type I records change; the old files are kept in results/standard_map_2D/v1_backup/.

    python install_type1_common_grid.py      # then: python islet_census.py report
"""
import os, sys  # noqa: E401  -- repository paths, see project_paths.py at the repository root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from project_paths import R2D, R4D  # noqa: E402,F401
import json
import os
import shutil

import numpy as np

OUT = R2D
BK = os.path.join(OUT, "v1_backup")


def main():
    os.makedirs(BK, exist_ok=True)
    for f in ("islets_measured.json", "islets_final.json", "fits.json", "power_laws.png", "area_curves_rescaled.png",
              "area_curves.png"):
        dst = os.path.join(BK, f)
        if os.path.exists(os.path.join(OUT, f)) and not os.path.exists(dst):
            shutil.copy2(os.path.join(OUT, f), dst)
    meas = json.load(open(os.path.join(OUT, "islets_measured.json")))
    new = {round(r["Ki"], 6): r for r in json.load(open(os.path.join(OUT, "islets_ext500_measured.json"))) if r.get("paper")}
    assert len(new) == 15, len(new)
    n = 0
    for r in meas["islets"]:
        x = new.get(round(r["Ki"], 6))
        if x is None:
            continue
        assert r["q"] == 4 and r["members"] == x["members"], r["Ki"]
        c = np.array(x["A_curve"])
        nz = c[c[:, 1] > 0, 0]
        r.update(A_curve=x["A_curve"], maxA=x["maxA"], V=x["V"], dK_area=float(nz.max() - nz.min()) if nz.size else 0.0,
                 A_grid=x["grid"])
        n += 1
    assert n == 15, n
    json.dump(meas, open(os.path.join(OUT, "islets_measured.json"), "w"), indent=1)
    print(f"replaced the curves of {n} type I islets in islets_measured.json (backups in {BK})")


if __name__ == "__main__":
    main()
