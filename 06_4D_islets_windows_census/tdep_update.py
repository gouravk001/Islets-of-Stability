"""
After the census re-measurement (remeasure_census.py), four islets have their T = 1e4 peak at a different K
(census.json K_peak vs K_peak_v1). tdep.json (peak V4 at T = 1e3 and 3e4 for eps = 0.01, and at eps = 0) still holds
the values at the old peak for these islets; this recomputes them at the new K_peak with phase3_census.tdep_task
(the procedure that produced tdep.json) and replaces them. The old file is kept in results/coupled_maps_4D/v1_backup/.

    python 06_4D_islets_windows_census/tdep_update.py

Repository note: tdep.json is not quoted in the article; it is included because phase3_census.py report folds it into
fits.json (key T_dependence), so that report reproduces the stored fits.json.
"""
import os, sys  # noqa: E401  -- repository paths, see project_paths.py at the repository root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from project_paths import R2D, R4D  # noqa: E402,F401
import json
import os
import shutil
from concurrent.futures import ProcessPoolExecutor

from phase3_census import islets, tdep_task

OUT = R4D


def main():
    td = json.load(open(os.path.join(OUT, "tdep.json")))
    cen = {(c["family"], c["label"]): c for c in json.load(open(os.path.join(OUT, "census.json")))["islets"] if c.get("window")}
    isl = islets()
    redo = {}
    for i, s in enumerate(isl):
        c = cen.get((s["family"], s["label"]))
        if c is None:
            continue
        ks = {t["K"] for t in td if t["i"] == i}
        if any(abs(k - c["K_peak"]) > 1e-12 for k in ks):
            redo[i] = c["K_peak"]
            print(f"  {s['family']} {s['label']}: tdep at K = {sorted(ks)} -> K_peak = {c['K_peak']:.9f}")
    if not redo:
        print("tdep.json is consistent with census.json")
        return
    tasks = [(i, K, eps, T) for i, K in redo.items() for eps, T in ((0.01, 1000), (0.01, 30000), (0.0, 10000))]
    with ProcessPoolExecutor(min(len(tasks), int(os.environ.get("WORKERS", 6)))) as ex:
        new = list(ex.map(tdep_task, tasks))
    bk = os.path.join(OUT, "v1_backup", "tdep_v1.json")
    if not os.path.exists(bk):
        shutil.copy(os.path.join(OUT, "tdep.json"), bk)
    old = {(t["i"], t["eps"], t["T"]): t for t in td if t["i"] in redo}
    for t in new:
        o = old.get((t["i"], t["eps"], t["T"]))
        print(f"  i={t['i']:2d} eps={t['eps']} T={t['T']:5d}: V = {t['V']:.4e} (old K: {o['V']:.4e}, ratio {t['V'] / o['V']:.4f})")
    json.dump([t for t in td if t["i"] not in redo] + new, open(os.path.join(OUT, "tdep.json"), "w"), indent=1)
    print(f"replaced {len(new)} entries in tdep.json (backup {bk})")


if __name__ == "__main__":
    main()
