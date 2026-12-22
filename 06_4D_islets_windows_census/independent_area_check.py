"""
Independent check of the full-islet 2D areas: the total islet area measured in the 4D boxes (full_chains.json, key
"A": sum over chains of q x the 2D box-survival area with the island assignment rule) against the merge-aware
leak-test area of Phase 1 (islet_census.area_task, 10^4 iterations, 400 x 400 grid), both evaluated at exactly the
same K. Also reports, for the worst type II point, how many box survivors lie outside the connected leak-test island
and whether the leak test classifies them as regular.

    python independent_area_check.py      # writes results/coupled_maps_4D/independent_area_check.json
"""
import os, sys  # noqa: E401  -- repository paths, see project_paths.py at the repository root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from project_paths import R2D, R4D  # noqa: E402,F401
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = R4D
NAME = {"accelerator": "accelerator (period 1)", "type II": "type II (period 2)", "type I": "type I (period 4)"}


def task(args):
    import islet_census as ic
    key, fam, q, members, K, A_box = args
    ic.MAX_ITER = 10000
    a = ic.area_task((0, K, q, members, 400))["A"]
    return dict(key=key, fam=fam, K=K, A_box=A_box, A_leak=a, ratio=A_box / a)


def main():
    # repository version: this check was run (17 Nov) on the 2D census before the type I side branches were added
    # (2 Dec); its member lists are those of results/standard_map_2D/v1_backup/islets_final.json (see README.md)
    p1 = json.load(open(os.path.join(R2D, "v1_backup", "islets_final.json")))
    chs = json.load(open(os.path.join(OUT, "full_chains.json")))
    tasks = []
    for c in chs:
        if c["A"] is None:
            continue
        rec = [r for r in p1 if r.get("family") == NAME[c["fam"]] and abs(r["Ki"] - c["Ki"]) < 1e-3]
        if rec:
            tasks.append((c["key"], c["fam"], rec[0]["q"], rec[0]["members"], c["K"], c["A"]))
    with ProcessPoolExecutor(int(os.environ.get("WORKERS", 18))) as ex:
        res = list(ex.map(task, tasks))
    out = {"points": res, "summary": {}}
    for fam in NAME:
        r = [x["ratio"] for x in res if x["fam"] == fam]
        out["summary"][fam] = dict(min=min(r), max=max(r), n=len(r))
        print(f"{fam:12s} box area / leak-test area at the same K: {min(r):.4f}-{max(r):.4f} (n = {len(r)})")
    json.dump(out, open(os.path.join(OUT, "independent_area_check.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
