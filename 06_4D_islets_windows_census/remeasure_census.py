"""
Re-measure the synchronized V4(K) curves of all type I and type II islets of census.json with the current code
(census settings: eps = 0.01, N = 1e5, T = 1e4, seed 0, same K samples), because the stored values of a few
points near branch points were measured around a different orbit (see RESULTS_REGISTRY.md, B1.2-B1.3).

    python remeasure_census.py run        # -> results/coupled_maps_4D/census_v2_points.jsonl (one line per point)
    python remeasure_census.py build      # -> results/coupled_maps_4D/census_v2.json (+ comparison with census.json)

census.json itself is not touched; after checking, census_v2.json replaces it (old file kept as
census_v1_stored.json) and `phase3_census.py report` regenerates fits.json.
"""
import os, sys  # noqa: E401  -- repository paths, see project_paths.py at the repository root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from project_paths import R2D, R4D  # noqa: E402,F401
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from phase3_census import islets, vol_task, OUT  # noqa: E402

PTS = os.path.join(OUT, "census_v2_points.jsonl")
# Repository version: the census that was re-measured is the first census, which census_v2.json then replaced; it is
# kept as results/coupled_maps_4D/v1_backup/census_v1_stored.json and read here (the original read census.json,
# which at the time was that file), so that `build` reproduces the stored census_v2.json.
CENSUS_V1 = os.path.join(OUT, "v1_backup", "census_v1_stored.json")
WORKERS = int(os.environ.get("WORKERS", 18))


def run():
    cen = json.load(open(CENSUS_V1))
    isl = islets()
    idx = {(s["family"], s["label"]): i for i, s in enumerate(isl)}
    done = set()
    if os.path.exists(PTS):
        for line in open(PTS):
            r = json.loads(line)
            done.add((r["i"], round(r["K"], 12)))
    tasks = []
    for r in cen["islets"]:
        if r["family"] not in ("type I", "type II") or not r.get("window"):
            continue
        i = idx[(r["family"], r["label"])]
        for K, _ in r["curve"][1:-1]:
            if (i, round(K, 12)) not in done:
                tasks.append((i, float(K), cen["eps"]))
    tasks.sort(key=lambda t: -isl[t[0]]["q"])
    print(f"{len(tasks)} points to measure ({len(done)} done)", flush=True)
    with ProcessPoolExecutor(WORKERS) as ex, open(PTS, "a") as f:
        futs = [ex.submit(vol_task, t) for t in tasks]
        for n, fu in enumerate(as_completed(futs), 1):
            f.write(json.dumps(fu.result()) + "\n")
            f.flush()
            if n % 50 == 0 or n == len(tasks):
                print(f"  {n}/{len(tasks)}", flush=True)


def build():
    cen = json.load(open(CENSUS_V1))
    isl = islets()
    idx = {(s["family"], s["label"]): i for i, s in enumerate(isl)}
    pts = {}
    for line in open(PTS):
        r = json.loads(line)
        pts[(r["i"], round(r["K"], 12))] = r
    new = json.loads(json.dumps(cen))
    print(f"{'islet':22s} {'maxV old':>11s} {'maxV new':>11s} {'change':>8s}  {'V5 change':>9s}  peak X old -> new"
          f"   V_new(old peak)/maxV_new")
    rows = []
    for r_old, r in zip(cen["islets"], new["islets"]):
        if r["family"] not in ("type I", "type II") or not r.get("window"):
            continue
        i = idx[(r["family"], r["label"])]
        inner = r_old["curve"][1:-1]
        vals = []
        for K, v in inner:
            p = pts[(i, round(K, 12))]
            assert p["ok"] or v == 0.0, (r["label"], K)
            vals.append(p["V"])
        Ks = np.array([r["window"]["Ki"]] + [K for K, _ in inner] + [r["window"]["Kf"]])
        Vs = np.array([0.0] + vals + [0.0])
        r["curve"] = [[float(k), float(v)] for k, v in zip(Ks, Vs)]
        r["maxV"] = float(Vs.max())
        r["K_peak"] = float(Ks[Vs.argmax()])
        r["V5"] = float(np.trapezoid(Vs, Ks))
        r["max_edge"] = float(max(pts[(i, round(K, 12))]["edge"] for K, _ in inner))
        Ki = r["Ki"]
        v_at_old = Vs[np.argmin(np.abs(Ks - r_old["K_peak"]))]
        line = dict(label=f"{r['family']} {r['label']}", maxV_old=r_old["maxV"], maxV_new=r["maxV"],
                    dmax=r["maxV"] / r_old["maxV"] - 1, dV5=r["V5"] / r_old["V5"] - 1,
                    Xpk_old=(r_old["K_peak"] - Ki) * Ki, Xpk_new=(r["K_peak"] - Ki) * Ki,
                    v_old_peak_frac=float(v_at_old / r["maxV"]))
        rows.append(line)
        print(f"{line['label']:22s} {line['maxV_old']:11.4e} {line['maxV_new']:11.4e} {100 * line['dmax']:+7.2f}%  "
              f"{100 * line['dV5']:+8.2f}%  {line['Xpk_old']:.3f} -> {line['Xpk_new']:.3f}   {line['v_old_peak_frac']:.4f}")
    new["remeasured"] = dict(note="type I and II curves re-measured with the current code (remeasure_census.py)",
                             comparison=rows)
    json.dump(new, open(os.path.join(OUT, "census_v2.json"), "w"), indent=1)
    moved = [x for x in rows if abs(x["Xpk_new"] - x["Xpk_old"]) > 1e-9]
    print(f"wrote census_v2.json; peak moved in {len(moved)} islets; max |change| of maxV "
          f"{100 * max(abs(x['dmax']) for x in rows):.2f}%, of V5 {100 * max(abs(x['dV5']) for x in rows):.2f}%")


if __name__ == "__main__":
    {"run": run, "build": build}[sys.argv[1]]()
