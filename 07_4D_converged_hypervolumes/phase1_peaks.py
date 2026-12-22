"""
Phase 1 of the plan of 2026-11-28 at the peaks of the 41 synchronized 4D islets (RESULTS_REGISTRY.md, B7).

  setup   box construction at each census peak (census.json K_peak), with the census code unchanged
          (measure4d.sync_boxes = phase3_census.volume_at construction), in a process pool -> p1_setup_peaks.json
  box     nested leak test (measure4d.measure): box factors F = 1.0-3.0 x the island extent, checkpoints
          T = 1e3-1e6, at eps = 0.01 and at eps = 0 (control: no coupling, no exchange of action), seed 0 (stratum 0
          is the census sample). Every survivor of the largest box at T = 1e4 is classified (regularity.indicators:
          FTLE/SALI after 1e4, 3e4, 1e5, 3e5, 1e6 steps (the trial showed the regular fraction still falling
          at 1e5 for eps = 0.01); frequency drift for windows of 4096 and 16384 samples of M^q); the
          per-survivor indicators go to p1_survivors/<i>_<eps>.npz -> p1_peaks.jsonl
  seeds   8 independent samples (seeds 1-8) per islet, all box factors, T = 1e3, 1e4, 3e4 -> p1_seeds.jsonl.
          The same seed is used for every islet of a run (common random numbers), as in the census; comparing
          fits across seeds gives the Monte Carlo uncertainty of the exponents including the noise that is
          correlated between copies (copies are rescaled versions of one shape, so one random sample shifts them
          alike), which the scatter of a single fit cannot show.
"""
import os, sys  # noqa: E401  -- repository paths, see project_paths.py at the repository root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from project_paths import R2D, R4D  # noqa: E402,F401
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
OUT = R4D
SETUP = os.path.join(OUT, "p1_setup_peaks.json")
PEAKS = os.path.join(OUT, "p1_peaks.jsonl")
SEEDS = os.path.join(OUT, "p1_seeds.jsonl")
SURV = os.path.join(OUT, "p1_survivors")
FACTORS = [1.0, 1.15, 1.3, 1.6, 2.0, 2.5, 3.0]
DRIFT_THR = [1e-10, 1e-9, 1e-8, 1e-7, 1e-6, 1e-5]
LONG_CP = np.array([1000, 3000, 10000, 30000, 100000, 300000, 1000000], dtype=np.int64)  # leak test to T = 1e6
SALI_LONG = np.array([10000, 30000, 100000, 300000, 1000000], dtype=np.int64)  # classifier run lengths


def _setup_task(args):
    from measure4d import sync_boxes
    i, K = args
    isl, C, w, oth = sync_boxes(i, K)
    if C is None:
        return dict(i=i, K=K, ok=False)
    return dict(i=i, K=K, ok=True, family=isl["family"], label=isl["label"], q=isl["q"], C=C.tolist(), w=w.tolist(),
                others=np.asarray(oth).reshape(-1, 2).tolist() if oth is not None and len(oth) else [])


def setup():
    from phase3_census import islets
    isl = islets()
    cen = {(c["family"], c["label"]): c for c in json.load(open(os.path.join(OUT, "census.json")))["islets"]
           if c.get("window")}
    tasks = [(i, cen[(s["family"], s["label"])]["K_peak"]) for i, s in enumerate(isl) if (s["family"], s["label"]) in cen]
    with ProcessPoolExecutor(18) as ex:
        res = list(ex.map(_setup_task, tasks))
    for r, (i, _) in zip(res, tasks):
        r["Ki"] = cen[(isl[i]["family"], isl[i]["label"])]["Ki"]
        r["maxV_census"] = cen[(isl[i]["family"], isl[i]["label"])]["maxV"]
    json.dump(res, open(SETUP, "w"))
    print(f"setup: {sum(r['ok'] for r in res)} of {len(res)} islets", flush=True)


def _classify_summary(r, ind, q, box):
    """Weighted regular fractions and regular hypervolumes per box factor for each criterion."""
    from regularity import regular_drift, regular_sali
    t1, p1, t2, p2, wgt, stratum, inbox, esc = r["survivors"]
    crit = {f"sali_{n}": regular_sali(ind, j) for j, n in enumerate(SALI_LONG)}
    for j, nw in enumerate((4096, 16384)):
        for thr in DRIFT_THR:
            crit[f"drift{nw}<{thr:.0e}"] = regular_drift(ind, thr, j)
    crit["sali_1000000&drift16384<1e-06"] = crit["sali_1000000"] & crit["drift16384<1e-06"]
    out = {}
    for name, reg in crit.items():
        frac, vreg = [], []
        for fi in range(inbox.shape[1]):
            m = inbox[:, fi]
            tot = float((wgt * m).sum())
            good = float((wgt * m * reg).sum())
            frac.append(good / tot if tot > 0 else None)
            vreg.append(q * box * good)
        out[name] = dict(frac_regular=frac, V_reg=vreg)
    return out


def box_stage(limit=None):
    from measure4d import CHECKPOINTS, json_safe, measure
    from regularity import indicators
    os.makedirs(SURV, exist_ok=True)
    setup_ = [s for s in json.load(open(SETUP)) if s["ok"]]
    done = set()
    if os.path.exists(PEAKS):
        done = {(json.loads(l)["i"], json.loads(l)["eps"]) for l in open(PEAKS)}
    for s in setup_[:limit]:
        C, w, oth = np.array(s["C"]), np.array(s["w"]), np.array(s["others"]).reshape(-1, 2)
        q, K = s["q"], s["K"]
        box = (4 * w[0, 0] * w[0, 1]) ** 2
        for eps in (0.01, 0.0):
            if (s["i"], eps) in done:
                continue
            t0 = time.time()
            r = measure(C, w, w, K, eps, q, oth, oth, factors=np.array(FACTORS), checkpoints=LONG_CP,
                        keep_survivors=(3.0, 10000))
            t_leak = time.time() - t0
            t1, p1, t2, p2, wgt, stratum, inbox, esc = r["survivors"]
            ind = indicators(t1, p1, t2, p2, K, eps, q, C[0, :2], C[0, 2:], 0, sali_n=SALI_LONG)
            t_ind = time.time() - t0 - t_leak
            np.savez_compressed(os.path.join(SURV, f"{s['i']}_{eps}.npz"), t1=t1, p1=p1, t2=t2, p2=p2, weight=wgt,
                                stratum=stratum, inbox=inbox, esc=esc, ftle=ind["ftle"], sali=ind["sali"], drift=ind["drift"],
                                nu1=ind["nu1"], nu2=ind["nu2"])
            row = json_safe(r)
            row.update(i=s["i"], family=s["family"], label=s["label"], Ki=s["Ki"], K=K, eps=eps, q=q, box_vol=box,
                       V=(q * box * np.array(r["frac"])).tolist(), V_err=(q * box * np.array(r["err"])).tolist(),
                       maxV_census=s["maxV_census"], n_classified=int(len(t1)),
                       regular=_classify_summary(r, ind, q, box), seconds_leak=t_leak, seconds_indicators=t_ind)
            with open(PEAKS, "a") as f:
                f.write(json.dumps(row) + "\n")
            print(f"  {s['family']:12s} {s['label']:10s} eps={eps}: V(1.3,1e4)/census {row['V'][2][2] / s['maxV_census']:.6f}"
                  f"  V(F)/V(1.3) at 1e4: " + " ".join(f"{row['V'][fi][2] / row['V'][2][2]:.4f}" for fi in range(len(FACTORS)))
                  + f"  regular(SALI 1e6) {row['regular']['sali_1000000']['frac_regular'][2]:.3f}"
                  + f"  surv {len(t1)}  leak {t_leak:.1f}s ind {t_ind:.1f}s", flush=True)


def seeds_stage(seeds=range(1, 9)):
    from measure4d import measure
    setup_ = [s for s in json.load(open(SETUP)) if s["ok"]]
    done = set()
    if os.path.exists(SEEDS):
        done = {(json.loads(l)["i"], json.loads(l)["seed"]) for l in open(SEEDS)}
    for s in setup_:
        C, w, oth = np.array(s["C"]), np.array(s["w"]), np.array(s["others"]).reshape(-1, 2)
        q, K = s["q"], s["K"]
        box = (4 * w[0, 0] * w[0, 1]) ** 2
        for sd in seeds:
            if (s["i"], sd) in done:
                continue
            r = measure(C, w, w, K, 0.01, q, oth, oth, seed=sd, factors=np.array(FACTORS),
                        checkpoints=np.array([1000, 10000, 30000]))
            row = dict(i=s["i"], family=s["family"], label=s["label"], Ki=s["Ki"], K=K, seed=sd, q=q,
                       V=(q * box * np.array(r["frac"])).tolist(), V_err=(q * box * np.array(r["err"])).tolist())
            with open(SEEDS, "a") as f:
                f.write(json.dumps(row) + "\n")
        print(f"  seeds done: {s['family']} {s['label']}", flush=True)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "setup":
        setup()
    elif cmd == "box":
        box_stage(int(sys.argv[2]) if len(sys.argv) > 2 else None)
    elif cmd == "seeds":
        # optional seed range: seeds <first> <last> (inclusive); default 1-8
        seeds_stage(range(int(sys.argv[2]), int(sys.argv[3]) + 1) if len(sys.argv) > 3 else range(1, 9))
