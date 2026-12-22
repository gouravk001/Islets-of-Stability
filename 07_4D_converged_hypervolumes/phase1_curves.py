"""
Phase 1, steps 4-5 of the plan of 2026-11-28 (RESULTS_REGISTRY.md, B7): dense V4(K) curves of the 41 synchronized
islets, re-measured with the validated compiled leak test.

  setup  K samples per islet: the census samples (29 or 50 interior points) and the 99 interior points of a uniform
         101-point grid on the exact 4D window (so the new curve contains the old one). Box construction with the
         census code (orbit_path, orbit_at, island_boxes, islet_others -- as resonance_analysis._setup), the orbit
         path computed once per chunk of samples instead of once per sample; process pool -> p1_setup_curves.jsonl
  run    nested leak test at each sample (F = 1.15, 1.3, 1.6 to confirm box convergence along the whole curve;
         T = 1e3 ... 3e4), seed 0 (stratum 0 = the census sample at the census K values), and SALI/FTLE after 1e4 ...
         1e6 steps for a random subsample of up to 300 survivors of F = 1.3 at T = 1e4 -> p1_curves.jsonl
  peak   each curve's largest sample (F = 1.3, T = 1e4) re-measured at the same K with an independent sample of ten
         times the size (seed 7, N0 = 1e6): the maximum of noisy samples is biased upward, an independent
         re-measurement at the selected K is not; 2000 of its survivors (F = 1.3, T = 1e4) classified by SALI/FTLE
         to 1e6 steps -> p1_curves_peak.jsonl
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
SETUP = os.path.join(OUT, "p1_setup_curves.jsonl")
CURVES = os.path.join(OUT, "p1_curves.jsonl")
PEAK = os.path.join(OUT, "p1_curves_peak.jsonl")
FACTORS = np.array([1.15, 1.3, 1.6])
CPS = np.array([1000, 3000, 10000, 30000], dtype=np.int64)
# regular fractions vary along a curve and converge only after ~1e6 steps (peak study), so a smaller subsample is
# followed for longer: 300 survivors per sample to 1e6 steps (binomial error of the fraction <= 2.9% per sample)
SALI_N = np.array([10000, 30000, 100000, 300000, 1000000], dtype=np.int64)
N_CLASSIFY = 300
N_CLASSIFY_PEAK = 2000


def samples():
    """(i, family, label, Ki, window, list of K) per islet."""
    from phase3_census import islets
    isl = islets()
    cen = {(c["family"], c["label"]): c for c in json.load(open(os.path.join(OUT, "census.json")))["islets"]
           if c.get("window")}
    out = []
    for i, s in enumerate(isl):
        c = cen.get((s["family"], s["label"]))
        if c is None:
            continue
        w = c["window"]
        old = [k for k, _ in c["curve"][1:-1]]
        grid = list(np.linspace(w["Ki"], w["Kf"], 101)[1:-1])
        Ks = sorted({round(float(k), 12) for k in old + grid})
        out.append((i, s["family"], s["label"], c["Ki"], w, Ks))
    return out


def _setup_chunk(args):
    from phase3_census import islets, islet_others
    from islets4d import island_boxes, orbit_at, orbit_path
    i, Ks = args
    isl = islets()[i]
    path = orbit_path(isl["member"], isl["q"])
    rows = []
    for K in Ks:
        x = orbit_at(path, K, isl["q"])
        b = island_boxes(x, K, isl["q"]) if x is not None else None
        if b is None:
            rows.append(dict(i=i, K=K, ok=False))
            continue
        c, w, _ = b
        oth = islet_others(isl, K, c)
        rows.append(dict(i=i, K=K, ok=True, q=isl["q"], C=c.tolist(), w=w.tolist(),
                         others=np.asarray(oth).reshape(-1, 2).tolist() if oth is not None and len(oth) else []))
    return rows


def setup(chunk=20, workers=int(os.environ.get("WORKERS", 18))):
    done = set()
    if os.path.exists(SETUP):
        done = {(r["i"], round(r["K"], 12)) for r in map(json.loads, open(SETUP))}
    tasks = []
    for i, fam, lab, Ki, w, Ks in samples():
        todo = [k for k in Ks if (i, round(k, 12)) not in done]
        tasks += [(i, todo[a:a + chunk]) for a in range(0, len(todo), chunk)]
    tasks.sort(key=lambda t: -len(t[1]))
    print(f"setup: {sum(len(t[1]) for t in tasks)} samples in {len(tasks)} chunks", flush=True)
    with ProcessPoolExecutor(workers) as ex, open(SETUP, "a") as f:
        for n, rows in enumerate(ex.map(_setup_chunk, tasks), 1):
            for r in rows:
                f.write(json.dumps(r) + "\n")
            f.flush()
            if n % 20 == 0 or n == len(tasks):
                print(f"  {n}/{len(tasks)} chunks", flush=True)


def measure_sample(s, meta, classify=True):
    """One sample s (a setup row: i, K, ok, q, C, w, others) of the dense curves; meta[i] = (family, label, Ki).
    Returns the output row of p1_curves.jsonl. (Split out of run() 2026-11-29 so that phase1_pitchfork.py and
    phase1_finepeak.py use the identical code; behaviour unchanged, checked bit for bit by phase1_pitchfork.py
    check_split.) classify=False skips the SALI/FTLE classification of the survivors (the volumes are computed
    before it and do not depend on it)."""
    from measure4d import json_safe, measure
    from kernels4d import sali_kernel
    fam, lab, Ki = meta[s["i"]]
    out = dict(i=s["i"], family=fam, label=lab, Ki=Ki, K=s["K"], ok=s["ok"])
    if s["ok"]:
        C1, w, oth = np.array(s["C"]), np.array(s["w"]), np.array(s["others"]).reshape(-1, 2)
        C, q, K = np.hstack([C1, C1]), s["q"], s["K"]
        box = (4 * w[0, 0] * w[0, 1]) ** 2
        r = measure(C, w, w, K, 0.01, q, oth, oth, factors=FACTORS, checkpoints=CPS, keep_survivors=(1.3, 10000))
        out.update(json_safe(r), q=q, box_vol=box, V=(q * box * np.array(r["frac"])).tolist(),
                   V_err=(q * box * np.array(r["err"])).tolist())
        sv = r["survivors"]
        if not classify:
            pass
        elif sv is not None and len(sv[0]):
            t1, p1, t2, p2 = sv[:4]
            m = len(t1)
            pick = np.sort(np.random.default_rng(11).choice(m, min(m, N_CLASSIFY), replace=False))
            f, smin = sali_kernel(t1[pick], p1[pick], t2[pick], p2[pick], float(K), 0.01, int(SALI_N.max()), SALI_N)
            reg = (f < 0.05) & (smin > 1e-8)
            out.update(n_classified=int(len(pick)), n_survivors_1p3=int(m), frac_regular=reg.mean(axis=0).tolist(),
                       ftle_median=np.median(f, axis=0).tolist())
        else:
            out.update(n_classified=0, n_survivors_1p3=0, frac_regular=[None] * len(SALI_N))
    return out


def run():
    meta = {i: (fam, lab, Ki) for i, fam, lab, Ki, w, Ks in samples()}
    done = set()
    if os.path.exists(CURVES):
        done = {(r["i"], round(r["K"], 12)) for r in map(json.loads, open(CURVES))}
    rows = [r for r in map(json.loads, open(SETUP)) if (r["i"], round(r["K"], 12)) not in done]
    print(f"run: {len(rows)} samples", flush=True)
    t0 = time.time()
    for n, s in enumerate(rows, 1):
        out = measure_sample(s, meta)
        with open(CURVES, "a") as fo:
            fo.write(json.dumps(out) + "\n")
        if n % 100 == 0 or n == len(rows):
            print(f"  {n}/{len(rows)} samples, {time.time() - t0:.0f}s", flush=True)


def peak_sample(s, best, classify=True):
    """Independent 10x re-measurement (seed 7, N0 = 1e6, F = 1.3) at the K of the curve sample `best` (a row of
    the curves, setup row s), and SALI/FTLE classification of 2000 of its survivors (F = 1.3, T = 1e4) to 1e6 steps.
    (Split out of peak() 2026-11-29 for phase1_finepeak.py; behaviour unchanged.) classify=False (added 2026-11-29
    for phase1_finepeak.peak_T) skips the classification; the volumes are computed before it and do not change."""
    from kernels4d import sali_kernel
    from measure4d import measure
    C1, w, oth = np.array(s["C"]), np.array(s["w"]), np.array(s["others"]).reshape(-1, 2)
    box = (4 * w[0, 0] * w[0, 1]) ** 2
    r = measure(np.hstack([C1, C1]), w, w, best["K"], 0.01, s["q"], oth, oth, n_base=1000000, seed=7,
                factors=np.array([1.3]), checkpoints=CPS, keep_survivors=(1.3, 10000))
    if not classify:
        return dict(i=best["i"], family=best["family"], label=best["label"], Ki=best["Ki"], K=best["K"],
                    V_sample=[best["V"][1][t] for t in range(len(CPS))],
                    V=(s["q"] * box * np.array(r["frac"][0])).tolist(),
                    V_err=(s["q"] * box * np.array(r["err"][0])).tolist(), n_classified=0, frac_regular=None)
    t1, p1, t2, p2 = r["survivors"][:4]
    pick = np.sort(np.random.default_rng(13).choice(len(t1), min(len(t1), N_CLASSIFY_PEAK), replace=False))
    f, smin = sali_kernel(t1[pick], p1[pick], t2[pick], p2[pick], float(best["K"]), 0.01, int(SALI_N.max()), SALI_N)
    reg = (f < 0.05) & (smin > 1e-8)
    return dict(i=best["i"], family=best["family"], label=best["label"], Ki=best["Ki"], K=best["K"],
                V_sample=[best["V"][1][t] for t in range(len(CPS))],
                V=(s["q"] * box * np.array(r["frac"][0])).tolist(), V_err=(s["q"] * box * np.array(r["err"][0])).tolist(),
                n_classified=int(len(pick)), frac_regular=reg.mean(axis=0).tolist())


def peak():
    setup_ = {(r["i"], round(r["K"], 12)): r for r in map(json.loads, open(SETUP))}
    cur = {}
    for r in map(json.loads, open(CURVES)):
        if r["ok"]:
            cur.setdefault(r["i"], []).append(r)
    done = set()
    if os.path.exists(PEAK):
        done = {json.loads(l)["i"] for l in open(PEAK)}
    for i, rows in sorted(cur.items()):
        if i in done:
            continue
        best = max(rows, key=lambda r: r["V"][1][2])  # F = 1.3, T = 1e4
        out = peak_sample(setup_[(i, round(best["K"], 12))], best)
        with open(PEAK, "a") as fo:
            fo.write(json.dumps(out) + "\n")
        print(f"  peak {best['family']} {best['label']}: K = {best['K']:.6f}, V(1e4) sample {out['V_sample'][2]:.4e} "
              f"-> independent 10x sample {out['V'][2]:.4e} ({out['V'][2] / out['V_sample'][2] - 1:+.4f})", flush=True)


if __name__ == "__main__":
    {"setup": setup, "run": run, "peak": peak}[sys.argv[1]]()
