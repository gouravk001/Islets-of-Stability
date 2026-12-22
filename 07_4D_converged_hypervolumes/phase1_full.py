"""
Phase 1, step 5 of the plan of 2026-11-28 (RESULTS_REGISTRY.md, B7): dense hypervolume curves of the 41 full islets
(all island combinations), re-measured with the validated compiled leak test.

  setup  K samples per islet: the samples of the existing full-islet curves (full_classes.json: 15 + peak, type I
         also the points around the 2D maximum) and the 49 interior points of a uniform 51-point grid on the 4D
         window of the central orbit; the islet's 2D chains and boxes at each K with phase3_full.chains_task
         (unchanged), process pool -> p1_setup_full.jsonl
  run    every island combination (full4d.classes) at every sample: class orbit by full4d.orbit4 at eps = 0.01,
         nested leak test (F = 1.3, 1.6; T = 1e3, 1e4, 3e4) with the original per-combination seed a*100 + b*10 + k
         -> p1_full.jsonl (one line per (islet, K))
  regress  checks of the run code (measure_sample) -> p1_full_regression.json: (a) rows of p1_full.jsonl
         re-measured from their setup rows must be bit-identical; (b) the chains the old run used (full_chains.json,
         at the exact old K) must reproduce every class volume of full_classes.json (F = 1.3, T = 1e4) exactly.

The old samples in the main run are NOT bit-for-bit repetitions of the old run, so their comparison with
full_classes.json is statistical, not exact: setup() takes their K rounded to 12 decimals (shift <= 5e-13), and for
types I and II the 2D chains are continued from the current Phase1 islets_final.json (changed 2026-11-28, after the
old run of 2026-11-06). Both move the orbit points by 1e-13 - 1e-11, which re-draws which weakly chaotic orbits
survive and can change box half-widths by ~1% (the box is on the plateau, F = 1.3 and 1.6 are both measured).
Check (b) is the exact test of the code; found 2026-11-29 (RESULTS_REGISTRY.md, B7).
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
SETUP = os.path.join(OUT, "p1_setup_full.jsonl")
FULL = os.path.join(OUT, "p1_full.jsonl")
FACTORS = np.array([1.3, 1.6])
CPS = np.array([1000, 10000, 30000], dtype=np.int64)


def samples():
    cen = [c for c in json.load(open(os.path.join(OUT, "census.json")))["islets"] if c.get("window")]
    old = {}
    for c in json.load(open(os.path.join(OUT, "full_classes.json"))):
        if c["eps"] == 0.01:
            old.setdefault(c["key"], set()).add(round(c["K"], 12))
    out = []
    for c in cen:
        key = c["family"] + " " + c["label"]
        w = c["window"]
        grid = {round(float(k), 12) for k in np.linspace(w["Ki"], w["Kf"], 51)[1:-1]}
        out.append((key, c["family"], c["Ki"], sorted(old.get(key, set()) | grid)))
    return out


def _setup_task(args):
    from phase3_full import chains_task
    key, fam, Ki, K = args
    r = chains_task((key, fam, Ki, K, False))
    return dict(key=key, fam=fam, Ki=Ki, K=K, q=r["q"], chains=r["chains"])


def setup(workers=int(os.environ.get("WORKERS", 18))):
    done = set()
    if os.path.exists(SETUP):
        done = {(r["key"], round(r["K"], 12)) for r in map(json.loads, open(SETUP))}
    tasks = [(key, fam, Ki, K) for key, fam, Ki, Ks in samples() for K in Ks if (key, round(K, 12)) not in done]
    print(f"setup: {len(tasks)} samples", flush=True)
    with ProcessPoolExecutor(workers) as ex, open(SETUP, "a") as f:
        for n, r in enumerate(ex.map(_setup_task, tasks, chunksize=4), 1):
            f.write(json.dumps(r) + "\n")
            f.flush()
            if n % 200 == 0 or n == len(tasks):
                print(f"  {n}/{len(tasks)}", flush=True)


def measure_sample(s, n_base=100000, seed_offset=0, factors=None, checkpoints=None):
    """One (islet, K) sample s (a setup row: key, fam, Ki, K, q, chains): every island combination (full4d.classes),
    class orbit by full4d.orbit4 at eps = 0.01, nested leak test with the original per-combination seed
    a*100 + b*10 + k. Returns the output row of p1_full.jsonl. The defaults are the dense curves (unchanged;
    parameters added 2026-11-29, checked bit for bit by phase1_finepeak_full.py check and phase1_full_dense2.py
    check); phase1_finepeak_full.py uses n_base = 1e6, seed_offset = 5000, factors = [1.3] for the independent 10x
    re-measurement at the maxima (streams 5000-5222 and 6000-6222, disjoint from the curve seeds 0-222 and their
    shells 1000-1222); phase1_full_dense2.py uses factors = [1.3], checkpoints = [1e3, 1e4] (same seeds)."""
    from full4d import classes, orbit4, orbit4_points, others_of
    from measure4d import measure
    fac = FACTORS if factors is None else np.asarray(factors, dtype=float)
    cps = CPS if checkpoints is None else np.asarray(checkpoints, dtype=np.int64)
    K, q, chains = s["K"], s["q"], s["chains"]
    out = dict(key=s["key"], fam=s["fam"], Ki=s["Ki"], K=K, q=q, n_chains=len(chains), classes=[])
    Vtot = np.zeros((len(fac), len(cps)))
    Vvar = np.zeros_like(Vtot)
    if chains:
        allpts = np.concatenate([np.array(z[1]) for z in chains])
        for a, b, k, mult in classes(len(chains), q):
            xa, ca, wa = (np.array(z) for z in chains[a])
            xb, cb, wb = (np.array(z) for z in chains[b])
            res = orbit4(np.array([*ca[0], *cb[k]]), K, 0.01, q)
            cl = dict(a=a, b=b, k=k, mult=mult, found=res is not None)
            if res is not None:
                x, ell = res
                C = orbit4_points(x, K, 0.01, q)
                H1, H2 = wa, np.roll(wb, -k, axis=0)
                r = measure(C, H1, H2, K, 0.01, q, others_of(allpts, ca[0]), others_of(allpts, cb[k]),
                            n_base=n_base, seed=seed_offset + a * 100 + b * 10 + k, factors=fac, checkpoints=cps)
                box = 16 * H1[0, 0] * H1[0, 1] * H2[0, 0] * H2[0, 1]
                V = box * np.array(r["frac"])
                E = box * np.array(r["err"])
                Vtot += mult * V
                Vvar += (mult * E) ** 2
                cl.update(elliptic=bool(ell), V=V.tolist(), V_err=E.tolist(), edge=r["edge"])
            out["classes"].append(cl)
    out.update(V=Vtot.tolist(), V_err=np.sqrt(Vvar).tolist())
    return out


def run(yield_file=None, every=100):
    """Measure every sample not yet in p1_full.jsonl. One writer at a time: an exclusive lock on p1_full.jsonl.lock
    is held for the whole run, and a second instance waits for it and then resumes from the file, so no sample is
    measured twice. yield_file: stop cleanly (before the next sample) once this file exists -- used by a low-priority
    instance that fills idle CPU and hands over to the pipeline's own instance when that one starts."""
    import fcntl
    lock = open(FULL + ".lock", "w")
    fcntl.flock(lock, fcntl.LOCK_EX)
    done = set()
    if os.path.exists(FULL):
        done = {(r["key"], round(r["K"], 12)) for r in map(json.loads, open(FULL))}
    rows = [r for r in map(json.loads, open(SETUP)) if (r["key"], round(r["K"], 12)) not in done]
    print(f"run: {len(rows)} samples", flush=True)
    t0 = time.time()
    for n, s in enumerate(rows, 1):
        if yield_file is not None and os.path.exists(yield_file):
            print(f"  {yield_file} exists: stopping after {n - 1} samples ({time.time() - t0:.0f}s)", flush=True)
            return
        out = measure_sample(s)
        with open(FULL, "a") as fo:
            fo.write(json.dumps(out) + "\n")
        if n % every == 0 or n == len(rows):
            print(f"  {n}/{len(rows)} samples, {time.time() - t0:.0f}s", flush=True)


def regress(n_new=4):
    """(a) The first n_new rows of p1_full.jsonl re-measured from their setup rows: must be bit-identical
    (determinism, and the run code before and after measure_sample was split out of run()). (b) Old samples through
    measure_sample with the chains the old run used (full_chains.json, exact old K): every class must have the same
    found / elliptic / multiplicity and the same V and error at F = 1.3, T = 1e4 as full_classes.json (eps = 0.01) --
    the end-to-end check of the run code against the code of the paper's full-islet values. Samples: the old samples
    behind the rows of (a), and the first sample of the first and of the last islet of each family."""
    res = dict(a=[], b=[])
    setup_rows = {(r["key"], round(r["K"], 12)): r for r in map(json.loads, open(SETUP))}
    stored = [json.loads(l) for l in open(FULL)][:n_new]
    for row in stored:
        t0 = time.time()
        new = json.loads(json.dumps(measure_sample(setup_rows[(row["key"], round(row["K"], 12))])))
        res["a"].append(dict(key=row["key"], K=row["K"], identical=new == row, seconds=time.time() - t0))
        print(f"(a) {row['key']:22s} K={row['K']!r}: bit-identical {new == row} ({time.time() - t0:.0f}s)", flush=True)
    oldc = {(c["key"], c["K"]): c for c in json.load(open(os.path.join(OUT, "full_chains.json")))}
    oldv = {}
    for c in json.load(open(os.path.join(OUT, "full_classes.json"))):
        if c["eps"] == 0.01:
            oldv.setdefault((c["key"], c["K"]), {})[(c["a"], c["b"], c["k"])] = c
    by_round = {(k, round(K, 12)): (k, K) for k, K in oldv}
    picks = [by_round[(r["key"], round(r["K"], 12))] for r in stored if (r["key"], round(r["K"], 12)) in by_round]
    for fam in ("accelerator", "type II", "type I"):
        keys = list(dict.fromkeys(k for k, K in oldv if oldc[(k, K)]["fam"] == fam))
        for key in (keys[0], keys[-1]):
            first = next(kK for kK in oldv if kK[0] == key)
            if first not in picks:
                picks.append(first)
    for kK in picks:
        c, o = oldc[kK], oldv[kK]
        t0 = time.time()
        row = measure_sample(dict(key=c["key"], fam=c["fam"], Ki=c["Ki"], K=c["K"], q=c["q"], chains=c["chains"]))
        new = {(cl["a"], cl["b"], cl["k"]): cl for cl in row["classes"]}
        meta_same, n_cmp, n_equal, worst = True, 0, 0, 0.0
        for k3, oc in o.items():
            cl = new.get(k3)
            if cl is None or cl["found"] != oc["found"] or cl["mult"] != oc["mult"] or (
                    oc["found"] and cl["elliptic"] != bool(oc["elliptic"])):
                meta_same = False
                continue
            if oc["found"]:
                v, e = cl["V"][0][1], cl["V_err"][0][1]  # F = 1.3, T = 1e4
                n_cmp += 1
                n_equal += int(v == oc["V"] and e == oc["err"])
                worst = max(worst, abs(v - oc["V"]) / max(abs(oc["V"]), 1e-300), abs(e - oc["err"]) / max(abs(oc["err"]), 1e-300))
        ent = dict(key=c["key"], K=c["K"], n_chains=len(c["chains"]), class_sets_equal=set(new) == set(o),
                   found_elliptic_mult_equal=meta_same, n_compared=n_cmp, n_bit_identical=n_equal,
                   max_rel_diff=worst, seconds=time.time() - t0)
        res["b"].append(ent)
        print(f"(b) {c['key']:22s} K={c['K']!r}: {len(c['chains'])} chains, classes equal {ent['class_sets_equal']}, "
              f"found/elliptic/mult equal {meta_same}, V and error bit-identical in {n_equal}/{n_cmp} classes "
              f"(max rel. diff {worst:.1e}) ({ent['seconds']:.0f}s)", flush=True)
    json.dump(res, open(os.path.join(OUT, "p1_full_regression.json"), "w"), indent=1)


if __name__ == "__main__":
    if sys.argv[1] == "run_bg":
        # low-priority filler: stops when the pipeline starts its own full run (its log file appears)
        run(yield_file=os.path.join(HERE, "phase1_full_run.log"), every=20)
    else:
        {"setup": setup, "run": run, "regress": regress}[sys.argv[1]]()
