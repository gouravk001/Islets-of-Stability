"""
Phase 1 (RESULTS_REGISTRY.md, B7): fine scan of the peak regions of the dense synchronized curves (accelerator modes
and type II), to converge max V4.

Why. Along the dense curves (phase1_curves.py: 101-point grid plus the census samples, Delta X = 0.003-0.01 near
the peaks) V4(K) has real structure on the grid scale near its maximum: for accelerator modes n >= 3 a sharp local
maximum at X = 0.230 with neighbours at 0.80-0.89 (X = 0.220) and 0.95-0.97 (X = 0.232), the same X in every copy;
for type II several local maxima 0.005-0.01 wide. The largest sample then depends on where the grid points fall:
the max V4 exponent from the two interleaved half-grids is -4.024 / -3.995 (accelerator) and -4.001 / -4.011
(type II), against -4.009 / -4.010 for the smooth type I peaks (not scanned here). Noise is not the cause (1.5% per
sample, common random numbers make it smooth in K).

What. Every region where the dense V4 (F = 1.3, T = 1e4) exceeds 0.85 of the curve's maximum (regions closer than
Delta X = 0.012 merged, padded by 0.004 on both sides) is sampled every Delta X = 0.001 (the narrowest peak top seen
is ~0.008 wide at the 0.95 level, so the largest fine sample lies within ~0.5% of the local maximum); K values
already on the dense grid are not repeated. Setup and measurement with the unchanged code of the dense curves
(phase1_curves._setup_chunk, measure_sample without the SALI classification: same boxes, seed 0, factors,
checkpoints); the largest sample over the dense and fine grids is then re-measured with an independent sample of
ten times the size (phase1_curves.peak_sample: seed 7, N0 = 1e6; 2000 survivors classified).

    python phase1_finepeak.py check     # peak_sample reproduces p1_curves_peak.jsonl (accelerator n=1) bit for bit
    python phase1_finepeak.py setup     # -> p1_setup_finepeak.jsonl (process pool, WORKERS)
    python phase1_finepeak.py run       # -> p1_finepeak.jsonl
    python phase1_finepeak.py peak      # -> p1_finepeak_peak.jsonl
    python phase1_finepeak.py report    # -> p1_finepeak_report.json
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
import phase1_curves as PC  # noqa: E402

OUT = R4D
SETUP = os.path.join(OUT, "p1_setup_finepeak.jsonl")
FINE = os.path.join(OUT, "p1_finepeak.jsonl")
PEAK = os.path.join(OUT, "p1_finepeak_peak.jsonl")
FAMS = ("accelerator", "type II")
THRESH, MERGE, PAD, DX = 0.85, 0.012, 0.004, 0.001


def _dense():
    cur = {}
    for r in map(json.loads, open(PC.CURVES)):
        if r["ok"]:
            cur.setdefault(r["i"], []).append(r)
    return cur


def plan():
    """(i, family, label, window, intervals [(a, b)], fine K list) per scanned islet."""
    cen = {(c["family"], c["label"]): c for c in json.load(open(os.path.join(OUT, "census.json")))["islets"] if c.get("window")}
    dense_K = {(r["i"], round(r["K"], 12)) for r in map(json.loads, open(PC.SETUP))}
    out = []
    for i, rows in sorted(_dense().items()):
        fam, lab = rows[0]["family"], rows[0]["label"]
        if fam not in FAMS:
            continue
        w = cen[(fam, lab)]["window"]
        X = np.array([(r["K"] - w["Ki"]) / (w["Kf"] - w["Ki"]) for r in rows])
        V = np.array([r["V"][1][2] for r in rows])
        iv = []
        for x in np.sort(X[V > THRESH * V.max()]):
            if iv and x - iv[-1][1] < MERGE:
                iv[-1][1] = x
            else:
                iv.append([x, x])
        iv = [(max(a - PAD, DX), min(b + PAD, 1 - DX)) for a, b in iv]
        ks = sorted({k for a, b in iv for k in range(int(np.ceil(a / DX - 1e-9)), int(np.floor(b / DX + 1e-9)) + 1)})
        Ks = [round(w["Ki"] + (w["Kf"] - w["Ki"]) / 1000 * k, 12) for k in ks]
        Ks = [K for K in Ks if (i, K) not in dense_K]
        out.append((i, fam, lab, w, iv, Ks))
    return out


def check():
    """phase1_curves.peak_sample (split out of peak() 2026-11-29) against the stored 10x row of accelerator n=1."""
    setup_ = {(r["i"], round(r["K"], 12)): r for r in map(json.loads, open(PC.SETUP))}
    stored = [json.loads(l) for l in open(PC.PEAK)][0]
    best = max(_dense()[stored["i"]], key=lambda r: r["V"][1][2])
    t0 = time.time()
    new = json.loads(json.dumps(PC.peak_sample(setup_[(stored["i"], round(best["K"], 12))], best)))
    same = new == stored
    print(f"check peak_sample {stored['family']} {stored['label']} K={stored['K']!r}: bit-identical {same} "
          f"({time.time() - t0:.0f}s)", flush=True)
    t0 = time.time()
    nc = json.loads(json.dumps(PC.peak_sample(setup_[(stored["i"], round(best["K"], 12))], best, classify=False)))
    same_nc = nc["V"] == stored["V"] and nc["V_err"] == stored["V_err"]
    print(f"check peak_sample(classify=False): V and V_err bit-identical {same_nc} ({time.time() - t0:.0f}s)", flush=True)
    if not (same and same_nc):
        sys.exit(1)
    return same and same_nc


def setup(chunk=10, workers=int(os.environ.get("WORKERS", 8))):
    done = set()
    if os.path.exists(SETUP):
        done = {(r["i"], round(r["K"], 12)) for r in map(json.loads, open(SETUP))}
    tasks = []
    for i, fam, lab, w, iv, Ks in plan():
        todo = [K for K in Ks if (i, K) not in done]
        tasks += [(i, todo[a:a + chunk]) for a in range(0, len(todo), chunk)]
    print(f"setup: {sum(len(t[1]) for t in tasks)} samples in {len(tasks)} chunks", flush=True)
    with ProcessPoolExecutor(workers) as ex, open(SETUP, "a") as f:
        for n, rows in enumerate(ex.map(PC._setup_chunk, tasks), 1):
            for r in rows:
                f.write(json.dumps(r) + "\n")
            f.flush()
            if n % 20 == 0 or n == len(tasks):
                print(f"  {n}/{len(tasks)} chunks", flush=True)


def run():
    meta = {i: (fam, lab, Ki) for i, fam, lab, Ki, w, Ks in PC.samples()}
    done = set()
    if os.path.exists(FINE):
        done = {(r["i"], round(r["K"], 12)) for r in map(json.loads, open(FINE))}
    rows = [r for r in map(json.loads, open(SETUP)) if (r["i"], round(r["K"], 12)) not in done]
    print(f"run: {len(rows)} samples", flush=True)
    t0 = time.time()
    for n, s in enumerate(rows, 1):
        out = PC.measure_sample(s, meta, classify=False)
        with open(FINE, "a") as fo:
            fo.write(json.dumps(out) + "\n")
        if n % 50 == 0 or n == len(rows):
            print(f"  {n}/{len(rows)} samples, {time.time() - t0:.0f}s", flush=True)


def peak():
    sset = {(r["i"], round(r["K"], 12)): r for r in map(json.loads, open(PC.SETUP))}
    sset.update({(r["i"], round(r["K"], 12)): r for r in map(json.loads, open(SETUP))})
    old = {(r["i"], round(r["K"], 12)): r for r in map(json.loads, open(PC.PEAK))}
    fine = {}
    for r in map(json.loads, open(FINE)):
        if r["ok"]:
            fine.setdefault(r["i"], []).append(r)
    done = set()
    if os.path.exists(PEAK):
        done = {json.loads(l)["i"] for l in open(PEAK)}
    dense = _dense()
    for i in sorted(fine):
        if i in done:
            continue
        best = max(dense[i] + fine[i], key=lambda r: r["V"][1][2])  # F = 1.3, T = 1e4
        k = (i, round(best["K"], 12))
        if k in old:  # the dense maximum stays the maximum: its 10x re-measurement exists
            out = dict(old[k], reused_from="p1_curves_peak.jsonl")
        else:
            out = PC.peak_sample(sset[k], best)
        out["on_fine_grid"] = any(round(r["K"], 12) == k[1] for r in fine[i])
        with open(PEAK, "a") as fo:
            fo.write(json.dumps(out) + "\n")
        print(f"  peak {best['family']} {best['label']}: K = {best['K']:.6f}, V(1e4) sample {out['V_sample'][2]:.4e} "
              f"-> independent 10x {out['V'][2]:.4e} ({out['V'][2] / out['V_sample'][2] - 1:+.4f})"
              + (" [dense maximum kept]" if "reused_from" in out else ""), flush=True)


PEAKT = os.path.join(OUT, "p1_finepeak_peakT.jsonl")
T_OTHER = ((0, 1000), (1, 3000), (3, 30000))  # checkpoint index, T; T = 1e4 is peak() / phase1_curves.peak


def peak_T():
    """max V4 at T = 1e3, 3e3, 3e4 as the maximum over K at that T. Why: the 10x values of peak() are all taken at
    the K of the T = 1e4 maximum, but the maximum moves with T (accelerators n >= 3: X = 0.236, 0.232, 0.228, 0.225 at
    T = 1e3 ... 3e4 on the dense + fine grids). What: the largest sample at each T over dense + fine grids
    (type I: dense grid, its maxima are resolved) re-measured independently, phase1_curves.peak_sample without the
    classification (seed 7, N0 = 1e6, F = 1.3; the 10x of a K already re-measured is reused, its checkpoints carry
    every T) -> p1_finepeak_peakT.jsonl (one row per islet and T)."""
    sset = {(r["i"], round(r["K"], 12)): r for r in map(json.loads, open(PC.SETUP))}
    sset.update({(r["i"], round(r["K"], 12)): r for r in map(json.loads, open(SETUP))})
    have = {}
    for p in (PC.PEAK, PEAK):
        for r in map(json.loads, open(p)):
            have[(r["i"], round(r["K"], 12))] = r
    rows = _dense()
    for r in map(json.loads, open(FINE)):
        if r["ok"]:
            rows[r["i"]].append(r)
    done = set()
    if os.path.exists(PEAKT):
        for r in map(json.loads, open(PEAKT)):
            done.add((r["i"], r["T"]))
            have[(r["i"], round(r["K"], 12))] = r
    for i in sorted(rows):
        for ti, T in T_OTHER:
            if (i, T) in done:
                continue
            best = max(rows[i], key=lambda r: r["V"][1][ti])  # F = 1.3
            k = (i, round(best["K"], 12))
            t0 = time.time()
            if k in have:
                out = {kk: have[k][kk] for kk in ("i", "family", "label", "Ki", "K", "V", "V_err")}
                out.update(V_sample=[best["V"][1][t] for t in range(len(PC.CPS))], reused=True)
            else:
                out = PC.peak_sample(sset[k], best, classify=False)
                have[k] = out
            out.update(T=T, t_index=ti)
            with open(PEAKT, "a") as fo:
                fo.write(json.dumps(out) + "\n")
            print(f"  peak_T {best['family']} {best['label']} T={T}: K = {best['K']:.6f}, sample {best['V'][1][ti]:.4e} -> "
                  f"10x {out['V'][ti]:.4e} ({out['V'][ti] / best['V'][1][ti] - 1:+.4f})" + (" [reused]" if out.get("reused") else "")
                  + f" ({time.time() - t0:.0f}s)", flush=True)


def report_T():
    """max V4 exponents at every T from the 10x at the per-T maxima (T = 1e4: peak() / phase1_curves.peak), and the
    T-drift exponent(T) - exponent(1e4) as the slope of the ratio of the per-T maxima (same islets) -> printed and
    p1_finepeak_peakT_report.json"""
    from phase1_curves_report import fit
    t4 = {r["i"]: r for r in map(json.loads, open(PC.PEAK))}
    t4.update({r["i"]: r for r in map(json.loads, open(PEAK))})
    pt = {}
    for r in map(json.loads, open(PEAKT)):
        pt[(r["i"], r["T"])] = r
    res, lines = {}, []
    for fam in ("accelerator", "type II", "type I"):
        ids = sorted([i for i in t4 if t4[i]["family"] == fam], key=lambda i: t4[i]["Ki"])
        if not all((i, T) in pt for i in ids for _, T in T_OTHER):
            continue
        Ki = [t4[i]["Ki"] for i in ids]
        val = {10000: [t4[i]["V"][2] for i in ids]}
        for ti, T in T_OTHER:
            val[T] = [pt[(i, T)]["V"][ti] for i in ids]
        f = {T: fit(Ki, v) for T, v in sorted(val.items())}
        d = {T: fit(Ki, np.array(val[T]) / np.array(val[10000])) for T in val if T != 10000}
        res[fam] = dict(fits={str(T): v for T, v in f.items()}, drift={str(T): v for T, v in d.items()},
                        K={str(T): [pt[(i, T)]["K"] if T != 10000 else t4[i]["K"] for i in ids] for T in val})
        lines.append(f"{fam:11s} max V4 exponent at the per-T maxima (10x), T = 1e3 / 3e3 / 1e4 / 3e4: "
                     + " / ".join(f"{f[T][0]:.4f}+-{f[T][1]:.4f}" for T in sorted(f))
                     + "; exponent(T) - exponent(1e4): " + ", ".join(f"{T:.0e}: {d[T][0]:+.4f}+-{d[T][1]:.4f}" for T in sorted(d)))
    json.dump(res, open(os.path.join(OUT, "p1_finepeak_peakT_report.json"), "w"), indent=1)
    print("\n".join(lines))


EPS0 = os.path.join(OUT, "p1_finepeak_eps0.jsonl")


def _eps0_task(args):
    """a at one K (islets4d.box_area_2d: numpy, single-threaded, deterministic -- a fixed grid, no random numbers)"""
    from islets4d import box_area_2d
    i, K, s = args
    t0 = time.time()
    a = box_area_2d(np.array(s["C"]), np.array(s["w"]), K, s["q"], T=10000, n=600,
                    others=np.array(s["others"]).reshape(-1, 2))
    return i, K, float(a), time.time() - t0


def eps0_ref(workers=int(os.environ.get("WORKERS", 18))):
    """The exact eps = 0 reference V4(0) = q a^2 (Proposition 1; a = 2D box area with the same boxes, island
    assignment and T = 1e4 as the 4D leak test, 600 x 600 grid: islets4d.box_area_2d, as resonance_analysis.ref_task)
    at three K per synchronized islet: the census peak, the K of the dense 10x maximum (p1_curves_peak.jsonl) and of
    the fine 10x maximum (p1_finepeak_peak.jsonl; type I: the dense one). The synchronized counterpart of the paper's
    Sect. 5.1 statement "the coupling steepens the exponent", which the paper makes for the full accelerator islets
    (max V4 -4.028 at eps = 0.01 against -3.997 at eps = 0, same K; re-tested at the converged full maxima by
    phase1_finepeak_full.py eps0_ref); at the synchronized census peaks the same comparison gives -4.024 against
    -3.996 (RESULTS_REGISTRY.md B7). box_area_2d is numpy (single-threaded) and deterministic, so the new K values
    run in a process pool (WORKERS; changed 2026-11-29 from a sequential loop, which used one core of 20): the
    result does not depend on the process or the order -- checked bit for bit against a stored row before the run.
    -> p1_finepeak_eps0.jsonl"""
    cen = {(c["family"], c["label"]): c for c in json.load(open(os.path.join(OUT, "census.json")))["islets"] if c.get("window")}
    sset = {(r["i"], round(r["K"], 12)): r for r in map(json.loads, open(PC.SETUP))}
    sset.update({(r["i"], round(r["K"], 12)): r for r in map(json.loads, open(SETUP))})
    dpk = {r["i"]: r for r in map(json.loads, open(PC.PEAK))}
    fpk = {r["i"]: r for r in map(json.loads, open(PEAK))}
    cache, done = {}, set()
    if os.path.exists(EPS0):
        for r in map(json.loads, open(EPS0)):
            cache[(r["i"], round(r["K"], 12))] = r
            done.add((r["i"], r["which"]))
    todo = []
    for i in sorted(dpk):
        d = dpk[i]
        Kc = round(cen[(d["family"], d["label"])]["K_peak"], 12)
        for which, K in (("census", Kc), ("dense", round(d["K"], 12)), ("fine", round(fpk[i]["K"], 12) if i in fpk else round(d["K"], 12))):
            if (i, which) not in done:
                todo.append((i, which, K))
    need = sorted({(i, K) for i, which, K in todo if (i, K) not in cache})
    print(f"eps0_ref: {len(todo)} rows to write, {len(need)} new K values, {workers} workers", flush=True)

    def write(i, which, K):
        r = dict(cache[(i, K)])
        r["which"] = which
        with open(EPS0, "a") as fo:
            fo.write(json.dumps(r) + "\n")
        print(f"  eps0 {r['family']} {r['label']} {which:6s} K = {K:.6f}: q a^2 = {r['qa2']:.4e}", flush=True)

    for i, which, K in todo:
        if (i, K) in cache:
            write(i, which, K)
    if not need:
        return
    with ProcessPoolExecutor(workers) as ex:
        if cache:
            (i0, K0), r0 = next(iter(cache.items()))
            a0 = ex.submit(_eps0_task, (i0, K0, sset[(i0, K0)])).result()[2]
            print(f"  check: pool a = {a0!r}, stored (sequential) a = {r0['a']!r}: bit-identical {a0 == r0['a']}", flush=True)
            if a0 != r0["a"]:
                sys.exit(1)
        for i, K, a, sec in ex.map(_eps0_task, [(i, K, sset[(i, K)]) for i, K in need]):
            d, s = dpk[i], sset[(i, K)]
            cache[(i, K)] = dict(i=i, family=d["family"], label=d["label"], Ki=d["Ki"], K=K, q=s["q"], a=a,
                                 qa2=float(s["q"] * a ** 2), seconds=sec)
            for j, which, KK in todo:
                if j == i and KK == K:
                    write(i, which, K)


def eps0_report():
    """Exponents of V4(0) = q a^2 and of V4(0.01) at the same K (census peaks: census values; dense and fine maxima:
    the 10x values), and the slope of the retained fraction R = V4(0.01) / V4(0) (= the difference of the two
    exponents, from the same K) -> printed and p1_finepeak_eps0_report.json"""
    from phase1_curves_report import fit
    cen = {(c["family"], c["label"]): c for c in json.load(open(os.path.join(OUT, "census.json")))["islets"] if c.get("window")}
    dpk = {r["i"]: r for r in map(json.loads, open(PC.PEAK))}
    fpk = {r["i"]: r for r in map(json.loads, open(PEAK))}
    e0 = {}
    for r in map(json.loads, open(EPS0)):
        e0[(r["i"], r["which"])] = r
    res, lines = {}, []
    for fam in ("accelerator", "type II", "type I"):
        ids = sorted([i for i in dpk if dpk[i]["family"] == fam], key=lambda i: dpk[i]["Ki"])
        Ki = [dpk[i]["Ki"] for i in ids]
        res[fam] = {}
        for which in ("census", "dense", "fine"):
            if not all((i, which) in e0 for i in ids):
                continue
            v0 = [e0[(i, which)]["qa2"] for i in ids]
            if which == "census":
                v1 = [cen[(fam, dpk[i]["label"])]["maxV"] for i in ids]
            elif which == "dense":
                v1 = [dpk[i]["V"][2] for i in ids]
            else:
                v1 = [(fpk[i] if i in fpk else dpk[i])["V"][2] for i in ids]
            R = np.array(v1) / np.array(v0)
            f0, f1, fR = fit(Ki, v0), fit(Ki, v1), fit(Ki, R)
            res[fam][which] = dict(V0=f0, V001=f1, R=fR, R_values=R.tolist())
            lines.append(f"{fam:11s} {which:6s} K: V4(0) exponent {f0[0]:.4f}+-{f0[1]:.4f}, V4(0.01) {f1[0]:.4f}+-{f1[1]:.4f}, "
                         f"R slope {fR[0]:+.4f}+-{fR[1]:.4f}; R = {R.min():.3f}-{R.max():.3f} (first {R[0]:.3f}, last {R[-1]:.3f})")
    json.dump(res, open(os.path.join(OUT, "p1_finepeak_eps0_report.json"), "w"), indent=1)
    print("\n".join(lines))


def report():
    from phase1_curves_report import fit
    cen = {(c["family"], c["label"]): c for c in json.load(open(os.path.join(OUT, "census.json")))["islets"] if c.get("window")}
    dense, oldpk = _dense(), {r["i"]: r for r in map(json.loads, open(PC.PEAK))}
    fine = {}
    for r in map(json.loads, open(FINE)):
        if r["ok"]:
            fine.setdefault(r["i"], []).append(r)
    newpk = {r["i"]: r for r in map(json.loads, open(PEAK))} if os.path.exists(PEAK) else {}
    res, lines = {}, []
    for fam in FAMS:
        ids = sorted([i for i in fine if dense[i][0]["family"] == fam], key=lambda i: dense[i][0]["Ki"])
        if len(ids) < 3:
            continue
        Ki = [dense[i][0]["Ki"] for i in ids]
        per = []
        for i in ids:
            w = cen[(fam, dense[i][0]["label"])]["window"]
            allr = sorted(dense[i] + fine[i], key=lambda r: r["K"])
            g = [r["V"][1][2] for r in allr]
            Xs = [(r["K"] - w["Ki"]) / (w["Kf"] - w["Ki"]) for r in allr]
            j = int(np.argmax(g))
            jd = int(np.argmax([r["V"][1][2] for r in dense[i]]))
            per.append(dict(i=i, label=dense[i][0]["label"], Ki=dense[i][0]["Ki"], dense_max=dense[i][jd]["V"][1][2],
                            X_dense_max=(dense[i][jd]["K"] - w["Ki"]) / (w["Kf"] - w["Ki"]), fine_max=g[j], X_max=Xs[j],
                            max_even=max(g[0::2]), max_odd=max(g[1::2]), dense_10x=oldpk[i]["V"][2],
                            fine_10x=newpk[i]["V"][2] if i in newpk else None))
        f = {"dense sample max": fit(Ki, [d["dense_max"] for d in per]),
             "dense 10x": fit(Ki, [d["dense_10x"] for d in per]),
             "fine sample max": fit(Ki, [d["fine_max"] for d in per]),
             "fine even": fit(Ki, [d["max_even"] for d in per]), "fine odd": fit(Ki, [d["max_odd"] for d in per])}
        if all(d["fine_10x"] for d in per):
            f["fine 10x"] = fit(Ki, [d["fine_10x"] for d in per])
        res[fam] = dict(fits=f, per_islet=per)
        lines.append(f"{fam:12s} max V4 exponent (T=1e4, F=1.3): dense sample max {f['dense sample max'][0]:.4f}, dense 10x "
                     f"{f['dense 10x'][0]:.4f} | fine sample max {f['fine sample max'][0]:.4f} (even/odd {f['fine even'][0]:.4f} / "
                     f"{f['fine odd'][0]:.4f})" + (f", fine 10x {f['fine 10x'][0]:.4f}+-{f['fine 10x'][1]:.4f}" if "fine 10x" in f else ""))
        lines.append(f"{'':12s} fine max / dense max per islet: " + " ".join(f"{d['fine_max'] / d['dense_max']:.4f}" for d in per))
        lines.append(f"{'':12s} X of the maximum (dense -> fine): " + " ".join(f"{d['X_dense_max']:.3f}->{d['X_max']:.3f}" for d in per))
    json.dump(res, open(os.path.join(OUT, "p1_finepeak_report.json"), "w"), indent=1)
    print("\n".join(lines))


if __name__ == "__main__":
    {"check": check, "setup": setup, "run": run, "peak": peak, "report": report, "peak_T": peak_T,
     "report_T": report_T, "eps0_ref": eps0_ref, "eps0_report": eps0_report}[sys.argv[1]]()
