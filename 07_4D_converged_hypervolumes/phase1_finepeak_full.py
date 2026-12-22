"""
Phase 1 (RESULTS_REGISTRY.md, B7): the maxima of the full-islet curves -- fine scan of the peak regions
(accelerator modes and type II) and an independent 10x re-measurement at each curve's largest sample (all three
families); the full-islet counterpart of phase1_finepeak.py and phase1_curves.peak.

Why. The dense full-islet curves (phase1_full.py: the old samples plus the 49 interior points of a 51-point grid,
65-73 samples per islet, Delta X = 0.02) do not resolve the fine structure of V4 near the peak, the same structure
as in the synchronized curves (accelerators X = 0.23-0.24, type II 0.19-0.20): at T = 1e4 the max V4 exponent from
the two interleaved half-grids is -4.019 / -4.012 (accelerators, all samples -4.028) and -3.988 / -4.011 (type II,
all -4.004), and its T-dependence is irregular (type II -4.014 / -4.004 / -4.015 at T = 1e3 / 1e4 / 3e4). Type I is
converged in the sampling (-4.031 / -4.030, all -4.031) and not scanned. All full-islet maxima so far are largest
samples, biased upward by the selection; the synchronized maxima have an independent 10x re-measurement (it moved
the type I exponent by 0.004), the full ones not yet.

What.
  plan    union of (a) the regions where the dense full-islet V (F = 1.3, T = 1e4; type II samples past the
          pitchfork from p1_pitchfork_full.jsonl) exceeds 0.85 of the curve's maximum, merged when closer than
          Delta X = 0.012 and padded by 0.010 (half the full grid spacing: a peak top between two grid samples lies
          within 0.01 of one), and (b) the synchronized fine-scan regions of the same islet (phase1_finepeak.plan,
          from the denser synchronized curves); sampled every Delta X = 0.001 on the grid K_i + (K_f - K_i) k / 1000
          (as phase1_finepeak.py); K already in p1_setup_full.jsonl not repeated
  setup   phase1_full._setup_task (unchanged: phase3_full.chains_task) -> p1_setup_finepeak_full.jsonl
  run     phase1_full.measure_sample with its defaults (the dense curves: per-class seeds a*100 + b*10 + k,
          F = 1.3, 1.6, T = 1e3, 1e4, 3e4) -> p1_finepeak_full.jsonl
  peak    the largest sample over dense + fine grids (F = 1.3, T = 1e4; type I: dense grid) re-measured with every
          class at N0 = 1e6, seeds 5000 + a*100 + b*10 + k, F = 1.3 only -> p1_finepeak_full_peak.jsonl
  report  -> p1_finepeak_full_report.json
  eps0_ref, eps0_report (added 2026-11-29)  the exact eps = 0 reference A^2 at the stored K and at the 10x maxima:
          test of the paper's Sect. 5.1 statement that the coupling steepens the full accelerator max V4 exponent
          -> p1_finepeak_full_eps0.jsonl, p1_finepeak_full_eps0_report.json

    python phase1_finepeak_full.py check     # measure_sample (defaults, and explicit defaults) reproduces p1_full.jsonl
    python phase1_finepeak_full.py plan      # print the plan (no output file)
    python phase1_finepeak_full.py setup     # process pool, WORKERS
    python phase1_finepeak_full.py run
    python phase1_finepeak_full.py peak
    python phase1_finepeak_full.py report
    python phase1_finepeak_full.py eps0_ref     # process pool, WORKERS (numpy, one thread per process)
    python phase1_finepeak_full.py eps0_report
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
import phase1_full as PF  # noqa: E402

OUT = R4D
PITCH = os.path.join(OUT, "p1_pitchfork_full.jsonl")
SETUP = os.path.join(OUT, "p1_setup_finepeak_full.jsonl")
FINE = os.path.join(OUT, "p1_finepeak_full.jsonl")
PEAK = os.path.join(OUT, "p1_finepeak_full_peak.jsonl")
FAMS_FINE = ("accelerator", "type II")
FAMS = ("accelerator", "type II", "type I")
THRESH, MERGE, PAD, DX = 0.85, 0.012, 0.010, 0.001
PEAK_N, PEAK_SEED = 1000000, 5000


def _census():
    return {c["family"] + " " + c["label"]: c for c in json.load(open(os.path.join(OUT, "census.json")))["islets"]
            if c.get("window")}


def _rows(path):
    """key -> rows of a full-islet curve file, type II samples past the pitchfork replaced by p1_pitchfork_full.jsonl"""
    corr = {(r["key"], round(r["K"], 12)): r for r in map(json.loads, open(PITCH))} if os.path.exists(PITCH) else {}
    cur = {}
    if os.path.exists(path):
        for r in map(json.loads, open(path)):
            cur.setdefault(r["key"], []).append(corr.get((r["key"], round(r["K"], 12)), r))
    return cur


def _V(r):
    return r["V"][0][1]  # F = 1.3, T = 1e4


def plan(verbose=False):
    """(key, family, Ki, window, intervals [(a, b)], fine K list) per scanned islet."""
    import phase1_finepeak as FP
    cen = _census()
    sync_iv = {f"{fam} {lab}": iv for i, fam, lab, w, iv, Ks in FP.plan()}
    dense_K = {(r["key"], round(r["K"], 12)) for r in map(json.loads, open(PF.SETUP))}
    out = []
    for key, rows in sorted(_rows(PF.FULL).items(), key=lambda kv: (kv[1][0]["fam"], kv[1][0]["Ki"])):
        fam = rows[0]["fam"]
        if fam not in FAMS_FINE:
            continue
        w = cen[key]["window"]
        X = np.array([(r["K"] - w["Ki"]) / (w["Kf"] - w["Ki"]) for r in rows])
        V = np.array([_V(r) for r in rows])
        iv = []
        for x in np.sort(X[V > THRESH * V.max()]):
            if iv and x - iv[-1][1] < MERGE:
                iv[-1][1] = x
            else:
                iv.append([x, x])
        iv = [(max(a - PAD, DX), min(b + PAD, 1 - DX)) for a, b in iv] + list(sync_iv.get(key, []))
        ks = sorted({k for a, b in iv for k in range(int(np.ceil(a / DX - 1e-9)), int(np.floor(b / DX + 1e-9)) + 1)})
        Ks = [round(w["Ki"] + (w["Kf"] - w["Ki"]) / 1000 * k, 12) for k in ks]
        Ks = [K for K in Ks if (key, K) not in dense_K]
        out.append((key, fam, rows[0]["Ki"], w, iv, Ks))
        if verbose:
            print(f"  {key:22s} {len(Ks):3d} fine K; regions " + ", ".join(f"{a:.3f}-{b:.3f}" for a, b in iv), flush=True)
    if verbose:
        for fam in FAMS_FINE:
            n = [len(p[5]) for p in out if p[1] == fam]
            print(f"{fam}: {sum(n)} fine samples ({min(n)}-{max(n)} per islet)", flush=True)
    return out


def check():
    """measure_sample (parameters n_base, seed_offset, factors added 2026-11-29) with its defaults and with the
    defaults given explicitly, against stored rows of p1_full.jsonl (one per family, away from the pitchfork)."""
    setup_ = {(r["key"], round(r["K"], 12)): r for r in map(json.loads, open(PF.SETUP))}
    stored = [json.loads(l) for l in open(PF.FULL)]
    ok = True
    for fam in FAMS:
        row = next(r for r in stored if r["fam"] == fam and r["n_chains"] >= 1 and _V(r) > 0)
        s = setup_[(row["key"], round(row["K"], 12))]
        for label, kw in (("defaults", {}), ("explicit", dict(n_base=100000, seed_offset=0, factors=None))):
            t0 = time.time()
            new = json.loads(json.dumps(PF.measure_sample(s, **kw)))
            same = new == row
            ok &= same
            print(f"check {row['key']:22s} K={row['K']!r} ({label}): bit-identical {same} ({time.time() - t0:.0f}s)", flush=True)
    print("check:", "PASS" if ok else "FAIL", flush=True)
    if not ok:
        sys.exit(1)


def setup(workers=int(os.environ.get("WORKERS", 18))):
    done = set()
    if os.path.exists(SETUP):
        done = {(r["key"], round(r["K"], 12)) for r in map(json.loads, open(SETUP))}
    tasks = [(key, fam, Ki, K) for key, fam, Ki, w, iv, Ks in plan() for K in Ks if (key, K) not in done]
    print(f"setup: {len(tasks)} samples", flush=True)
    with ProcessPoolExecutor(workers) as ex, open(SETUP, "a") as f:
        for n, r in enumerate(ex.map(PF._setup_task, tasks, chunksize=4), 1):
            f.write(json.dumps(r) + "\n")
            f.flush()
            if n % 200 == 0 or n == len(tasks):
                print(f"  {n}/{len(tasks)}", flush=True)


def run():
    done = set()
    if os.path.exists(FINE):
        done = {(r["key"], round(r["K"], 12)) for r in map(json.loads, open(FINE))}
    rows = [r for r in map(json.loads, open(SETUP)) if (r["key"], round(r["K"], 12)) not in done]
    print(f"run: {len(rows)} samples", flush=True)
    t0 = time.time()
    for n, s in enumerate(rows, 1):
        out = PF.measure_sample(s)
        with open(FINE, "a") as fo:
            fo.write(json.dumps(out) + "\n")
        if n % 50 == 0 or n == len(rows):
            print(f"  {n}/{len(rows)} samples, {time.time() - t0:.0f}s", flush=True)


def peak():
    sset = {(r["key"], round(r["K"], 12)): r for r in map(json.loads, open(PF.SETUP))}
    if os.path.exists(SETUP):
        sset.update({(r["key"], round(r["K"], 12)): r for r in map(json.loads, open(SETUP))})
    dense, fine = _rows(PF.FULL), _rows(FINE)
    done = set()
    if os.path.exists(PEAK):
        done = {json.loads(l)["key"] for l in open(PEAK)}
    for key in sorted(dense, key=lambda k: (dense[k][0]["fam"], dense[k][0]["Ki"])):
        if key in done or dense[key][0]["fam"] not in FAMS:
            continue
        best = max(dense[key] + fine.get(key, []), key=_V)
        k = (key, round(best["K"], 12))
        t0 = time.time()
        r = PF.measure_sample(sset[k], n_base=PEAK_N, seed_offset=PEAK_SEED, factors=[1.3])
        out = dict(key=key, fam=best["fam"], Ki=best["Ki"], K=best["K"], n_chains=r["n_chains"],
                   V_sample=[best["V"][0][t] for t in range(len(PF.CPS))], V=r["V"][0], V_err=r["V_err"][0],
                   on_fine_grid=any(round(x["K"], 12) == k[1] for x in fine.get(key, [])), classes=r["classes"],
                   n_base=PEAK_N, seed_offset=PEAK_SEED)
        with open(PEAK, "a") as fo:
            fo.write(json.dumps(out) + "\n")
        print(f"  peak {key:22s} K = {best['K']:.6f}{' (fine grid)' if out['on_fine_grid'] else ''}: V(1e4) sample "
              f"{out['V_sample'][1]:.4e} -> independent 10x {out['V'][1]:.4e} ({out['V'][1] / out['V_sample'][1] - 1:+.4f}, "
              f"err {out['V_err'][1] / out['V'][1]:.4f}) ({time.time() - t0:.0f}s)", flush=True)


def report():
    from phase1_curves_report import fit
    cen = _census()
    fr = json.load(open(os.path.join(OUT, "full_report.json")))["islets"]
    dense, fine = _rows(PF.FULL), _rows(FINE)
    pk = {r["key"]: r for r in map(json.loads, open(PEAK))} if os.path.exists(PEAK) else {}
    res, lines = {}, []
    for fam in FAMS:
        keys = sorted([k for k in dense if dense[k][0]["fam"] == fam], key=lambda k: dense[k][0]["Ki"])
        if len(keys) < 3:
            continue
        Ki = [dense[k][0]["Ki"] for k in keys]
        per = []
        for key in keys:
            w = cen[key]["window"]
            X = lambda K: (K - w["Ki"]) / (w["Kf"] - w["Ki"])  # noqa: E731
            d = sorted(dense[key], key=lambda r: r["K"])
            a = sorted(d + fine.get(key, []), key=lambda r: r["K"])
            gd, ga = [_V(r) for r in d], [_V(r) for r in a]
            jd, ja = int(np.argmax(gd)), int(np.argmax(ga))
            p = pk.get(key)
            per.append(dict(key=key, Ki=d[0]["Ki"], n_dense=len(d), n_fine=len(fine.get(key, [])),
                            stored_maxV=fr[key]["maxV_curve"], dense_max=gd[jd], X_dense_max=X(d[jd]["K"]),
                            dense_even=max(gd[0::2]), dense_odd=max(gd[1::2]), fine_max=ga[ja], X_max=X(a[ja]["K"]),
                            fine_even=max(ga[0::2]), fine_odd=max(ga[1::2]),
                            tenx=p["V"] if p else None, tenx_rel_err=(p["V_err"][1] / p["V"][1]) if p else None,
                            tenx_over_sample=(p["V"][1] / p["V_sample"][1]) if p else None))
        f = {"stored max V4": fit(Ki, [x["stored_maxV"] for x in per]),
             "dense sample max": fit(Ki, [x["dense_max"] for x in per]),
             "dense even": fit(Ki, [x["dense_even"] for x in per]), "dense odd": fit(Ki, [x["dense_odd"] for x in per]),
             "fine sample max": fit(Ki, [x["fine_max"] for x in per]),
             "fine even": fit(Ki, [x["fine_even"] for x in per]), "fine odd": fit(Ki, [x["fine_odd"] for x in per])}
        if all(x["tenx"] for x in per):
            for ti, t in enumerate(PF.CPS):
                f[f"10x T={int(t)}"] = fit(Ki, [x["tenx"][ti] for x in per])
        res[fam] = dict(fits=f, per_islet=per)
        lines.append(f"full {fam:11s} max V4 exponent (T=1e4, F=1.3): stored {f['stored max V4'][0]:.4f} | dense sample max "
                     f"{f['dense sample max'][0]:.4f} (even/odd {f['dense even'][0]:.4f} / {f['dense odd'][0]:.4f}) | fine sample max "
                     f"{f['fine sample max'][0]:.4f} (even/odd {f['fine even'][0]:.4f} / {f['fine odd'][0]:.4f})"
                     + (f" | 10x {f['10x T=10000'][0]:.4f}+-{f['10x T=10000'][1]:.4f}" if "10x T=10000" in f else ""))
        if "10x T=10000" in f:
            lines.append(f"{'':16s} 10x at T = 1e3 / 1e4 / 3e4: " + " / ".join(f"{f[f'10x T={int(t)}'][0]:.4f}" for t in PF.CPS)
                         + "; 10x / sample - 1 per islet: " + " ".join(f"{x['tenx_over_sample'] - 1:+.4f}" for x in per)
                         + f"; 10x rel. errors {min(x['tenx_rel_err'] for x in per):.4f}-{max(x['tenx_rel_err'] for x in per):.4f}")
        lines.append(f"{'':16s} fine max / dense max per islet: " + " ".join(f"{x['fine_max'] / x['dense_max']:.4f}" for x in per))
        lines.append(f"{'':16s} X of the maximum (dense -> fine): " + " ".join(f"{x['X_dense_max']:.3f}->{x['X_max']:.3f}" for x in per))
    json.dump(res, open(os.path.join(OUT, "p1_finepeak_full_report.json"), "w"), indent=1)
    print("\n".join(lines))


EPS0 = os.path.join(OUT, "p1_finepeak_full_eps0.jsonl")
GRID, GRID_CHECK = 500, 1000  # 500: the grid of full_report.json A2 (phase3_full.chains_task)
GRID_KEYS = ("accelerator n=1", "accelerator n=12")


def _area_task(args):
    """Total 2D islet area A in the box sequences at K on an n x n grid: the construction of phase3_full.chains_task
    with want_area (full_report.json A2: chains_2d, base boxes = F = 1.3, inter-chain island assignment, T = 1e4),
    with the grid size as a parameter. At eps = 0 the full-islet hypervolume is A^2 (Proposition 1 summed over the
    island combinations: the sum over chains a, b and shifts k of q a_a a_b is (sum_a q a_a)^2). numpy,
    single-threaded, deterministic (a fixed grid, no random numbers)."""
    from full4d import box_area_2d, chains_2d, others_of
    from phase3_full import T_STEPS, q_of
    key, fam, Ki, K, n = args
    t0 = time.time()
    q = q_of(fam)
    ch = chains_2d(fam, Ki, q, K)
    allpts = np.concatenate([c for _, c, _ in ch]) if ch else np.empty((0, 2))
    A = float(sum(q * box_area_2d(c, w, K, q, T=T_STEPS, n=n, others=others_of(allpts, c[0])) for _, c, w in ch))
    return dict(key=key, fam=fam, Ki=Ki, K=K, q=q, n_grid=n, n_chains=len(ch), A=A, A2=A ** 2,
                seconds=time.time() - t0)


def _chains_task_A(args):
    from phase3_full import chains_task
    key, fam, Ki, K = args
    return float(chains_task((key, fam, Ki, K, True))["A"])


def eps0_ref(workers=int(os.environ.get("WORKERS", 18))):
    """The exact eps = 0 reference of the full islets at the converged maxima.
    Why. The paper (Sect. 5.1) explains the full accelerator max V4 exponent (-4.028 at eps = 0.01; the stored maxima
    lie at the census peak K) by the coupling: at eps = 0 the same K give -3.997 +- 0.002 (full_report.json
    V_full_eps0), and the retained fraction V(0.01)/V(0) falls from 0.73 (n = 1) to 0.67-0.68 (n >= 4). The fine
    scan moves the full accelerator maxima to X = 0.228 (0.5-6.4% higher, growing with n; sample-maximum exponent
    -4.003), so the statement has to be re-tested at the new K.
    What. A^2 (_area_task, 500 x 500 grid as full_report.json) at the stored K (full_report.json K; current code,
    compared with the stored A2) and at the K of the independent 10x maximum (p1_finepeak_full_peak.jsonl), every
    islet of the three families; grid check n = 1000 for GRID_KEYS at the 10x K. The helper is first checked bit for
    bit against phase3_full.chains_task. Process pool (WORKERS): numpy work, single-threaded per process.
    -> p1_finepeak_full_eps0.jsonl"""
    from concurrent.futures import as_completed
    fr = json.load(open(os.path.join(OUT, "full_report.json")))["islets"]
    pk = {r["key"]: r for r in map(json.loads, open(PEAK))}
    have, done = {}, set()
    if os.path.exists(EPS0):
        for r in map(json.loads, open(EPS0)):
            have[(r["key"], round(r["K"], 12), r["n_grid"])] = r
            done.add((r["key"], r["which"], r["n_grid"]))
    todo = []  # (key, fam, Ki, K, n, which)
    for key in sorted(pk, key=lambda k: (FAMS.index(pk[k]["fam"]), pk[k]["Ki"])):
        p = pk[key]
        items = [("stored", fr[key]["K"], GRID), ("peak", p["K"], GRID)]
        items += [("peak", p["K"], GRID_CHECK)] if key in GRID_KEYS else []
        todo += [(key, p["fam"], p["Ki"], K, n, which) for which, K, n in items if (key, which, n) not in done]

    def kk(t):
        return t[0], round(t[3], 12), t[4]

    need = {}
    for t in todo:
        if kk(t) not in have:
            need.setdefault(kk(t), t[:5])
    print(f"eps0_ref (full islets): {len(todo)} rows to write, {len(need)} new (K, grid) values, {workers} workers",
          flush=True)

    def write(t, r):
        with open(EPS0, "a") as fo:
            fo.write(json.dumps(dict(r, which=t[5])) + "\n")
        print(f"  eps0 {t[0]:22s} {t[5]:6s} K = {t[3]:.6f} n = {t[4]}: A^2 = {r['A2']:.4e} ({r['seconds']:.0f}s)",
              flush=True)

    def store(k, r):
        have[k] = r
        need.pop(k, None)
        for t in todo:
            if kk(t) == k:
                write(t, r)

    for t in todo:
        if kk(t) in have:
            write(t, have[kk(t)])
    if not need:
        return
    with ProcessPoolExecutor(workers) as ex:
        t0 = next((t for t in todo if t[5] == "stored" and t[4] == GRID and kk(t) in need), None)
        if t0 is not None:
            fa, fb = ex.submit(_chains_task_A, t0[:4]), ex.submit(_area_task, t0[:5])
            A_ct, r0 = fa.result(), fb.result()
            print(f"  check {t0[0]}: chains_task A = {A_ct!r}, helper A = {r0['A']!r}: bit-identical {A_ct == r0['A']}; "
                  f"A2 stored (full_report.json) {fr[t0[0]]['A2']!r}, current code {r0['A2']!r}", flush=True)
            if A_ct != r0["A"]:
                sys.exit(1)
            store(kk(t0), r0)
        futs = {ex.submit(_area_task, a): k for k, a in sorted(need.items(), key=lambda kv: -kv[1][4])}
        for f in as_completed(futs):
            store(futs[f], f.result())


def eps0_report():
    """Exponents of the full-islet V(0) = A^2 and V(0.01) at the same K and the slope of the retained fraction
    R = V(0.01) / V(0) (= the difference of the two exponents): (a) the paper (full_report.json V and V_eps0, both
    at the stored K), (b) the current code at the stored K (the dense-curve row of p1_full.jsonl at that K; A^2),
    (c) the converged maxima (10x at the largest sample, T = 1e4; A^2 at its K); grid check n = 1000 / 500.
    -> printed and p1_finepeak_full_eps0_report.json"""
    from phase1_curves_report import fit
    cen = _census()
    fr = json.load(open(os.path.join(OUT, "full_report.json")))["islets"]
    pk = {r["key"]: r for r in map(json.loads, open(PEAK))}
    dense = _rows(PF.FULL)
    e = {(r["key"], r["which"], r["n_grid"]): r for r in map(json.loads, open(EPS0))}

    def dense_at(k, K):
        m = [r for r in dense.get(k, []) if abs(r["K"] - K) < 1e-8]
        return _V(m[0]) if m else None

    res, lines = {}, []
    for fam in FAMS:
        keys = sorted([k for k in pk if pk[k]["fam"] == fam], key=lambda k: pk[k]["Ki"])
        if not keys or not all((k, w, GRID) in e for k in keys for w in ("stored", "peak")):
            lines.append(f"full {fam}: incomplete")
            continue
        Ki = [pk[k]["Ki"] for k in keys]
        X = {k: (lambda K, w=cen[k]["window"]: (K - w["Ki"]) / (w["Kf"] - w["Ki"])) for k in keys}
        sets = {"paper (stored V, V_eps0)": ([fr[k]["V"] for k in keys], [fr[k]["V_eps0"] for k in keys]),
                "stored K, current code (dense row, A^2)": ([dense_at(k, fr[k]["K"]) for k in keys],
                                                            [e[(k, "stored", GRID)]["A2"] for k in keys]),
                "converged maximum (10x, A^2)": ([pk[k]["V"][1] for k in keys], [e[(k, "peak", GRID)]["A2"] for k in keys])}
        out = {}
        for name, (v1, v0) in sets.items():
            if any(v is None for v in v1):
                lines.append(f"full {fam:11s} {name}: dense row missing at a stored K")
                continue
            R = np.array(v1) / np.array(v0)
            f1, f0, fR = fit(Ki, v1), fit(Ki, v0), fit(Ki, R)
            out[name] = dict(V001=f1, V0=f0, R=fR, R_values=R.tolist())
            lines.append(f"full {fam:11s} {name:40s}: V(0.01) {f1[0]:.4f}+-{f1[1]:.4f}, V(0) {f0[0]:.4f}+-{f0[1]:.4f}, "
                         f"R slope {fR[0]:+.4f}+-{fR[1]:.4f}; R = " + " ".join(f"{x:.3f}" for x in R))
        vs = [dense_at(k, fr[k]["K"]) for k in keys]
        out["checks"] = dict(
            X_stored=[X[k](fr[k]["K"]) for k in keys], X_peak=[X[k](pk[k]["K"]) for k in keys],
            A2_stored_file_over_current=[fr[k]["A2"] / e[(k, "stored", GRID)]["A2"] for k in keys],
            Veps0_over_A2_stored=[fr[k]["V_eps0"] / fr[k]["A2"] for k in keys],
            A2_peak_over_stored=[e[(k, "peak", GRID)]["A2"] / e[(k, "stored", GRID)]["A2"] for k in keys],
            V_peak_10x_over_stored_dense=[pk[k]["V"][1] / v if v else None for k, v in zip(keys, vs)])
        c = out["checks"]
        lines.append(f"{'':16s} X stored -> 10x maximum: " + " ".join(f"{a:.3f}->{b:.3f}" for a, b in zip(c["X_stored"], c["X_peak"])))
        lines.append(f"{'':16s} A^2(10x K) / A^2(stored K): " + " ".join(f"{x:.4f}" for x in c["A2_peak_over_stored"])
                     + " | V(0.01) 10x / dense at the stored K: " + " ".join(f"{x:.4f}" if x else "-" for x in c["V_peak_10x_over_stored_dense"]))
        lines.append(f"{'':16s} stored A2 / current A2 at the stored K: {min(c['A2_stored_file_over_current']):.6f}-"
                     f"{max(c['A2_stored_file_over_current']):.6f}; stored V_eps0 / A2: {min(c['Veps0_over_A2_stored']):.4f}-"
                     f"{max(c['Veps0_over_A2_stored']):.4f}")
        res[fam] = out
    grid = {k: e[(k, "peak", GRID_CHECK)]["A2"] / e[(k, "peak", GRID)]["A2"] for k in GRID_KEYS
            if (k, "peak", GRID_CHECK) in e and (k, "peak", GRID) in e}
    res["grid_check_A2_1000_over_500"] = grid
    lines.append("grid check A^2(n = 1000) / A^2(n = 500) at the 10x K: " + ", ".join(f"{k} {v:.5f}" for k, v in grid.items()))
    json.dump(res, open(os.path.join(OUT, "p1_finepeak_full_eps0_report.json"), "w"), indent=1)
    print("\n".join(lines))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "plan":
        plan(verbose=True)
    else:
        {"check": check, "setup": setup, "run": run, "peak": peak, "report": report, "eps0_ref": eps0_ref,
         "eps0_report": eps0_report}[cmd]()
