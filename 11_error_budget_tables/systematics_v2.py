"""
Measured systematic uncertainties for every fitted exponent (review: "combined errors in Tables 1 and 2").
Extends systematics.py, which re-measured only the peaks (max A, max V4).

  2D (types I, II, accelerator modes, period-doubled accelerator modes): A(K) re-measured on a common reduced grid
     (every 4th point of the stored 121-point grid + the near-peak points) with the base settings (1e4 leak-test
     iterations, 400^2 grid) and two alternatives (3e4 iterations; 800^2 grid). From each: max A, V (trapezoid,
     A = 0 at the window ends) and the 1%-area length; exponents refitted; spread = systematic uncertainty.
     The base run is also a reproducibility check against the stored curves.
  4D synchronized islets (all 41): V4 at ~15 of the census K samples and at the peak, with box 2.0 x the island
     extent (T = 1e4) and with T = 3e4 (box 1.3); base values from census_v2.json (current code). From each:
     max V4 (at the peak K) and V5 (trapezoid over the subset, V4 = 0 at the window ends); exponents refitted.

    python systematics_v2.py run2d        # -> results/coupled_maps_4D/systematics_v2_2d.jsonl
    python systematics_v2.py run4d        # -> results/coupled_maps_4D/systematics_v2_4d.jsonl
    python systematics_v2.py runfull      # -> results/coupled_maps_4D/systematics_v2_full.jsonl (every class of every
                                          #    full islet at its maximum: base re-run, boxes x 2.0/1.3, T = 3e4)
    python systematics_v2.py report       # -> results/coupled_maps_4D/systematics_v2_report.json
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
OUT = R4D
# Repository version: run2d and report used the 2D census before the type I curves were moved to the common grid
# (28 Nov); that file is kept as results/standard_map_2D/v1_backup/islets_final.json and read here, so that the
# 2D sample points match systematics_v2_2d.jsonl and `report` reproduces the stored systematics_v2_report.json.
P1 = os.path.join(R2D, "v1_backup", "islets_final.json")
F2D = os.path.join(OUT, "systematics_v2_2d.jsonl")
F4D = os.path.join(OUT, "systematics_v2_4d.jsonl")
WORKERS = int(os.environ.get("WORKERS", 18))
FAM2D = ("type I (period 4)", "type II (period 2)", "accelerator (period 1)", "accelerator doubled (period 2)")
SET2D = ((10000, 400), (30000, 400), (10000, 800))


# ---------------------------------------------------------------- 2D
def subset_2d(r):
    """Interior K of the stored curve that lie on every 4th point of the 121-point grid, plus the near-peak points
    (those not on the 121-point grid); duplicates removed."""
    Ks = np.unique(np.round([k for k, _ in r["A_curve"][1:-1]], 12))
    grid = np.linspace(r["Ki"], r["Kf"], 121)
    out = []
    for k in Ks:
        j = int(np.argmin(np.abs(grid - k)))
        on_grid = abs(grid[j] - k) < 1e-9
        if (on_grid and j % 4 == 0) or not on_grid:
            out.append(float(k))
    return out


def task2d(args):
    import islet_census as ic
    key, q, members, K, max_iter, n_grid = args
    ic.MAX_ITER = max_iter
    return dict(key=key, K=K, max_iter=max_iter, n_grid=n_grid, A=float(ic.area_task((0, K, q, members, n_grid))["A"]))


def run2d():
    d = json.load(open(P1))
    done = set()
    if os.path.exists(F2D):
        for line in open(F2D):
            x = json.loads(line)
            done.add((x["key"], round(x["K"], 12), x["max_iter"], x["n_grid"]))
    tasks = []
    for r in d:
        if r.get("family") not in FAM2D or not r.get("A_curve"):
            continue
        key = f"{r['family']}|{r['Ki']:.6f}"
        for K in subset_2d(r):
            for it, ng in SET2D:
                if (key, round(K, 12), it, ng) not in done:
                    tasks.append((key, r["q"], r["members"], K, it, ng))
    tasks.sort(key=lambda t: -(t[1] * t[4] * t[5] ** 2))
    print(f"{len(tasks)} 2D area evaluations ({len(done)} done)", flush=True)
    with ProcessPoolExecutor(WORKERS) as ex, open(F2D, "a") as f:
        futs = [ex.submit(task2d, t) for t in tasks]
        for n, fu in enumerate(as_completed(futs), 1):
            f.write(json.dumps(fu.result()) + "\n")
            f.flush()
            if n % 200 == 0 or n == len(tasks):
                print(f"  {n}/{len(tasks)}", flush=True)


# ---------------------------------------------------------------- 4D
def subset_4d(rec, n=15):
    inner = [k for k, _ in rec["curve"][1:-1]]
    idx = np.unique(np.round(np.linspace(0, len(inner) - 1, n)).astype(int))
    ks = sorted({float(inner[j]) for j in idx} | {float(rec["K_peak"])})
    return ks


def task4d(args):
    """Both 4D alternatives at one K with one setup: boxes at 1.3 x extent are scaled by 2.0/1.3 for the box
    alternative (island_boxes multiplies the island extent by BOX_FACTOR, so this is identical)."""
    from resonance_analysis import _setup
    from islets4d import escape_volume_4d
    i, K = args
    isl, _, s = _setup(i, K)
    out = dict(i=i, family=isl["family"], label=isl["label"], K=K)
    if s is None:
        out.update(ok=False)
        return out
    c, w, oth = s
    a = escape_volume_4d(c, w * (2.0 / 1.3), K, isl["q"], 0.01, N=100000, T=10000, seed=0, others=oth)
    b = escape_volume_4d(c, w, K, isl["q"], 0.01, N=100000, T=30000, seed=0, others=oth)
    out.update(ok=True, V_box2=float(a["V"]), err_box2=float(a["err"]), edge_box2=float(a["edge"]),
               V_T3e4=float(b["V"]), err_T3e4=float(b["err"]))
    return out


def run4d(census="census_v2.json"):
    from phase3_census import islets
    cen = json.load(open(os.path.join(OUT, census)))["islets"]
    isl = islets()
    idx = {(s["family"], s["label"]): i for i, s in enumerate(isl)}
    done = set()
    if os.path.exists(F4D):
        for line in open(F4D):
            x = json.loads(line)
            done.add((x["i"], round(x["K"], 12)))
    tasks = []
    for rec in cen:
        if not rec.get("window"):
            continue
        i = idx[(rec["family"], rec["label"])]
        for K in subset_4d(rec):
            if (i, round(K, 12)) not in done:
                tasks.append((i, K))
    tasks.sort(key=lambda t: -isl[t[0]]["q"])
    print(f"{len(tasks)} 4D points ({len(done)} done)", flush=True)
    with ProcessPoolExecutor(WORKERS) as ex, open(F4D, "a") as f:
        futs = [ex.submit(task4d, t) for t in tasks]
        for n, fu in enumerate(as_completed(futs), 1):
            f.write(json.dumps(fu.result()) + "\n")
            f.flush()
            if n % 50 == 0 or n == len(tasks):
                print(f"  {n}/{len(tasks)}", flush=True)


# ---------------------------------------------------------------- full islets at their maxima
F5C = os.path.join(OUT, "systematics_v2_full.jsonl")


def full_tasks():
    """Every island combination (class) of every full islet at the K where the full hypervolume is largest
    (full_report.json), with the stored chains and boxes (full_chains.json): base re-run, boxes x 2.0/1.3, T = 3e4."""
    fr = json.load(open(os.path.join(OUT, "full_report.json")))["islets"]
    fc = json.load(open(os.path.join(OUT, "full_classes.json")))
    ch = {(c["key"], round(c["K"], 9)): c for c in json.load(open(os.path.join(OUT, "full_chains.json")))}
    tasks = []
    for key, r in fr.items():
        kmax, _ = max(r["curve"], key=lambda x: x[1])
        chains = ch[(key, round(kmax, 9))]["chains"]
        q = {"accelerator": 1, "type II": 2, "type I": 4}[r["family"]]
        for c in fc:
            if c["key"] == key and abs(c["K"] - kmax) < 1e-9 and c["eps"] == 0.01:
                for setting in ("base", "box2", "T3e4"):
                    tasks.append((key, r["family"], r["Ki"], kmax, q, chains, c["a"], c["b"], c["k"], c["mult"],
                                  setting, c["V"]))
    return tasks


def task_full(args):
    """phase3_full.class_task with the alternative settings."""
    from full4d import orbit4, orbit4_points, class_volume, others_of
    key, fam, Ki, K, q, chains, a, b, k, mult, setting, v_stored = args
    scale = 2.0 / 1.3 if setting == "box2" else 1.0
    T = 30000 if setting == "T3e4" else 10000
    xa, ca, wa = (np.array(z) for z in chains[a])
    xb, cb, wb = (np.array(z) for z in chains[b])
    out = dict(key=key, fam=fam, Ki=Ki, K=K, a=a, b=b, k=k, mult=mult, setting=setting, V_stored=v_stored)
    res = orbit4(np.array([*ca[0], *cb[k]]), K, 0.01, q)
    if res is None:
        out.update(V=0.0, err=0.0, found=False)
        return out
    x, _ = res
    allpts = np.concatenate([np.array(z[1]) for z in chains])
    v, err, edge = class_volume(orbit4_points(x, K, 0.01, q), wa * scale, np.roll(wb, -k, axis=0) * scale, K, q, 0.01,
                                N=100000, T=T, seed=a * 100 + b * 10 + k,
                                others1=others_of(allpts, ca[0]), others2=others_of(allpts, cb[k]))
    out.update(V=float(v), err=float(err), edge=float(edge), found=True)
    return out


def runfull():
    done = set()
    if os.path.exists(F5C):
        for line in open(F5C):
            x = json.loads(line)
            done.add((x["key"], x["a"], x["b"], x["k"], x["setting"]))
    tasks = [t for t in full_tasks() if (t[0], t[6], t[7], t[8], t[10]) not in done]
    tasks.sort(key=lambda t: -(t[4] * (3 if t[10] == "T3e4" else 1)))
    print(f"{len(tasks)} full-islet class runs ({len(done)} done)", flush=True)
    with ProcessPoolExecutor(WORKERS) as ex, open(F5C, "a") as f:
        futs = [ex.submit(task_full, t) for t in tasks]
        for n, fu in enumerate(as_completed(futs), 1):
            f.write(json.dumps(fu.result()) + "\n")
            f.flush()
            if n % 50 == 0 or n == len(tasks):
                print(f"  {n}/{len(tasks)}", flush=True)


# ---------------------------------------------------------------- report
def _slope(K, Y):
    K, Y = np.asarray(K, float), np.asarray(Y, float)
    ok = Y > 0
    return float(np.polyfit(np.log10(K[ok]), np.log10(Y[ok]), 1)[0]), int(ok.sum())


def report():
    import islet_census as ic
    out = {}
    lines = []
    # ---- 2D
    d = {f"{r['family']}|{r['Ki']:.6f}": r for r in json.load(open(P1)) if r.get("family") in FAM2D and r.get("A_curve")}
    meas = {}
    for line in open(F2D):
        x = json.loads(line)
        meas.setdefault((x["key"], x["max_iter"], x["n_grid"]), {})[round(x["K"], 12)] = x["A"]
    # reproducibility of the stored curves by the base setting
    rel = []
    for key, r in d.items():
        st = {round(k, 12): a for k, a in r["A_curve"]}
        for k, a in meas.get((key, 10000, 400), {}).items():
            if st.get(k, 0) > 0:
                rel.append(abs(a / st[k] - 1))
    if rel:
        out["2D_base_vs_stored"] = dict(n=len(rel), median=float(np.median(rel)), max=float(np.max(rel)))
        lines.append(f"2D base setting vs stored A(K): {len(rel)} points, median rel. diff {np.median(rel):.1e}, "
                     f"max {np.max(rel):.1e}")
    names = {(10000, 400): "base", (30000, 400): "3e4 it.", (10000, 800): "800^2"}
    for fam in FAM2D:
        keys = [k for k in d if k.startswith(fam + "|")]
        res = {}
        for st, nm in names.items():
            Ki, mA, V, L = [], [], [], []
            for key in keys:
                r = d[key]
                pts = meas.get((key, *st), {})
                sub = subset_2d(r)
                if not all(round(k, 12) in pts for k in sub):
                    continue
                Ks = np.array([r["Ki"]] + sub + [r["Kf"]])
                As = np.array([0.0] + [pts[round(k, 12)] for k in sub] + [0.0])
                Ki.append(r["Ki"])
                mA.append(As.max())
                V.append(np.trapezoid(As, Ks))
                L.append(ic.length_from_area(np.c_[Ks, As]))
            if len(Ki) >= 3:
                res[nm] = dict(n=len(Ki), maxA=_slope(Ki, mA)[0], V=_slope(Ki, V)[0], dK1pct=_slope(Ki, L)[0])
        spread = {q: float(max(v[q] for v in res.values()) - min(v[q] for v in res.values())) for q in ("maxA", "V", "dK1pct")} if len(res) == 3 else None
        out[f"2D {fam}"] = dict(slopes=res, spread=spread)
        lines.append(f"2D {fam:32s} " + "; ".join(f"{nm}: maxA {v['maxA']:.4f} V {v['V']:.4f} dK1% {v['dK1pct']:.4f} (n={v['n']})"
                                                     for nm, v in res.items()) + (f" | spread maxA {spread['maxA']:.4f} V {spread['V']:.4f} dK1% {spread['dK1pct']:.4f}" if spread else " | incomplete"))
    # ---- 4D synchronized
    cen = {(c["family"], c["label"]): c for c in json.load(open(os.path.join(OUT, "census.json")))["islets"] if c.get("window")}
    alt = {}
    if os.path.exists(F4D):
        for line in open(F4D):
            x = json.loads(line)
            alt[(x["family"], x["label"], round(x["K"], 12))] = x
    for fam in ("accelerator", "type II", "type I"):
        recs = sorted([c for c in cen.values() if c["family"] == fam], key=lambda c: c["Ki"])
        res = {}
        for nm in ("base", "box 2.0", "T = 3e4"):
            Ki, mV, V5 = [], [], []
            for c in recs:
                sub = subset_4d(c)
                base = {round(k, 12): v for k, v in c["curve"]}
                if nm == "base":
                    vals = [base[round(k, 12)] for k in sub]
                    vpk = c["maxV"]
                else:
                    f = "V_box2" if nm == "box 2.0" else "V_T3e4"
                    try:
                        vals = [alt[(fam, c["label"], round(k, 12))].get(f, 0.0) for k in sub]
                        vpk = alt[(fam, c["label"], round(c["K_peak"], 12))].get(f, 0.0)
                    except KeyError:
                        continue
                Ks = np.array([c["window"]["Ki"]] + sub + [c["window"]["Kf"]])
                Vs = np.array([0.0] + vals + [0.0])
                Ki.append(c["Ki"])
                mV.append(vpk)
                V5.append(np.trapezoid(Vs, Ks))
            if len(Ki) >= 3:
                res[nm] = dict(n=len(Ki), maxV=_slope(Ki, mV)[0], V5=_slope(Ki, V5)[0])
        spread = {q: float(max(v[q] for v in res.values()) - min(v[q] for v in res.values())) for q in ("maxV", "V5")} if len(res) == 3 else None
        out[f"4D sync {fam}"] = dict(slopes=res, spread=spread)
        lines.append(f"4D sync {fam:12s} " + "; ".join(f"{nm}: maxV {v['maxV']:.4f} V5 {v['V5']:.4f} (n={v['n']})" for nm, v in res.items())
                     + (f" | spread maxV {spread['maxV']:.4f} V5 {spread['V5']:.4f}" if spread else " | incomplete"))
    # ---- full islets at their maxima
    if os.path.exists(F5C):
        fr = json.load(open(os.path.join(OUT, "full_report.json")))["islets"]
        rows = [json.loads(l) for l in open(F5C)]
        tot = {}
        for x in rows:
            tot.setdefault((x["key"], x["setting"]), []).append(x)
        base_rel = []
        for fam in ("accelerator", "type II", "type I"):
            keys = sorted([k for k, r in fr.items() if r["family"] == fam], key=lambda k: fr[k]["Ki"])
            res = {}
            for nm in ("base", "box2", "T3e4"):
                Ki, V = [], []
                for k in keys:
                    xs = tot.get((k, nm))
                    if not xs:
                        continue
                    Ki.append(fr[k]["Ki"])
                    V.append(sum(x["mult"] * x["V"] for x in xs))
                    if nm == "base":
                        base_rel.append(abs(V[-1] / fr[k]["maxV_curve"] - 1))
                if len(Ki) >= 3:
                    res[nm] = dict(n=len(Ki), maxV=_slope(Ki, V)[0])
            res["stored"] = dict(n=len(keys), maxV=_slope([fr[k]["Ki"] for k in keys], [fr[k]["maxV_curve"] for k in keys])[0])
            sl = [v["maxV"] for nm, v in res.items() if nm in ("stored", "box2", "T3e4")]
            spread = float(max(sl) - min(sl)) if len(sl) == 3 else None
            out[f"full {fam}"] = dict(slopes=res, spread_maxV=spread)
            lines.append(f"full    {fam:12s} " + "; ".join(f"{nm}: maxV {v['maxV']:.4f} (n={v['n']})" for nm, v in res.items())
                         + (f" | spread maxV {spread:.4f}" if spread is not None else " | incomplete"))
        if base_rel:
            out["full_base_vs_stored"] = dict(n=len(base_rel), median=float(np.median(base_rel)), max=float(np.max(base_rel)))
            lines.append(f"full base re-run vs stored maxV_curve: {len(base_rel)} islets, median rel. diff "
                         f"{np.median(base_rel):.1e}, max {np.max(base_rel):.1e}")
    print("\n".join(lines))
    json.dump(out, open(os.path.join(OUT, "systematics_v2_report.json"), "w"), indent=1)
    print("wrote systematics_v2_report.json")


if __name__ == "__main__":
    {"run2d": run2d, "run4d": run4d, "runfull": runfull, "report": report}[sys.argv[1]]()
