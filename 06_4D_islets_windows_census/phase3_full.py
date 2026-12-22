"""
Full 4D islets (all combinations of an islet's 2D islands) for every islet of the Phase 3 census.

    python phase3_full.py run      # peaks at eps = 0.01 and 0, curves (accelerator, type II), eps = 0.1, 0.3
    python phase3_full.py type1    # full 4D curves across the type I windows
    python phase3_full.py report   # fits of the full hypervolume, decomposition, coupling

Uses full4d.py; jobs are (islet, K, eps, class) so that type I islets with many chains spread over all cores.
"""
import os, sys  # noqa: E401  -- repository paths, see project_paths.py at the repository root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from project_paths import R2D, R4D  # noqa: E402,F401
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

from full4d import chains_2d, classes, orbit4, orbit4_points, class_volume, box_area_2d, others_of

OUT = R4D
WORKERS = int(os.environ.get("WORKERS", 18))
N_MC, T_STEPS = 100000, 10000


def load(name):
    with open(os.path.join(OUT, name)) as f:
        return json.load(f)


def save(name, data):
    with open(os.path.join(OUT, name), "w") as f:
        json.dump(data, f, indent=1)


def run_parallel(fn, tasks, label):
    out = []
    with ProcessPoolExecutor(WORKERS) as ex:
        futs = [ex.submit(fn, t) for t in tasks]
        for i, f in enumerate(as_completed(futs), 1):
            out.append(f.result())
            if i % max(1, len(tasks) // 10) == 0 or i == len(tasks):
                print(f"    [{label}] {i}/{len(tasks)}", flush=True)
    return out


def q_of(fam):
    return {"accelerator": 1, "type II": 2, "type I": 4}[fam]


def chains_task(args):
    """(key, fam, Ki, K) -> chains and (at eps = 0) total 2D islet area in the box sequences."""
    key, fam, Ki, K, want_area = args
    q = q_of(fam)
    ch = chains_2d(fam, Ki, q, K)
    allpts = np.concatenate([c for _, c, _ in ch]) if ch else np.empty((0, 2))
    A = (sum(q * box_area_2d(c, w, K, q, T=T_STEPS, n=500, others=others_of(allpts, c[0])) for _, c, w in ch)
         if want_area else None)
    return dict(key=key, fam=fam, Ki=Ki, K=K, q=q, A=A,
                chains=[(x.tolist(), c.tolist(), w.tolist()) for x, c, w in ch])


def class_task(args):
    key, fam, Ki, K, q, eps, chains, a, b, k, mult = args
    xa, ca, wa = (np.array(z) for z in chains[a])
    xb, cb, wb = (np.array(z) for z in chains[b])
    res = orbit4(np.array([*ca[0], *cb[k]]), K, eps, q)
    if res is None:
        return dict(key=key, K=K, eps=eps, a=a, b=b, k=k, mult=mult, V=0.0, err=0.0, found=False,
                    diagonal=bool(a == b and k == 0))
    x, ell = res
    allpts = np.concatenate([np.array(z[1]) for z in chains])
    v, err, edge = class_volume(orbit4_points(x, K, eps, q), wa, np.roll(wb, -k, axis=0), K, q, eps,
                                N=N_MC, T=T_STEPS, seed=a * 100 + b * 10 + k,
                                others1=others_of(allpts, ca[0]), others2=others_of(allpts, cb[k]))
    return dict(key=key, K=K, eps=eps, a=a, b=b, k=k, mult=mult, V=float(v), err=float(err), edge=edge,
                elliptic=ell, found=True, diagonal=bool(a == b and k == 0))


def run():
    cen = load("census.json")
    isl = [r for r in cen["islets"] if r.get("window")]
    # (islet, K) points: peaks of every islet; ~15-point curves for accelerator and type II islets
    points = []
    for r in isl:
        key = r["family"] + " " + r["label"]
        points.append((key, r["family"], r["Ki"], r["K_peak"], True))
        if r["family"] != "type I":
            w = r["window"]
            for K in np.linspace(w["Ki"], w["Kf"], 17)[1:-1]:
                points.append((key, r["family"], r["Ki"], float(K), False))
    chs = run_parallel(chains_task, points, "chains")
    save("full_chains.json", chs)
    tasks = []
    for c in chs:
        peak = c["A"] is not None
        eps_list = [0.01] + ([0.0, 0.1, 0.3] if peak and c["fam"] != "type I" else [0.0] if peak else [])
        for eps in eps_list:
            for a, b, k, mult in classes(len(c["chains"]), c["q"]):
                tasks.append((c["key"], c["fam"], c["Ki"], c["K"], c["q"], eps, c["chains"], a, b, k, mult))
    tasks.sort(key=lambda t: -t[4])
    print(f"  {len(tasks)} class volumes")
    res = run_parallel(class_task, tasks, "classes")
    save("full_classes.json", res)


def run_type1_curves():
    """Full 4D curves V4_full(K) across each type I window (15 interior points), eps = 0.01."""
    cen = load("census.json")
    points = []
    for r in cen["islets"]:
        if r["family"] == "type I" and r.get("window"):
            w = r["window"]
            points += [(r["family"] + " " + r["label"], r["family"], r["Ki"], float(K), False)
                       for K in np.linspace(w["Ki"], w["Kf"], 17)[1:-1]]
    chs = run_parallel(chains_task, points, "type I chains")
    tasks = [(c["key"], c["fam"], c["Ki"], c["K"], c["q"], 0.01, c["chains"], a, b, k, mult)
             for c in chs for a, b, k, mult in classes(len(c["chains"]), c["q"])]
    print(f"  {len(tasks)} class volumes")
    res = run_parallel(class_task, tasks, "type I classes")
    save("full_chains.json", load("full_chains.json") + chs)
    save("full_classes.json", load("full_classes.json") + res)


def run_extra():
    """
    (1) islets added since the last run (extended copies): peak (eps = 0.01, 0) and a 15-point curve;
    (2) type I peaks: the full islet at eps = 0 is (total 2D islet area)^2, so its peak sits at the peak K* of
        the Phase 1 area curve (all chains). Sample 9 values of K densely around K* (+- one Phase 1 refinement
        step) for every type I copy, plus an eps = 0 exactness point at K*.
    """
    cen = load("census.json")
    isl = [r for r in cen["islets"] if r.get("window")]
    done = {c["key"] for c in load("full_chains.json")}
    p1 = {round(r["Ki"], 3): r for r in json.load(open(os.path.join(R2D,
                                                                      "islets_final.json")))
          if r.get("family") == "type I (period 4)"}
    points = []
    for r in isl:
        key = r["family"] + " " + r["label"]
        if key not in done:
            points.append((key, r["family"], r["Ki"], r["K_peak"], True))
            w = r["window"]
            points += [(key, r["family"], r["Ki"], float(K), False) for K in np.linspace(w["Ki"], w["Kf"], 17)[1:-1]]
        if r["family"] == "type I" and not os.environ.get("SKIP_DENSE"):
            a = p1.get(round(r["Ki"], 3))
            if a is None or not a.get("A_curve"):
                continue
            c = np.array(a["A_curve"])
            Kstar = float(c[c[:, 1].argmax(), 0])
            h = (a["Kf"] - a["Ki"]) / 120
            points.append((key, r["family"], r["Ki"], Kstar, True))
            points += [(key, r["family"], r["Ki"], float(K), False) for K in np.linspace(Kstar - h, Kstar + h, 9)
                       if abs(K - Kstar) > 1e-12]
    chs = run_parallel(chains_task, points, "chains (extra)")
    tasks = []
    for c in chs:
        eps_list = [0.01] + (([0.0, 0.1, 0.3] if c["fam"] != "type I" else [0.0]) if c["A"] is not None else [])
        for eps in eps_list:
            for a, b, k, mult in classes(len(c["chains"]), c["q"]):
                tasks.append((c["key"], c["fam"], c["Ki"], c["K"], c["q"], eps, c["chains"], a, b, k, mult))
    tasks.sort(key=lambda t: -t[4])
    print(f"  {len(tasks)} class volumes")
    res = run_parallel(class_task, tasks, "classes (extra)")
    save("full_chains.json", load("full_chains.json") + chs)
    save("full_classes.json", load("full_classes.json") + res)


def fit(x, y):
    x, y = np.log10(x), np.log10(y)
    (s, c), cov = np.polyfit(x, y, 1, cov=True)
    return float(s), float(np.sqrt(cov[0, 0])), float(c)


def report():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cen = {r["family"] + " " + r["label"]: r for r in load("census.json")["islets"] if r.get("window")}
    chs = load("full_chains.json")
    res = load("full_classes.json")
    area = {(c["key"], round(c["K"], 9)): c for c in chs}
    tot = {}
    for r in res:
        d = tot.setdefault((r["key"], round(r["K"], 9), r["eps"]), dict(V=0.0, Vd=0.0, var=0.0, n=0, lost=0))
        d["V"] += r["mult"] * r["V"]
        d["var"] += (r["mult"] * r["err"]) ** 2
        d["Vd"] += r["mult"] * r["V"] if r["diagonal"] else 0.0
        d["n"] += 1
        d["lost"] += 0 if r["found"] else 1
    fams = ("accelerator", "type II", "type I")
    out = {"islets": {}}
    print(f"{'islet':24s} {'chains':>6} {'classes':>7} {'V_full(0)/A^2':>13} {'V_full':>10} {'off-diag share':>14}"
          f" {'K_i^4 V_full':>12} {'0.1/0.01':>8} {'0.3/0.01':>8}")
    for key, r in cen.items():
        # full islets were measured at the synchronized peak of the census at that time; after the type I/II
        # re-measurement (remeasure_census.py) that K is stored as K_peak_v1
        k_meas = r.get("K_peak_v1", r["K_peak"])
        kp = round(k_meas, 9)
        v1, v0 = tot.get((key, kp, 0.01)), tot.get((key, kp, 0.0))
        if not v1:
            print(f"  WARNING: no full-islet measurement for {key} at K = {k_meas} -- islet left out")
            continue
        A = area[(key, kp)]["A"]
        e1, e3 = tot.get((key, kp, 0.1)), tot.get((key, kp, 0.3))
        row = dict(Ki=r["Ki"], K=k_meas, chains=len(area[(key, kp)]["chains"]), V=v1["V"], V_diag=v1["Vd"],
                   V_eps0=v0["V"], A2=A ** 2, off_share=1 - v1["Vd"] / v1["V"] if v1["V"] else 0,
                   r01=e1["V"] / v1["V"] if e1 else None, r03=e3["V"] / v1["V"] if e3 else None,
                   r01_off=(e1["V"] - e1["Vd"]) / (v1["V"] - v1["Vd"]) if e1 and v1["V"] > v1["Vd"] else None,
                   r01_diag=e1["Vd"] / v1["Vd"] if e1 and v1["Vd"] else None,
                   r03_off=(e3["V"] - e3["Vd"]) / (v1["V"] - v1["Vd"]) if e3 and v1["V"] > v1["Vd"] else None,
                   r03_diag=e3["Vd"] / v1["Vd"] if e3 and v1["Vd"] else None,
                   unfound=v1["lost"])
        out["islets"][key] = dict(family=r["family"], **row)
        print(f"{key:24s} {row['chains']:6d} {v1['n']:7d} {v0['V'] / A ** 2:13.4f} {v1['V']:10.3e} {row['off_share']:14.3f}"
              f" {r['Ki'] ** 4 * v1['V']:12.2f} {row['r01'] or 0:8.3f} {row['r03'] or 0:8.3f}")
    # eps = 0 exactness at every point where the 2D islet area was computed
    ex = []
    for c in chs:
        t = tot.get((c["key"], round(c["K"], 9), 0.0))
        if c["A"] and t:
            ex.append(t["V"] / c["A"] ** 2)
    out["eps0_ratio_range"] = [float(min(ex)), float(max(ex)), len(ex)]
    print(f"\neps = 0: V_full / (2D islet area)^2 = {min(ex):.4f} - {max(ex):.4f} at {len(ex)} points")
    # independent check: total 2D islet area from the box sequences (sum over chains, island assignment rule)
    # against the Phase 1 merge-aware leak-test area at the same K (linear interpolation of the Phase 1 curve;
    # for type I the dense points are centred on a Phase 1 sample, where no interpolation is needed)
    p1 = json.load(open(os.path.join(R2D, "islets_final.json")))
    p1name = {"accelerator": "accelerator (period 1)", "type II": "type II (period 2)", "type I": "type I (period 4)"}
    indep = {}
    for c in chs:
        if not c["A"]:
            continue
        rec = [r for r in p1 if r.get("family") == p1name[c["fam"]] and abs(r["Ki"] - c["Ki"]) < 1e-3
               and r.get("A_curve")]
        if not rec:
            continue
        cv = np.array(sorted(rec[0]["A_curve"]))
        j = int(np.argmin(np.abs(cv[:, 0] - c["K"])))
        exact = abs(cv[j, 0] - c["K"]) < 1e-9
        A1 = float(cv[j, 1]) if exact else float(np.interp(c["K"], cv[:, 0], cv[:, 1]))
        t = tot.get((c["key"], round(c["K"], 9), 0.0))
        if A1 > 0:
            indep.setdefault(c["fam"], []).append(dict(key=c["key"], K=c["K"], A_boxes=c["A"], A_phase1=A1,
                                                       ratio=c["A"] / A1, on_phase1_sample=bool(exact),
                                                       sqrtV0_over_A1=float(np.sqrt(t["V"]) / A1) if t else None))
    out["independent_area_check"] = indep
    for fam, rows in indep.items():
        r_ = [x["ratio"] for x in rows]
        e_ = [x["ratio"] for x in rows if x["on_phase1_sample"]]
        v_ = [x["sqrtV0_over_A1"] for x in rows if x["sqrtV0_over_A1"]]
        print(f"  {fam:12s} A_boxes / A_phase1 = {min(r_):.3f} - {max(r_):.3f} ({len(r_)} points"
              + (f"; at Phase 1 samples {min(e_):.3f} - {max(e_):.3f}, {len(e_)} points" if e_ else "") + ")"
              + (f";  sqrt(V_full(eps=0)) / A_phase1 = {min(v_):.3f} - {max(v_):.3f}" if v_ else ""))
    # share of the hypervolume (eps = 0.01) around class orbits that are not elliptic-elliptic at the sampled K
    peaks = {(c["key"], round(c["K"], 9)) for c in chs if c["A"] is not None}
    nonell = {}
    for (key, K, eps), d in tot.items():
        if eps != 0.01 or d["V"] <= 0:
            continue
        rows = [r for r in res if r["key"] == key and round(r["K"], 9) == K and r["eps"] == 0.01 and r["found"]]
        v_ne = sum(r["mult"] * r["V"] for r in rows if not r.get("elliptic", True))
        fam_ = key.split(" K_i")[0].split(" n=")[0]
        nonell.setdefault((fam_, "peaks" if (key, K) in peaks else "curves"), []).append(v_ne / d["V"])
    out["non_elliptic_share"] = {f"{f} {w}": [float(min(v)), float(np.median(v)), float(max(v)), len(v)]
                                 for (f, w), v in nonell.items()}
    for (f, w), v in sorted(nonell.items()):
        print(f"  {f:12s} share of V_full in non-elliptic class orbits ({w:6s}): min {min(v):.3f}  median "
              f"{np.median(v):.3f}  max {max(v):.3f}  ({len(v)} points)")
    # curves: peak and 5D volume of the full islet
    for key, r in cen.items():
        if r["family"] == "type I" and not any(k[0] == key and k[1] != round(r["K_peak"], 9) for k in tot):
            continue
        # every sampled K of this islet; a point where the island has zero area (no chain found) counts as V = 0
        pts = sorted((K, tot[(key, K, 0.01)]["V"] if (key, K, 0.01) in tot else 0.0)
                     for K in {round(c["K"], 9) for c in chs if c["key"] == key})
        w = r["window"]
        Ks = np.array([w["Ki"]] + [p[0] for p in pts] + [w["Kf"]])
        Vs = np.array([0.0] + [p[1] for p in pts] + [0.0])
        o = np.argsort(Ks)
        out["islets"][key]["maxV_curve"] = float(Vs.max())
        out["islets"][key]["V5"] = float(np.trapezoid(Vs[o], Ks[o]))
        out["islets"][key]["curve"] = [[float(a), float(b)] for a, b in zip(Ks[o], Vs[o])]
    print()
    out["fits"] = {}
    for fam in fams:
        rows = [v for v in out["islets"].values() if v["family"] == fam and v["V"] > 0]
        Ki = [v["Ki"] for v in rows]
        f = {"V_full_peak": fit(Ki, [v["V"] for v in rows]), "V_full_eps0": fit(Ki, [v["V_eps0"] for v in rows])}
        if all("maxV_curve" in v for v in rows):
            f["maxV_curve"] = fit(Ki, [v["maxV_curve"] for v in rows])
            f["V5"] = fit(Ki, [v["V5"] for v in rows])
        out["fits"][fam] = {k: dict(slope=s, se=se) for k, (s, se, _) in f.items()}
        print(f"  {fam:12s} " + "  ".join(f"{k}: {s:.3f}±{se:.3f}" for k, (s, se, _) in f.items())
              + f"   (n = {len(rows)})")
    save("full_report.json", out)

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    for fam, col in zip(fams, ("tab:red", "tab:green", "tab:purple")):
        rows = sorted([v for v in out["islets"].values() if v["family"] == fam and v["V"] > 0], key=lambda v: v["Ki"])
        Ki = np.array([v["Ki"] for v in rows])
        axes[0].loglog(Ki, [v["V"] for v in rows], "o-", color=col, ms=4, lw=1,
                       label=f"{fam}: full, slope {out['fits'][fam]['V_full_peak']['slope']:.3f}")
        axes[0].loglog(Ki, [v["V_diag"] for v in rows], "x:", color=col, ms=4, lw=1, label=f"{fam}: synchronized only")
        axes[1].plot(Ki, [v["off_share"] for v in rows], "o-", color=col, ms=4, lw=1, label=fam)
    axes[0].set_xlabel(r"$K_i$")
    axes[0].set_ylabel(r"peak $V_4$")
    axes[0].set_title(r"Full 4D islet vs synchronized part ($\epsilon$ = 0.01)")
    axes[0].grid(alpha=0.3, which="both")
    axes[0].legend(fontsize=7)
    axes[1].set_xlabel(r"$K_i$")
    axes[1].set_ylabel("share of the hypervolume in off-diagonal islands")
    axes[1].set_ylim(0, 1)
    axes[1].set_title("Off-diagonal share is the same for every copy")
    axes[1].grid(alpha=0.3)
    axes[1].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "full_islets.png"), dpi=140)


def run_peaks(fam="type II"):
    """Full islet at the current census peak (eps = 0.01, 0, 0.1, 0.3) for every islet of a family whose peak
    point is missing (after the census peaks were refined)."""
    cen = load("census.json")
    have = {(c["key"], round(c["K"], 9)) for c in load("full_chains.json")}
    points = [(r["family"] + " " + r["label"], r["family"], r["Ki"], r["K_peak"], True) for r in cen["islets"]
              if r["family"] == fam and r.get("window") and (r["family"] + " " + r["label"], round(r["K_peak"], 9)) not in have]
    print(f"  {len(points)} peak points")
    chs = run_parallel(chains_task, points, "chains (peaks)")
    eps_list = [0.01, 0.0] + ([0.1, 0.3] if fam != "type I" else [])
    tasks = [(c["key"], c["fam"], c["Ki"], c["K"], c["q"], e, c["chains"], a, b, k, mult)
             for c in chs for e in eps_list for a, b, k, mult in classes(len(c["chains"]), c["q"])]
    res = run_parallel(class_task, tasks, "classes (peaks)")
    save("full_chains.json", load("full_chains.json") + chs)
    save("full_classes.json", load("full_classes.json") + res)


if __name__ == "__main__":
    {"run": run, "report": report, "type1": run_type1_curves, "extra": run_extra, "peaks2": run_peaks}[sys.argv[1]]()
