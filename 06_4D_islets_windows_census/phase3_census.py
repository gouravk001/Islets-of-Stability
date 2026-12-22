"""
Corrected Phase 3: synchronized 4D islets of the coupled standard map.

    python phase3_census.py checks     # eps = 0 factorization, convergence in T and N, SALI cross-check
    python phase3_census.py census     # eps = 0.01: all islets -> window, V4(K), peak, 5D volume; fits
    python phase3_census.py coupling   # peak V4 vs eps (0 ... 2.5) for accelerator and type II islets
    python phase3_census.py sali       # SALI+FTLE cross-check of the leak-test survivors
    python phase3_census.py tdep       # peak V4 at T = 1e3, 3e4 and at eps = 0
    python phase3_census.py report

An islet's central 2D orbit x_t gives the synchronized 4D orbit (x_t, x_t). Its 4D islet:
  - window [K_i, K_f]: both monodromy blocks (symmetric = 2D, antisymmetric = 2D with a -> a + 2 eps) elliptic;
  - hypervolume V4(K): q x 4D volume of points near (x_0, x_0) that stay in the boxes around (x_t, x_t) for
    T steps (the paper's leak test, with leaving the islet's neighbourhood as the leak);
  - peak max V4, length dK = K_f - K_i, 5D volume V5 = integral of V4 dK.
Expected: max V4 ~ K^-4, dK ~ K^-1, V5 ~ K^-5.
"""
import os, sys  # noqa: E401  -- repository paths, see project_paths.py at the repository root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from project_paths import R2D, R4D  # noqa: E402,F401
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

from islets4d import (TWO_PI, central_member, orbit_path, orbit_at, window_4d, island_boxes,
                      box_area_2d, escape_volume_4d)
from full4d import chain_points, others_of

OUT = R4D
P1 = os.path.join(R2D, "islets_final.json")
WORKERS = int(os.environ.get("WORKERS", 18))
T_STEPS = 10000
N_MC = 100000
N_ACCEL = 12


def save(name, data):
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, name), "w") as f:
        json.dump(data, f, indent=1)


def load(name):
    with open(os.path.join(OUT, name)) as f:
        return json.load(f)


def run_parallel(fn, tasks, label):
    out = []
    with ProcessPoolExecutor(WORKERS) as ex:
        futs = [ex.submit(fn, t) for t in tasks]
        for i, f in enumerate(as_completed(futs), 1):
            out.append(f.result())
            if i % max(1, len(tasks) // 10) == 0 or i == len(tasks):
                print(f"    [{label}] {i}/{len(tasks)}", flush=True)
    return out


def islets():
    """Families: accelerator modes n = 1..N_ACCEL (constructed analytically), type I and II from Phase 1."""
    out = []
    for n in range(1, N_ACCEL + 1):
        Ki, Kf = 2 * np.pi * n, np.sqrt((2 * np.pi * n) ** 2 + 16)
        K = Ki + 0.25 * (Kf - Ki)
        x = [np.pi - np.arcsin(2 * np.pi * n / K), 0.0]
        out.append(dict(family="accelerator", label=f"n={n}", q=1,
                        member=dict(x=x, K=K, Ki=Ki, Kf=Kf)))
    d = json.load(open(P1))
    for fam, name in (("type II (period 2)", "type II"), ("type I (period 4)", "type I")):
        for r in d:
            if r.get("family") == fam:
                out.append(dict(family=name, label=f"K_i={r['Ki']:.2f}", q=r["q"], member=central_member(r),
                                Ki_islet=r["Ki"]))
    return out


def islet_others(isl, K, c):
    """Orbit points of the islet's other islands at K (all chains alive at K, minus this orbit's point c[0]).
    Used by the nearest-centre rule: where two chains' islands touch, the 2D island found around c[0] is their
    merged component, and its box would otherwise also capture the neighbouring chain's island."""
    if isl["family"] == "accelerator":
        Ki = isl["member"]["Ki"]
    else:
        Ki = isl["Ki_islet"]
    pts = [p for _, p in chain_points(isl["family"], Ki, isl["q"], K)]
    allpts = np.concatenate(pts + [c]) if pts else c
    return others_of(allpts, c[0])


def volume_at(isl, path, K, eps, T=T_STEPS, N=N_MC, seed=0):
    x = orbit_at(path, K, isl["q"])
    if x is None:
        return dict(V=0.0, err=0.0, edge=0.0, ok=False)
    boxes = island_boxes(x, K, isl["q"])
    if boxes is None:
        return dict(V=0.0, err=0.0, edge=0.0, ok=False)
    c, w, _ = boxes
    r = escape_volume_4d(c, w, K, isl["q"], eps, N=N, T=T, seed=seed, others=islet_others(isl, K, c))
    return dict(V=float(r["V"]), err=float(r["err"]), edge=float(r["edge"]), ok=True)


# ---------------------------------------------------------------- checks
def check_task(args):
    kind, i, K, eps, T, N = args
    isl = islets()[i]
    path = orbit_path(isl["member"], isl["q"])
    t0 = time.time()
    if kind == "factor":
        x = orbit_at(path, K, isl["q"])
        c, w, _ = island_boxes(x, K, isl["q"])
        oth = islet_others(isl, K, c)
        a2 = box_area_2d(c, w, K, isl["q"], T=T, n=600, others=oth)
        v = escape_volume_4d(c, w, K, isl["q"], 0.0, N=N, T=T, others=oth)
        return dict(kind=kind, label=isl["family"] + " " + isl["label"], K=K, V4=v["V"], err=v["err"],
                    q_a2=isl["q"] * a2 ** 2, seconds=time.time() - t0)
    v = volume_at(isl, path, K, eps, T=T, N=N)
    return dict(kind=kind, label=isl["family"] + " " + isl["label"], K=K, eps=eps, T=T, N=N, **v,
                seconds=time.time() - t0)


def checks():
    isl = islets()
    pick = {"acc1": 0, "acc4": 3, "II1": N_ACCEL, "I2": [j for j, r in enumerate(isl) if r["family"] == "type I"][1]}
    cen = {(r["family"], r["label"]): r for r in load("census.json")["islets"]}
    Kpk = {}
    for key, i in pick.items():
        m = isl[i]["member"]
        if isl[i]["family"] == "accelerator":
            Kpk[key] = m["Ki"] + 0.25 * (m["Kf"] - m["Ki"])
        else:  # repository version: the census peak at the time of this run (K_peak_v1, see README.md)
            c = cen[(isl[i]["family"], isl[i]["label"])]
            Kpk[key] = c.get("K_peak_v1", c["K_peak"])
    tasks = [("factor", i, Kpk[k], 0.0, T_STEPS, N_MC) for k, i in pick.items()]
    tasks += [("conv", i, Kpk[k], 0.01, T, N) for k, i in pick.items()
              for T, N in ((1000, N_MC), (10000, N_MC), (30000, N_MC), (10000, 4 * N_MC))]
    res = run_parallel(check_task, tasks, "checks")
    save("checks.json", res)
    print("  eps = 0 factorization (4D Monte Carlo vs q x (2D grid area)^2):")
    for r in [r for r in res if r["kind"] == "factor"]:
        print(f"    {r['label']:22s} K={r['K']:.4f}: V4 = {r['V4']:.4e} +- {r['err']:.1e}   q a^2 = {r['q_a2']:.4e}"
              f"   ratio {r['V4'] / r['q_a2']:.4f}")
    print("  convergence at eps = 0.01 (T steps, N points):")
    for lab in sorted({r["label"] for r in res if r["kind"] == "conv"}):
        rr = sorted([r for r in res if r["kind"] == "conv" and r["label"] == lab], key=lambda r: (r["T"], r["N"]))
        print(f"    {lab:22s} " + "  ".join(f"T={r['T']},N={r['N']}: {r['V']:.4e}±{r['err']:.0e} (edge {r['edge']:.3f})"
                                           for r in rr))


# ---------------------------------------------------------------- census
def window_task(i):
    isl = islets()[i]
    path = orbit_path(isl["member"], isl["q"])
    w = window_4d(path, isl["q"], 0.01)
    w2 = window_4d(path, isl["q"], 0.0)
    return dict(i=i, w=w, w0=w2)


def vol_task(args):
    i, K, eps = args
    isl = islets()[i]
    path = orbit_path(isl["member"], isl["q"])
    return dict(i=i, K=K, eps=eps, **volume_at(isl, path, K, eps))


def census(n_samples=25, eps=0.01, only_new=False):
    """V4(K) census; with only_new, islets already in census.json are kept and only new ones measured."""
    isl = islets()
    old = {}
    if only_new and os.path.exists(os.path.join(OUT, "census.json")):
        old = {(r["family"], r["label"]): r for r in load("census.json")["islets"]}
    todo = [i for i, s in enumerate(isl) if (s["family"], s["label"]) not in old]
    print(f"  {len(todo)} islets to measure")
    wins = {r["i"]: r for r in run_parallel(window_task, todo, "windows")}
    tasks = []
    for i in todo:
        w = wins[i]["w"]
        if w is None:
            continue
        for K in np.linspace(w["Ki"], w["Kf"], n_samples + 2)[1:-1]:
            tasks.append((i, float(K), eps))
    tasks.sort(key=lambda t: -isl[t[0]]["q"])
    res = run_parallel(vol_task, tasks, "V4(K)")
    # refine around each maximum
    tasks = []
    for i in todo:
        rr = [r for r in res if r["i"] == i]
        if not rr:
            continue
        k = max(rr, key=lambda r: r["V"])["K"]
        w = wins[i]["w"]
        h = (w["Kf"] - w["Ki"]) / (n_samples + 1)
        tasks += [(i, float(K), eps) for K in np.linspace(k - h, k + h, 7)[1:-1]
                  if w["Ki"] < K < w["Kf"] and abs(K - k) > 1e-12]      # k itself is already sampled
    res += run_parallel(vol_task, tasks, "refine")
    out = []
    for i, s in enumerate(isl):
        if i not in wins:
            out.append(old[(s["family"], s["label"])])
            continue
        w = wins[i]["w"]
        rr = sorted([r for r in res if r["i"] == i], key=lambda r: r["K"])
        if w is None or not rr:
            out.append(dict(family=s["family"], label=s["label"], q=s["q"], window=None))
            continue
        Ks = np.array([w["Ki"]] + [r["K"] for r in rr] + [w["Kf"]])
        Vs = np.array([0.0] + [r["V"] for r in rr] + [0.0])
        out.append(dict(family=s["family"], label=s["label"], q=s["q"], window=w, window_eps0=wins[i]["w0"],
                        Ki=w["Ki"], dK=w["Kf"] - w["Ki"], maxV=float(Vs.max()), V5=float(np.trapezoid(Vs, Ks)),
                        K_peak=float(Ks[Vs.argmax()]), max_edge=float(max(r["edge"] for r in rr)),
                        curve=[[float(k), float(v)] for k, v in zip(Ks, Vs)]))
    save("census.json", dict(eps=eps, T=T_STEPS, N=N_MC, islets=out))


# ---------------------------------------------------------------- coupling
EPS_LIST = (0.0, 0.01, 0.1, 0.3, 1.0, 1.5, 1.9, 2.5)


def coupling():
    isl = islets()
    cen = {(r["family"], r["label"]): r for r in load("census.json")["islets"]}
    tasks = []
    for i, s in enumerate(isl):
        if s["family"] == "type I" or (s["family"] == "accelerator" and int(s["label"][2:]) > 8):
            continue
        c = cen[(s["family"], s["label"])]
        if c.get("window") is None:
            continue
        # repository version: the coupling scan was measured at the census peak before the re-measurement of 28 Nov
        # (K_peak_v1; differs from K_peak for type II K_i = 24.81 and 31.16, see README.md)
        tasks += [(i, c.get("K_peak_v1", c["K_peak"]), e) for e in EPS_LIST]
    res = run_parallel(vol_task, tasks, "coupling")
    wins = run_parallel(coupling_window_task, [(i, e) for i in sorted({t[0] for t in tasks}) for e in EPS_LIST],
                        "windows(eps)")
    save("coupling.json", dict(volumes=res, windows=wins, labels={i: isl[i]["family"] + " " + isl[i]["label"]
                                                                  for i in range(len(isl))}))


def coupling_window_task(args):
    i, eps = args
    isl = islets()[i]
    path = orbit_path(isl["member"], isl["q"])
    return dict(i=i, eps=eps, w=window_4d(path, isl["q"], eps))




# ---------------------------------------------------------------- SALI cross-check
def sali_ftle(t1, p1, t2, p2, K, eps, n):
    """FTLE and minimum SALI (two tangent vectors) over n steps; regular: FTLE < 0.05 and SALI > 1e-8."""
    from coupled_map_4d import coupled_step_4d, _tangent_step
    v = [np.full_like(t1, 0.5) for _ in range(4)]
    u = [np.full_like(t1, s * 0.5) for s in (1, -1, -1, 1)]
    ls = np.zeros_like(t1)
    smin = np.full_like(t1, np.sqrt(2.0))
    for _ in range(n):
        v = list(_tangent_step(t1, t2, *v, K, eps))
        u = list(_tangent_step(t1, t2, *u, K, eps))
        p1, t1, p2, t2 = coupled_step_4d(p1, t1, p2, t2, K, eps)
        nv = np.sqrt(sum(c * c for c in v))
        nu = np.sqrt(sum(c * c for c in u))
        ls += np.log(nv)
        v = [c / nv for c in v]
        u = [c / nu for c in u]
        smin = np.minimum(smin, np.minimum(np.sqrt(sum((a + b) ** 2 for a, b in zip(v, u))),
                                           np.sqrt(sum((a - b) ** 2 for a, b in zip(v, u)))))
    return ls / n, smin


def sali_task(i):
    isl = islets()[i]
    path = orbit_path(isl["member"], isl["q"])
    c = {(r["family"], r["label"]): r for r in load("census.json")["islets"]}[(isl["family"], isl["label"])]
    K = c["K_peak"]
    x = orbit_at(path, K, isl["q"])
    cen, w, _ = island_boxes(x, K, isl["q"])
    r = escape_volume_4d(cen, w, K, isl["q"], 0.01, N=20000, T=T_STEPS, return_survivors=True,
                         others=islet_others(isl, K, cen))
    u = r["initial"][r["survivors"][:2000]]
    t1 = (cen[0, 0] + u[:, 0] * w[0, 0]) % TWO_PI
    p1 = (cen[0, 1] + u[:, 1] * w[0, 1]) % TWO_PI
    t2 = (cen[0, 0] + u[:, 2] * w[0, 0]) % TWO_PI
    p2 = (cen[0, 1] + u[:, 3] * w[0, 1]) % TWO_PI
    f, s = sali_ftle(t1, p1, t2, p2, K, 0.01, T_STEPS)
    regular = (f < 0.05) & (s > 1e-8)
    return dict(label=isl["family"] + " " + isl["label"], K=K, n_survivors=int(len(u)),
                frac_regular=float(regular.mean()), ftle_median=float(np.median(f)),
                sali_median=float(np.median(s)))


def sali_check():
    isl = islets()
    t1 = [j for j, r in enumerate(isl) if r["family"] == "type I"]
    idx = [0, 3, 7, N_ACCEL, N_ACCEL + 3, t1[2], t1[6], t1[10], t1[14]]
    res = run_parallel(sali_task, idx, "sali")
    save("sali_check.json", res)
    for r in res:
        print(f"  {r['label']:22s} K={r['K']:.4f}: {r['n_survivors']} leak-test survivors, "
              f"{100 * r['frac_regular']:.1f}% regular by SALI+FTLE (median FTLE {r['ftle_median']:.4f}, "
              f"median SALI {r['sali_median']:.2e})")


# ---------------------------------------------------------------- report
def fit(x, y):
    x, y = np.log10(x), np.log10(y)
    (s, c), cov = np.polyfit(x, y, 1, cov=True)
    return float(s), float(np.sqrt(cov[0, 0])), float(c), float(np.corrcoef(x, y)[0, 1])


def report():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cen = load("census.json")
    rs = [r for r in cen["islets"] if r.get("window")]
    fams = ("accelerator", "type II", "type I")
    fits = {}
    print(f"eps = {cen['eps']}, leak test T = {cen['T']}, N = {cen['N']} Monte Carlo points")
    print(f"{'islet':24s} {'K_i':>8} {'dK':>8} {'max V4':>10} {'V5':>10}  K_i*dK  K_i^4*maxV  K_i^5*V5  edge")
    for r in rs:
        print(f"{r['family'] + ' ' + r['label']:24s} {r['Ki']:8.4f} {r['dK']:8.4f} {r['maxV']:10.3e} {r['V5']:10.3e}"
              f"  {r['Ki'] * r['dK']:6.3f}  {r['Ki'] ** 4 * r['maxV']:9.3f}  {r['Ki'] ** 5 * r['V5']:8.3f}"
              f"  {r['max_edge']:.3f}")
    print()
    for fam in fams:
        ff = [r for r in rs if r["family"] == fam and r["maxV"] > 0]
        Ki = [r["Ki"] for r in ff]
        fits[fam] = {}
        for key, th in (("dK", -1), ("maxV", -4), ("V5", -5)):
            s, se, c, rr = fit(Ki, [r[key] for r in ff])
            fits[fam][key] = dict(slope=s, se=se, intercept=c, r=rr, theory=th, n=len(ff))
            print(f"  {fam:12s} {key:5s}: slope {s:7.3f} +- {se:.3f}  (theory {th})  r = {rr:.6f}  n = {len(ff)}")
        big = [r for r in ff if r["Ki"] > 12]
        if len(big) >= 3:
            fits[fam]["asymptotic"] = {key: fit([r["Ki"] for r in big], [r[key] for r in big])[0]
                                       for key in ("dK", "maxV", "V5")}
            print(f"  {fam:12s} K_i > 12: " + "  ".join(f"{k} {v:.3f}" for k, v in fits[fam]["asymptotic"].items()))
    if os.path.exists(os.path.join(OUT, "tdep.json")):
        td = load("tdep.json")
        isl = islets()
        lab = {i: (s["family"], s["label"]) for i, s in enumerate(isl)}
        byk = {(r["family"], r["label"]): r for r in rs}
        print("\npeak hypervolume vs observation time T (eps = 0.01) and at eps = 0:")
        fits["T_dependence"] = {}
        for fam in fams:
            rows = {}
            for t in td:
                if lab[t["i"]][0] == fam:
                    rows.setdefault(lab[t["i"]], {})[(t["eps"], t["T"])] = t["V"]
            keys = sorted(rows, key=lambda k: byk[k]["Ki"])
            Ki = [byk[k]["Ki"] for k in keys]
            series = {"T=1e3": [rows[k][(0.01, 1000)] for k in keys],
                      "T=1e4": [byk[k]["maxV"] for k in keys],
                      "T=3e4": [rows[k][(0.01, 30000)] for k in keys],
                      "eps=0": [rows[k][(0.0, 10000)] for k in keys]}
            fits["T_dependence"][fam] = {}
            for name, ys in series.items():
                ok = [(k, y) for k, y in zip(Ki, ys) if y > 0]
                sl = fit([a for a, _ in ok], [b for _, b in ok])
                fits["T_dependence"][fam][name] = dict(slope=sl[0], se=sl[1], n=len(ok))
            loss = [series["T=3e4"][j] / series["eps=0"][j] for j in range(len(keys)) if series["eps=0"][j] > 0]
            fits["T_dependence"][fam]["retained_T3e4_vs_eps0"] = [float(x) for x in loss]
            print(f"  {fam:12s} slope of max V4: " + "  ".join(f"{k} {v['slope']:.3f}±{v['se']:.3f}"
                  for k, v in fits["T_dependence"][fam].items() if isinstance(v, dict))
                  + "   V(eps=0.01,T=3e4)/V(eps=0): " + " ".join(f"{x:.2f}" for x in loss))
    save("fits.json", fits)

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))
    for fam, col in zip(fams, ("tab:red", "tab:green", "tab:purple")):
        ff = [r for r in rs if r["family"] == fam and r["maxV"] > 0]
        Ki = np.array([r["Ki"] for r in ff])
        for ax, key in zip(axes, ("dK", "maxV", "V5")):
            f = fits[fam][key]
            ax.loglog(Ki, [r[key] for r in ff], "o", color=col, label=f"{fam}: {f['slope']:.3f}")
            xs = np.linspace(Ki.min(), Ki.max(), 50)
            ax.loglog(xs, 10 ** f["intercept"] * xs ** f["slope"], "-", lw=1, color=col)
    for ax, t, th in zip(axes, (r"4D length $\Delta K$", r"peak hypervolume max $V_4$", r"5D volume $\int V_4\,dK$"),
                         (-1, -4, -5)):
        ax.set_title(f"{t}  —  expected slope {th}")
        ax.set_xlabel(r"$K_i$")
        ax.grid(alpha=0.3, which="both")
        ax.legend(fontsize=8, title="fitted slope", title_fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "power_laws_4d.png"), dpi=140)

    fig, axes = plt.subplots(1, 3, figsize=(14, 3.9))
    for ax, fam in zip(axes, fams):
        for r in [r for r in rs if r["family"] == fam and r["maxV"] > 0]:
            c = np.array(r["curve"])
            ax.plot((c[:, 0] - r["Ki"]) * r["Ki"], c[:, 1] * r["Ki"] ** 4, lw=1, label=r["label"])
        ax.set_title(f"{fam}: rescaled $V_4(K)$", fontsize=10)
        ax.set_xlabel(r"$(K-K_i)\,K_i$")
        ax.set_ylabel(r"$K_i^4\,V_4$")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=5, ncol=2)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "v4_curves_rescaled.png"), dpi=140)

    if os.path.exists(os.path.join(OUT, "coupling.json")):
        cp = load("coupling.json")
        labels = {int(k): v for k, v in cp["labels"].items()}
        fig, ax = plt.subplots(figsize=(8.5, 4.8))
        print("\ncoupling: V4(eps)/V4(0) at the eps = 0.01 peak; 4D window at each eps")
        for i in sorted({v["i"] for v in cp["volumes"]}):
            vv = sorted([v for v in cp["volumes"] if v["i"] == i], key=lambda v: v["eps"])
            v0 = vv[0]["V"]
            eps = [v["eps"] for v in vv]
            ratio = [v["V"] / v0 if v0 else 0 for v in vv]
            col = "tab:red" if labels[i].startswith("accel") else "tab:green"
            ax.plot(eps, ratio, "o-", ms=3, lw=1, color=col, alpha=0.8)
            ws = {w["eps"]: w["w"] for w in cp["windows"] if w["i"] == i}
            print(f"  {labels[i]:22s} " + "  ".join(f"{e}:{r:.3f}" for e, r in zip(eps, ratio))
                  + "   windows dK: " + " ".join(f"{e}:{(ws[e]['Kf'] - ws[e]['Ki']) if ws[e] else 0:.4f}" for e in eps))
        ax.plot([], [], "o-", color="tab:red", label="accelerator modes n = 1–8")
        ax.plot([], [], "o-", color="tab:green", label="type II islets")
        ax.axvline(2.0, color="k", ls=":", lw=1)
        ax.text(2.03, 0.9, "accelerator 4D islet\ndestroyed for ε ≥ 2 (exact)", fontsize=8)
        ax.set_xlabel(r"coupling $\epsilon$")
        ax.set_ylabel(r"$V_4(\epsilon)\,/\,V_4(0)$ at fixed K")
        ax.set_title("Strong coupling: every copy loses the same fraction")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=9)
        plt.tight_layout()
        plt.savefig(os.path.join(OUT, "coupling.png"), dpi=140)


# ---------------------------------------------------------------- dependence on observation time T
def tdep_task(args):
    i, K, eps, T = args
    isl = islets()[i]
    path = orbit_path(isl["member"], isl["q"])
    return dict(i=i, K=K, eps=eps, T=T, **volume_at(isl, path, K, eps, T=T))


def tdep():
    """Peak hypervolume of every islet at T = 1e3 and 3e4 (eps = 0.01) and at eps = 0 (T = 1e4), at the
    eps = 0.01, T = 1e4 peak. Tests whether the slow (Arnold-diffusion) leakage is the same for every copy."""
    isl = islets()
    cen = {(r["family"], r["label"]): r for r in load("census.json")["islets"]}
    tasks = []
    for i, s in enumerate(isl):
        c = cen[(s["family"], s["label"])]
        if c.get("window"):
            tasks += [(i, c["K_peak"], 0.01, 1000), (i, c["K_peak"], 0.01, 30000), (i, c["K_peak"], 0.0, 10000)]
    tasks.sort(key=lambda t: -t[3])
    save("tdep.json", run_parallel(tdep_task, tasks, "tdep"))




def refine_type1(n_extra=21, n_base=25):
    """Type I peaks are narrow: add n_extra values of K over the peak region of every type I islet that has not
    been refined yet (curve with only the n_base + 5 census samples), and redo its observation-time points."""
    isl = islets()
    cen = load("census.json")
    idx = {(s["family"], s["label"]): i for i, s in enumerate(isl)}
    todo = {r["label"] for r in cen["islets"] if r["family"] == "type I" and r.get("window")
            and len(r["curve"]) <= n_base + 5 + 2}
    print(f"  type I islets to refine: {sorted(todo)}")
    tasks = []
    for r in cen["islets"]:
        if r["family"] != "type I" or not r.get("window") or r["label"] not in todo:
            continue
        c = np.array(r["curve"])
        k0 = c[c[:, 1].argmax(), 0]
        span = 0.25 * r["dK"]
        tasks += [(idx[(r["family"], r["label"])], float(K), cen["eps"])
                  for K in np.linspace(max(r["Ki"], k0 - span), min(r["Ki"] + r["dK"], k0 + span), n_extra + 2)[1:-1]]
    res = run_parallel(vol_task, tasks, "type I peaks")
    for r in cen["islets"]:
        if r["family"] != "type I" or not r.get("window") or r["label"] not in todo:
            continue
        i = idx[(r["family"], r["label"])]
        pts = {round(k, 9): v for k, v in r["curve"]}
        for x in res:
            if x["i"] == i:
                pts[round(x["K"], 9)] = x["V"]
        ks = np.array(sorted(pts))
        vs = np.array([pts[k] for k in ks])
        r["curve"] = [[float(k), float(v)] for k, v in zip(ks, vs)]
        r["maxV"], r["K_peak"], r["V5"] = float(vs.max()), float(ks[vs.argmax()]), float(np.trapezoid(vs, ks))
    save("census.json", cen)
    # redo the observation-time points of type I at the new peaks
    redo = {idx[("type I", lab)] for lab in todo}
    td = [t for t in load("tdep.json") if t["i"] not in redo]
    have = {t["i"] for t in td}
    new = []
    for r in cen["islets"]:
        if r["family"] == "type I" and r.get("window") and idx[(r["family"], r["label"])] not in have:
            i = idx[(r["family"], r["label"])]
            new += [(i, r["K_peak"], 0.01, 1000), (i, r["K_peak"], 0.01, 30000), (i, r["K_peak"], 0.0, 10000)]
    save("tdep.json", td + run_parallel(tdep_task, sorted(new, key=lambda t: -t[3]), "tdep type I"))


def fill_missing():
    """Coupling scan and observation-time points for islets that were added to the census after those runs
    (the extended type II copies), so that both cover every copy of the accelerator (n <= 8) and type II families."""
    isl = islets()
    cen = {(r["family"], r["label"]): r for r in load("census.json")["islets"]}
    cp = load("coupling.json")
    have_c = {r["i"] for r in cp["volumes"]}
    td = load("tdep.json")
    have_t = {r["i"] for r in td}
    for i in have_c | have_t:   # stored indices must still refer to the same islets
        assert cp["labels"].get(str(i), isl[i]["family"] + " " + isl[i]["label"]) == isl[i]["family"] + " " + isl[i]["label"]
    ctasks, ttasks = [], []
    for i, s in enumerate(isl):
        c = cen.get((s["family"], s["label"]))
        if not c or not c.get("window"):
            continue
        if s["family"] == "type II" and i not in have_c:
            ctasks += [(i, c.get("K_peak_v1", c["K_peak"]), e) for e in EPS_LIST]   # repository version: as in coupling()
        if i not in have_t:
            ttasks += [(i, c["K_peak"], 0.01, 1000), (i, c["K_peak"], 0.01, 30000), (i, c["K_peak"], 0.0, 10000)]
    print(f"  {len(ctasks)} coupling volumes, {len(ttasks)} observation-time points to add")
    if ctasks:
        cp["volumes"] += run_parallel(vol_task, ctasks, "coupling (added copies)")
    # windows at every eps for every islet of the coupling scan (recomputed with the corrected edge refinement)
    ids = sorted({r["i"] for r in cp["volumes"]})
    cp["windows"] = run_parallel(coupling_window_task, [(i, e) for i in ids for e in EPS_LIST], "windows(eps)")
    cp["labels"] = {str(i): isl[i]["family"] + " " + isl[i]["label"] for i in range(len(isl))}
    save("coupling.json", cp)
    if ttasks:
        save("tdep.json", td + run_parallel(tdep_task, sorted(ttasks, key=lambda t: -t[3]), "tdep (added)"))


def rewindow():
    """Recompute the exact 4D windows of every islet in census.json (edges refined by bisection also beyond the
    end of the continued path) and update the window, its length, the curve end points and V5. The sampled V4
    values are unchanged (all samples lie inside the corrected window)."""
    isl = islets()
    cen = load("census.json")
    idx = {(s["family"], s["label"]): i for i, s in enumerate(isl)}
    todo = [idx[(r["family"], r["label"])] for r in cen["islets"] if r.get("window")]
    wins = {r["i"]: r for r in run_parallel(window_task, todo, "windows")}
    for r in cen["islets"]:
        if not r.get("window"):
            continue
        w = wins[idx[(r["family"], r["label"])]]
        new, new0 = w["w"], w["w0"]
        inner = [p for p in r["curve"][1:-1]]
        assert all(new["Ki"] < k < new["Kf"] for k, _ in inner), (r["label"], new, inner[0], inner[-1])
        dk_old = r["dK"]
        ks = np.array([new["Ki"]] + [k for k, _ in inner] + [new["Kf"]])
        vs = np.array([0.0] + [v for _, v in inner] + [0.0])
        r.update(window=new, window_eps0=new0, Ki=new["Ki"], dK=new["Kf"] - new["Ki"], V5=float(np.trapezoid(vs, ks)),
                 curve=[[float(a), float(b)] for a, b in zip(ks, vs)])
        print(f"  {r['family'] + ' ' + r['label']:22s} dK {dk_old:.6f} -> {r['dK']:.6f} ({(r['dK'] / dk_old - 1) * 100:+.2f}%)")
    save("census.json", cen)


def refine_type2(n_extra=21, x_lo=1.4, x_hi=2.2):
    """Type II peaks are narrow and sit at the same rescaled position x = (K - K_i) K_i ~ 1.8 in every copy (just
    before the trace of the central orbit reaches -2); the 25 + 5 census samples can miss them. Add n_extra values
    of K with x in [x_lo, x_hi] for every type II islet; redo the coupling scan and the observation-time points of
    every islet whose peak moved. Writes the labels of the islets whose peak moved to type2_moved.json."""
    isl = islets()
    cen = load("census.json")
    idx = {(s["family"], s["label"]): i for i, s in enumerate(isl)}
    rows = [r for r in cen["islets"] if r["family"] == "type II" and r.get("window")]
    tasks = []
    for r in rows:
        tasks += [(idx[("type II", r["label"])], float(r["Ki"] + x / r["Ki"]), cen["eps"])
                  for x in np.linspace(x_lo, x_hi, n_extra)]
    res = run_parallel(vol_task, tasks, "type II peaks")
    moved = []
    for r in rows:
        i = idx[("type II", r["label"])]
        pts = {round(k, 9): v for k, v in r["curve"]}
        for x in res:
            if x["i"] == i:
                pts[round(x["K"], 9)] = x["V"]
        ks = np.array(sorted(pts))
        vs = np.array([pts[k] for k in ks])
        old = (r["K_peak"], r["maxV"])
        r["curve"] = [[float(k), float(v)] for k, v in zip(ks, vs)]
        r["maxV"], r["K_peak"], r["V5"] = float(vs.max()), float(ks[vs.argmax()]), float(np.trapezoid(vs, ks))
        print(f"  {r['label']:10s} x_peak {(old[0] - r['Ki']) * r['Ki']:.2f} -> {(r['K_peak'] - r['Ki']) * r['Ki']:.2f}"
              f"   K_i^4 maxV {r['Ki'] ** 4 * old[1]:.2f} -> {r['Ki'] ** 4 * r['maxV']:.2f}")
        if abs(r["K_peak"] - old[0]) > 1e-12:
            moved.append(r["label"])
    save("census.json", cen)
    save("type2_moved.json", moved)
    ids = {idx[("type II", lab)] for lab in moved}
    kp = {idx[("type II", r["label"])]: r["K_peak"] for r in rows}
    # observation-time points at the new peaks
    td = [t for t in load("tdep.json") if t["i"] not in ids]
    new = [(i, kp[i], 0.01, 1000) for i in ids] + [(i, kp[i], 0.01, 30000) for i in ids] + [(i, kp[i], 0.0, 10000) for i in ids]
    if new:
        save("tdep.json", td + run_parallel(tdep_task, sorted(new, key=lambda t: -t[3]), "tdep (moved type II)"))
    # coupling scan at the new peaks (windows do not depend on the peak)
    cp = load("coupling.json")
    redo = [i for i in ids if any(v["i"] == i for v in cp["volumes"])]
    if redo:
        cp["volumes"] = [v for v in cp["volumes"] if v["i"] not in redo] + run_parallel(
            vol_task, [(i, kp[i], e) for i in redo for e in EPS_LIST], "coupling (moved type II)")
        save("coupling.json", cp)
    print("  peaks moved:", moved)


if __name__ == "__main__":
    {"checks": checks, "census": census, "census_new": lambda: census(only_new=True), "coupling": coupling, "sali": sali_check, "report": report, "tdep": tdep, "refine1": refine_type1, "fill": fill_missing, "rewindow": rewindow, "refine2": refine_type2}[sys.argv[1]]()
