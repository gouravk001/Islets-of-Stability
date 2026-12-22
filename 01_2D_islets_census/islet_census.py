"""
Phase 1: symmetry-free census of islets in the standard map and test of the paper's power laws.

    python islet_census.py detect    # full-torus adaptive scan for every K in [7, 50] (step 0.01)
    python islet_census.py group     # follow each detected periodic orbit -> islets with [K_i, K_f]
    python islet_census.py measure   # A(K) across each islet -> max(A), V; fits and figures

Nothing here uses the symmetry lines. Detection classifies the whole torus with the paper's leak rule,
islands are grouped into chains, and Newton's method on M^q(x) = x gives each chain's period and
central orbit. An islet is the set of stable chains of one period born at the same K_i.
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
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from fast_quadtree import (TWO_PI, stable_area, island_chains, stability_window, continue_orbit,
                           find_periodic_orbit, island_area_at, step, wrap)

OUT = R2D
K_MIN, K_MAX, K_STEP = 7.0, 50.0, 0.01
MAX_ITER = 1000
WORKERS = int(os.environ.get("WORKERS", 18))
Q_MAX = 12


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
            if i % max(1, len(tasks) // 20) == 0 or i == len(tasks):
                print(f"    [{label}] {i}/{len(tasks)}", flush=True)
    return out


# ---------------------------------------------------------------- detect
def detect_task(K):
    md = 9 if K < 25 else 10
    area, pts, _ = stable_area(K, min_depth=md, max_depth=md + 1, max_iter=MAX_ITER, return_points=True)
    chains = [c for c in island_chains(K, pts, n=2 ** md, max_iter=MAX_ITER, q_max=Q_MAX) if c["period"]]
    return dict(K=float(K), area=float(area), chains=chains)


def detect():
    Ks = np.round(np.arange(K_MIN, K_MAX + 1e-9, K_STEP), 6)
    t0 = time.time()
    res = run_parallel(detect_task, list(Ks), "detect")
    res.sort(key=lambda r: r["K"])
    save("detect.json", res)
    n = sum(len(r["chains"]) for r in res)
    print(f"detected {n} stable chains over {len(Ks)} K values in {time.time() - t0:.0f}s")


# ---------------------------------------------------------------- group
def window_task(args):
    K, q, x = args
    try:
        Ki, Kf, xi, xf = stability_window(x, K, q, dK0=min(1e-3, 0.02 / K))
    except IndexError:
        return None
    return dict(q=q, Ki=Ki, Kf=Kf, xi=xi.tolist(), xf=xf.tolist(), K=K, x=x)


def on_symmetry_line(x, K, q, tol=1e-6):
    """Does the orbit through x have a point on theta = 0, pi or p = 2 theta (mod 2pi)?
    (fixed sets of the standard map's two reversing involutions)"""
    th, p = x
    for _ in range(q):
        if min(abs(wrap(th)), abs(wrap(th - np.pi))) < tol or abs(wrap(p - 2 * th)) < tol:
            return True
        th, p = step(th, p, K)
    return False


def on_paper_lines(x, K, q, tol=1e-6):
    """Does the orbit have a point on the lines the paper scanned, p = 2 theta or p = 2 theta - 2 pi
    (with theta in [0, 2 pi) and p in [0, 2 pi))?"""
    th, p = np.array(x) % TWO_PI
    for _ in range(q):
        if abs(p - 2 * th) < tol or abs(p - (2 * th - TWO_PI)) < tol:
            return True
        th, p = step(th, p, K)
        th, p = th % TWO_PI, p % TWO_PI
    return False


def group():
    det = load("detect.json")
    tasks = [(r["K"], c["period"], c["orbit"]) for r in det for c in r["chains"]]
    print(f"  continuing {len(tasks)} detections")
    wins = [w for w in run_parallel(window_task, tasks, "windows") if w]

    # chains: same period, same [K_i, K_f] and the same orbit. Mirror-image orbits (e.g. the n = +1 and
    # n = -1 accelerator modes) share their window but are distinct chains with their own islands, so
    # detections within a window group are split by the distance between their orbits at K_f.
    # Islets: chains of one period born at the same K_i.
    def orbit_pts(w):
        th, p = w["xf"]
        pts = []
        for _ in range(w["q"]):
            pts.append(np.array([th, p]) % TWO_PI)
            th, p = step(th, p, w["Kf"])
        return np.array(pts)

    by_window = {}
    for w in wins:
        by_window.setdefault((w["q"], round(w["Ki"], 5), round(w["Kf"], 5)), []).append(w)
    islets = {}
    for (q, ki, kf), ws in sorted(by_window.items()):
        reps = []
        for w in ws:
            pts = orbit_pts(w)
            if not any(np.hypot(*wrap(rp - pts[0]).T).min() < 1e-2 for rp, _ in reps):
                reps.append((pts, w))
        for _, w in reps:
            islets.setdefault((q, ki), []).append(w)
    out = []
    for (q, ki), members in sorted(islets.items(), key=lambda kv: kv[0][1]):
        Kf = max(m["Kf"] for m in members)
        mid = members[0]
        sym = any(on_symmetry_line(m["x"], m["K"], q) for m in members)
        paper = any(on_paper_lines(m["x"], m["K"], q) for m in members)
        out.append(dict(q=q, Ki=min(m["Ki"] for m in members), Kf=Kf, dK=Kf - min(m["Ki"] for m in members),
                        n_chains=len(members), symmetric=sym, on_paper_lines=paper,
                        members=[dict(K=m["K"], x=m["x"], Ki=m["Ki"], Kf=m["Kf"]) for m in members]))
    save("islets.json", out)
    print(f"  {len(out)} islets")
    for r in out:
        print(f"    q={r['q']:2d}  K_i={r['Ki']:.5f}  K_f={r['Kf']:.5f}  dK={r['dK']:.5f}  chains={r['n_chains']}"
              f"  symmetric={r['symmetric']}  on paper's lines={r['on_paper_lines']}")


# ---------------------------------------------------------------- measure
def area_task(args):
    """
    Total islet area at K, counting every island once.

    All member chains alive at K are collected first (identical orbits merged). Chains are then
    measured one at a time: the connected island around one orbit point is found, and every orbit
    point of every live chain is tested against it. Other chains whose points fall inside are
    marked as counted (their island is part of this connected region), and if the region contains
    m of the chain's own orbit points it is shared between them. Because the map carries islands
    onto islands, the total for the chain is q * area / m.
    """
    islet_id, K, q, members, n = args
    h = min(1e-3, 0.02 / K)
    chains = []
    for m in members:
        path = continue_orbit(m["x"], m["K"], q, (np.sign(K - m["K"]) or 1.0) * h, K)
        # the member's own orbit must still exist at K (its window may end before K)
        if not path or abs(path[-1][0] - K) > 1.5 * h:
            continue
        res = find_periodic_orbit(*path[-1][1], K, q)
        if res is None or np.trace(res[1]) >= 2:
            continue
        th, p = res[0]
        pts = []
        for _ in range(q):
            pts.append(np.array([th, p]) % TWO_PI)
            th, p = step(th, p, K)
        pts = np.array(pts)
        if any(np.hypot(*wrap(c - pts[0]).T).min() < 1e-6 for c in chains):
            continue
        chains.append(pts)

    # measure every live chain, then join chains whose island regions contain each other's points
    meas = []
    for pts in chains:
        a, w, mask = island_area_at(pts[0], K, 4.0 / K, n=n, max_iter=MAX_ITER, return_mask=True)
        meas.append((pts[0], a, w, mask))

    def inside(k, pt):
        c, a, w, mask = meas[k]
        if mask is None:
            return False
        d = wrap(pt - c)
        if abs(d[0]) >= w or abs(d[1]) >= w:
            return False
        return bool(mask[min(int((d[0] + w) / (2 * w) * n), n - 1), min(int((d[1] + w) / (2 * w) * n), n - 1)])

    parent = list(range(len(chains)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    per_chain = []
    for k, pts in enumerate(chains):
        own = max(sum(inside(k, pt) for pt in pts), 1)
        per_chain.append(q * meas[k][1] / own)
        for j, other in enumerate(chains):
            if j != k and any(inside(k, pt) for pt in other):
                parent[find(j)] = find(k)
    groups = {}
    for k in range(len(chains)):
        groups.setdefault(find(k), []).append(per_chain[k])
    # a merged group is one connected region per orbit point: every member measures the same union
    total = sum(max(v) for v in groups.values())
    return dict(id=islet_id, K=K, A=total)


def measure(n_samples=121, n_grid=400, max_iter=10000):
    """
    A(K) for the islets of the four fitted families (type I, type II, accelerator modes and their
    period doublings), with a strict leak test (max_iter iterations; type I areas only converge
    above ~10^4). Other islets keep their orbit window [K_i, K_f] and are not measured.
    """
    global MAX_ITER
    MAX_ITER = max_iter
    islets = load("islets.json")
    accel_ends = [r["Kf"] for r in islets if r["q"] == 1]
    todo = [i for i, r in enumerate(islets) if family_of(r, accel_ends)]
    # MEASURE_EXTENDED_ONLY=1: measure only the extended copies, reuse stored curves for the others
    reuse = {}
    if os.environ.get("MEASURE_EXTENDED_ONLY"):
        prev = load("islets_measured.json")
        reuse = {(r["q"], round(r["Ki"], 5)): r for r in prev["islets"] if r.get("A_curve") and not r.get("extended")}
        todo = [i for i in todo if islets[i].get("extended") or (islets[i]["q"], round(islets[i]["Ki"], 5)) not in reuse]
    tasks = []
    for i in todo:
        r = islets[i]
        for K in np.linspace(r["Ki"], r["Kf"], n_samples)[1:-1]:
            tasks.append((i, float(K), r["q"], r["members"], n_grid))
    tasks.sort(key=lambda t: -t[2])          # long (period-4) tasks first
    print(f"  measuring A(K) for {len(todo)} islets: {len(tasks)} evaluations (max_iter = {max_iter})")
    res = run_parallel(area_task_iter, [(t, max_iter) for t in tasks], "area")
    tasks = []
    for i in todo:
        r = islets[i]
        rr = sorted([x for x in res if x["id"] == i], key=lambda x: x["K"])
        kmax = max(rr, key=lambda x: x["A"])["K"]
        h = (r["Kf"] - r["Ki"]) / (n_samples - 1)
        for K in np.linspace(kmax - h, kmax + h, 17):
            if r["Ki"] < K < r["Kf"] and min(abs(K - x["K"]) for x in rr) > 1e-9:     # skip K already sampled
                tasks.append((i, float(K), r["q"], r["members"], n_grid))
    res += run_parallel(area_task_iter, [(t, max_iter) for t in tasks], "refine")
    for i, r in enumerate(islets):
        old = reuse.get((r["q"], round(r["Ki"], 5)))
        if i not in todo and old is not None:
            for k in ("A_curve", "maxA", "V", "dK_area"):
                r[k] = old[k]
            r["measured"] = True
            continue
        r["measured"] = i in todo
        if i not in todo:
            r["A_curve"], r["maxA"], r["V"], r["dK_area"] = None, 0.0, 0.0, 0.0
            continue
        rr = sorted([x for x in res if x["id"] == i], key=lambda x: x["K"])
        Ks = np.array([r["Ki"]] + [x["K"] for x in rr] + [r["Kf"]])
        As = np.array([0.0] + [x["A"] for x in rr] + [0.0])
        r["A_curve"] = [[float(k), float(a)] for k, a in zip(Ks, As)]
        r["maxA"] = float(As.max())
        r["V"] = float(np.trapezoid(As, Ks))
        nz = Ks[As > 0]
        r["dK_area"] = float(nz.max() - nz.min()) if nz.size else 0.0
    save("islets_measured.json", dict(max_iter=max_iter, n_grid=n_grid, islets=islets))


def area_task_iter(args):
    task, max_iter = args
    global MAX_ITER
    MAX_ITER = max_iter
    return area_task(task)


def fit(K, Y):
    K, Y = np.asarray(K), np.asarray(Y)
    (s, c), cov = np.polyfit(np.log10(K), np.log10(Y), 1, cov=True)
    r = np.corrcoef(np.log10(K), np.log10(Y))[0, 1]
    return s, np.sqrt(cov[0, 0]), c, r


def length_from_area(curve, frac=0.01):
    """Islet length: K range over which A(K) >= frac * max A (edges linearly interpolated)."""
    c = np.array(curve)
    K, A = c[:, 0], c[:, 1]
    thr = frac * A.max()
    above = np.nonzero(A >= thr)[0]
    i0, i1 = above[0], above[-1]

    def cross(a, b):
        return K[a] + (thr - A[a]) * (K[b] - K[a]) / (A[b] - A[a]) if A[b] != A[a] else K[a]
    k0 = cross(i0 - 1, i0) if i0 > 0 else K[i0]
    k1 = cross(i1, i1 + 1) if i1 < len(K) - 1 else K[i1]
    return k1 - k0


FAMILIES = {
    "type I (period 4)": "Type I: period 4, on the paper's lines",
    "type II (period 2)": "Type II: period 2, on the paper's lines",
    "accelerator (period 1)": "Accelerator modes: period 1, not on any symmetry line",
    "accelerator doubled (period 2)": "Period-doubled accelerator modes: period 2, not on the paper's lines",
}


def family_of(r, accel_ends):
    if r["q"] == 4 and r["on_paper_lines"]:
        return "type I (period 4)"
    if r["q"] == 2 and r["on_paper_lines"]:
        return "type II (period 2)"
    if r["q"] == 1:
        return "accelerator (period 1)"
    if r["q"] == 2 and any(abs(r["Ki"] - k) < 1e-4 for k in accel_ends):
        return "accelerator doubled (period 2)"
    return None


def report():
    meas = load("islets_measured.json")
    islets = meas["islets"]
    print(f"(areas: leak test with {meas['max_iter']} iterations, {meas['n_grid']}^2 grids)")
    accel_ends = [r["Kf"] for r in islets if r["q"] == 1]
    for r in islets:
        r["family"] = family_of(r, accel_ends)
        r["dK_1pct"] = length_from_area(r["A_curve"]) if r.get("A_curve") and r["maxA"] > 0 else r["dK"]
    print(f"{'family':32s} {'K_i':>8} {'dK(1%)':>8} {'dK orbit':>8} {'max A':>10} {'V':>10}  K_i*dK  K_i^2*maxA  K_i^3*V")
    for r in islets:
        if r["family"]:
            print(f"{r['family']:32s} {r['Ki']:8.4f} {r['dK_1pct']:8.4f} {r['dK']:8.4f} {r['maxA']:10.3e} {r['V']:10.3e}"
                  f"  {r['Ki'] * r['dK_1pct']:6.3f}  {r['Ki'] ** 2 * r['maxA']:9.3f}  {r['Ki'] ** 3 * r['V']:8.3f}")
    others = [r for r in islets if not r["family"]]
    print(f"\nother islets found ({len(others)}):")
    by = {}
    for r in others:
        by.setdefault((r["q"], r["on_paper_lines"], r["symmetric"]), []).append(r)
    for (q, paper, sym), rs in sorted(by.items()):
        ks = ", ".join(f"{x['Ki']:.2f}" for x in rs[:8]) + (" ..." if len(rs) > 8 else "")
        print(f"  period {q:2d}  on paper's lines={paper!s:5}  symmetric={sym!s:5}: {len(rs)} islets, K_i = {ks}")

    fits = {}
    print()
    for fam in FAMILIES:
        rs = [r for r in islets if r["family"] == fam and r["maxA"] > 0]
        if len(rs) < 3:
            continue
        Ki = [r["Ki"] for r in rs]
        fits[fam] = {}
        for key, theory in (("dK_1pct", -1), ("dK", -1), ("maxA", -2), ("V", -3)):
            s_, se, c, rr = fit(Ki, [r[key] for r in rs])
            fits[fam][key] = dict(slope=s_, se=se, intercept=c, r=rr, theory=theory, n=len(rs),
                                  rel_err=abs(s_ - theory) / abs(theory))
            print(f"  {fam:32s} {key:8s}: slope {s_:7.3f} +- {se:.3f}  (theory {theory})  r = {rr:.6f}"
                  f"  delta = {100 * abs(s_ - theory) / abs(theory):.2f}%  n = {len(rs)}")
        if fam.startswith("type I "):
            # principal type I orbit: born at K_i, dies at the next odd multiple of pi
            dk_main = [(2 * np.floor((k / np.pi - 1) / 2) + 3) * np.pi - k for k in Ki]
            s_, se, c, rr = fit(Ki, dk_main)
            fits[fam]["dK_main"] = dict(slope=s_, se=se, intercept=c, r=rr, theory=-1, n=len(rs),
                                        values=dk_main)
            print(f"  {fam:32s} dK_main : slope {s_:7.3f} +- {se:.3f}  (theory -1)  r = {rr:.6f}"
                  f"  K_i*dK_main = {', '.join(f'{k * d:.3f}' for k, d in zip(Ki, dk_main))}")
        # asymptotic regime: drop the islets born below K = 12
        big = [r for r in rs if r["Ki"] > 12]
        if len(big) >= 3:
            fits[fam]["asymptotic"] = {}
            for key, theory in (("dK_1pct", -1), ("maxA", -2), ("V", -3)):
                s_, se, c, rr = fit([r["Ki"] for r in big], [r[key] for r in big])
                fits[fam]["asymptotic"][key] = dict(slope=s_, se=se, r=rr, theory=theory, n=len(big))
            a = fits[fam]["asymptotic"]
            print(f"  {fam:32s} K_i > 12 : dK {a['dK_1pct']['slope']:.3f}  maxA {a['maxA']['slope']:.3f}"
                  f"  V {a['V']['slope']:.3f}  (n = {len(big)})")
    save("fits.json", fits)
    save("islets_final.json", islets)

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))
    for fam in fits:
        rs = [r for r in islets if r["family"] == fam and r["maxA"] > 0]
        Ki = np.array([r["Ki"] for r in rs])
        for ax, key in zip(axes, ("dK_1pct", "maxA", "V")):
            Y = np.array([r[key] for r in rs])
            f = fits[fam][key]
            line, = ax.loglog(Ki, Y, "o", ms=5, label=f"{fam}: {f['slope']:.3f}")
            xs = np.linspace(Ki.min(), Ki.max(), 50)
            ax.loglog(xs, 10 ** f["intercept"] * xs ** f["slope"], "-", lw=1, color=line.get_color())
    for ax, key, theory in zip(axes, (r"length $\Delta K$", r"max area max$(A)$", r"volume $V$"), (-1, -2, -3)):
        ax.set_xlabel(r"$K_i$ (K at which the islet is born)")
        ax.set_title(f"{key}  —  expected slope {theory}")
        ax.grid(alpha=0.3, which="both")
        ax.legend(fontsize=8, title="fitted slope", title_fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "power_laws.png"), dpi=140)

    fig, axes = plt.subplots(1, len(fits), figsize=(4.4 * len(fits), 3.8), squeeze=False)
    for ax, fam in zip(axes[0], fits):
        for r in [r for r in islets if r["family"] == fam and r["maxA"] > 0]:
            c = np.array(r["A_curve"])
            ax.plot((c[:, 0] - r["Ki"]) * r["Ki"], c[:, 1] * r["Ki"] ** 2, lw=1, label=f"K_i={r['Ki']:.1f}")
        ax.set_title(fam, fontsize=10)
        ax.set_xlabel(r"$(K-K_i)\,K_i$")
        ax.set_ylabel(r"$K_i^2\,A(K)$")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=6)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "area_curves_rescaled.png"), dpi=140)


if __name__ == "__main__":
    {"detect": detect, "group": group, "measure": measure, "report": report}[sys.argv[1]]()
