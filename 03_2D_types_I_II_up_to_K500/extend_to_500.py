"""
Review item: larger K for the 2D families (Nieto et al. go to K = 500). Light form agreed with the authors:
exact windows of every type I / type II copy up to K = 500, areas for every fourth new copy.

Same algorithm as extend_copies.py (prediction of the next birth, Newton from the previous copy's chains at the same
rescaled position, continuation with bridging of touch / pitchfork points), with two changes: (1) K_MAX = 500;
(2) the continuation reach of stability_window is min(3, 60/K) instead of 3 -- windows shrink as 1/K (type II islet
windows ~10/K), and a fixed reach of 3 costs ~1.5e5 continuation steps per direction at K ~ 500.
It starts from the last two census copies (K <= 50), like extend_copies.py, so the copies up to K = 100 must
reproduce the stored extended copies (validation), and writes to results/standard_map_2D/islets_ext500.json without
touching islets.json / islets_final.json.

    python extend_to_500.py windows         # -> results/standard_map_2D/islets_ext500.json (log extend_to_500.log)
    python extend_to_500.py check           # compare the copies up to K = 100 with islets_final.json
    python extend_to_500.py measure         # A(K) of every fourth new copy beyond K = 100, and of the paper's 15 type I
                                            # copies on the common type I grid (grid_of) -> islets_ext500_measured.json
    python extend_to_500.py windows_report  # window exponents over 9 <= K_i <= 500 -> ext500_windows_report.json
    python extend_to_500.py areas_report    # exponents of max A, V, 1%-area length over the extended range
                                            # -> ext500_areas_report.json
(Repository: run as python 03_2D_types_I_II_up_to_K500/extend_to_500.py <subcommand>, from any directory.)
"""
import os, sys  # noqa: E401  -- repository paths, see project_paths.py at the repository root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from project_paths import R2D, R4D  # noqa: E402,F401
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from fast_quadtree import TWO_PI, find_periodic_orbit, stability_window, is_minimal_period, wrap
from islet_census import family_of, on_symmetry_line, on_paper_lines
from extend_copies import orbit_at

OUT = R2D
K_MAX = 500.0
EXT = os.path.join(OUT, "islets_ext500.json")


def reach_of(K):
    return min(3.0, 60.0 / K)


def extend_family(args):
    fam, q = args
    islets = json.load(open(os.path.join(OUT, "islets.json")))
    accel_ends = [r["Kf"] for r in islets if r["q"] == 1]
    copies = sorted([r for r in islets if family_of(r, accel_ends) == fam and not r.get("extended")], key=lambda r: r["Ki"])
    exc = (copies[-1]["Ki"] - copies[-2]["Ki"] - TWO_PI) * copies[-1]["Ki"] ** 2
    prev = copies[-1]
    new = []
    while True:
        Ki_pred = prev["Ki"] + TWO_PI + exc / (prev["Ki"] + TWO_PI) ** 2
        if Ki_pred > K_MAX:
            break
        w_prev = min(m["Kf"] for m in prev["members"] if abs(m["Ki"] - prev["Ki"]) < 1e-3) - prev["Ki"]
        frac = 0.3
        K_old = prev["Ki"] + frac * w_prev
        members = []
        for m in prev["members"]:
            x_old = orbit_at(m, q, K_old)
            if x_old is None:
                continue
            K_new = Ki_pred + frac * w_prev * prev["Ki"] / Ki_pred
            res = find_periodic_orbit(*x_old, K_new, q)
            if res is None or abs(np.trace(res[1])) >= 2 or not is_minimal_period(res[0], K_new, q):
                continue
            x = res[0]
            if any(np.hypot(*wrap(np.array(mm["x"]) - x)) < 1e-6 for mm in members):
                continue
            R = reach_of(K_new)
            Ki, Kf, xi, xf = stability_window(x, K_new, q, dK0=min(1e-3, 0.02 / K_new), reach=R)
            bridged = []
            for _ in range(5):
                nxt = None
                for d in (1e-6, 1e-4, 1e-3, 3e-3):
                    for off in ((0, 0), (0.02, 0), (-0.02, 0), (0, 0.02), (0, -0.02), (0.005, 0), (-0.005, 0)):
                        res2 = find_periodic_orbit(xf[0] + off[0], xf[1] + off[1], Kf + d, q)
                        if (res2 is not None and abs(np.trace(res2[1])) < 2
                                and is_minimal_period(res2[0], Kf + d, q) and np.hypot(*wrap(res2[0] - xf)) < 0.05):
                            nxt = (res2[0], Kf + d)
                            break
                    if nxt is not None:
                        break
                if nxt is None:
                    break
                _, Kf2, _, xf2 = stability_window(nxt[0], nxt[1], q, dK0=min(1e-3, 0.02 / K_new), reach=R)
                if Kf2 <= Kf + 1e-9:
                    break
                bridged.append((nxt[0], nxt[1]))
                Kf, xf = Kf2, xf2
            members.append(dict(K=float(K_new), x=x.tolist(), Ki=float(Ki), Kf=float(Kf), xi=xi.tolist(), xf=xf.tolist()))
            for xb, Kb in bridged:
                if not any(np.hypot(*wrap(np.array(mm["x"]) - xb)) < 1e-6 for mm in members):
                    members.append(dict(K=float(Kb), x=xb.tolist(), Ki=float(Ki), Kf=float(Kf), xi=xi.tolist(), xf=xf.tolist()))
        if not members:
            print(f"  {fam}: no copy found near K_i = {Ki_pred:.4f}; stopping", flush=True)
            break
        Ki = min(m["Ki"] for m in members)
        born = [m for m in members if abs(m["Ki"] - Ki) < 1e-3]
        Kf = max(m["Kf"] for m in born)
        rec = dict(q=q, Ki=Ki, Kf=Kf, dK=Kf - Ki, n_chains=len(born), family=fam, Ki_pred=float(Ki_pred),
                   symmetric=any(on_symmetry_line(m["x"], m["K"], q) for m in born),
                   on_paper_lines=any(on_paper_lines(m["x"], m["K"], q) for m in born),
                   members=[dict(K=m["K"], x=m["x"], Ki=m["Ki"], Kf=m["Kf"]) for m in born], extended=True)
        print(f"  {fam}: predicted K_i = {Ki_pred:.4f}, found K_i = {Ki:.5f}, K_f = {Kf:.5f}, "
              f"K_i*dK = {Ki * (Kf - Ki):.3f}, chains = {len(born)}, on paper's lines = {rec['on_paper_lines']}", flush=True)
        new.append(rec)
        exc = (Ki - prev["Ki"] - TWO_PI) * Ki ** 2
        prev = rec
    return new


def windows():
    with ProcessPoolExecutor(2) as ex:
        res = list(ex.map(extend_family, (("type I (period 4)", 4), ("type II (period 2)", 2))))
    out = res[0] + res[1]
    json.dump(out, open(EXT, "w"), indent=1)
    print(f"wrote {EXT}: {len(res[0])} type I and {len(res[1])} type II copies beyond the census")


def check():
    ext = json.load(open(EXT))
    fin = json.load(open(os.path.join(OUT, "islets_final.json")))
    worst = 0.0
    n = 0
    for fam in ("type I (period 4)", "type II (period 2)"):
        old = sorted([r for r in fin if r.get("family") == fam and r.get("extended")], key=lambda r: r["Ki"])
        new = sorted([r for r in ext if r["family"] == fam and r["Ki"] <= 100], key=lambda r: r["Ki"])
        print(f"{fam}: stored extended copies {len(old)}, recomputed up to K = 100: {len(new)}")
        for a, b in zip(old, new):
            d = max(abs(a["Ki"] - b["Ki"]), abs(a["Kf"] - b["Kf"]))
            worst = max(worst, d)
            n += 1
            print(f"   K_i {a['Ki']:.9f} vs {b['Ki']:.9f}   K_f {a['Kf']:.9f} vs {b['Kf']:.9f}   chains {len(a['members'])} vs {len(b['members'])}")
    print(f"max |difference| of K_i, K_f over {n} copies: {worst:.2e}  {'PASS' if worst < 1e-8 else 'CHECK'}")


def _central_end(args):
    """Own window end (no bridging) of every chain of a type I copy born at K_i; returns the end closest to the next
    odd multiple of pi and its distance from it."""
    r, = args
    end = (2 * np.floor((r["Ki"] / np.pi - 1) / 2) + 3) * np.pi
    best = None
    for m in r["members"]:
        if abs(m["Ki"] - r["Ki"]) > 1e-3:
            continue
        try:
            kf = stability_window(np.array(m["x"]), m["K"], 4, dK0=min(1e-3, 0.02 / m["K"]), reach=reach_of(m["K"]))[1]
        except (IndexError, ValueError):
            continue
        if best is None or abs(kf - end) < abs(best - end):
            best = kf
    return dict(Ki=r["Ki"], end=end, Kf_central=best, diff=None if best is None else best - end)


def all_copies():
    fin = json.load(open(os.path.join(OUT, "islets_final.json")))
    ext = json.load(open(EXT))
    out = {}
    for fam in ("type I (period 4)", "type II (period 2)"):
        old = [r for r in fin if r.get("family") == fam]
        new = [r for r in ext if r["family"] == fam and r["Ki"] > 100]
        out[fam] = sorted(old, key=lambda r: r["Ki"]) + sorted(new, key=lambda r: r["Ki"])
    return out


def windows_report():
    cop = all_copies()
    t1, t2 = cop["type I (period 4)"], cop["type II (period 2)"]
    print(f"copies with 9 <= K_i <= 500: type I {sum(1 for r in t1 if 9 <= r['Ki'] <= 500)}, "
          f"type II {sum(1 for r in t2 if 9 <= r['Ki'] <= 500)} (Nieto et al.: 79 and 78)")
    # verify the type I central-orbit window end at (2m+1) pi on every 8th new copy
    sample = [r for r in t1 if r["Ki"] > 100][::8]
    with ProcessPoolExecutor(min(8, len(sample))) as ex:
        ends = list(ex.map(_central_end, [(r,) for r in sample]))
    for e in ends:
        print(f"   type I K_i = {e['Ki']:.4f}: central chain's own window ends {e['diff']:+.2e} from (2m+1)pi")
    worst = max(abs(e["diff"]) for e in ends)
    res = {}
    for fam, rows, how in (("type I central window", t1, "odd_pi"), ("type II window", t2, "islet")):
        Ki = np.array([r["Ki"] for r in rows])
        if how == "odd_pi":
            dK = np.array([(2 * np.floor((k / np.pi - 1) / 2) + 3) * np.pi - k for k in Ki])
        else:
            dK = np.array([r["Kf"] - r["Ki"] for r in rows])
        for lab, sel in (("K_i <= 97 (paper)", Ki <= 97.5), ("9 <= K_i <= 500", (Ki >= 9) & (Ki <= 500))):
            (s, c), cov = np.polyfit(np.log10(Ki[sel]), np.log10(dK[sel]), 1, cov=True)
            res[f"{fam} | {lab}"] = dict(slope=float(s), se=float(np.sqrt(cov[0, 0])), n=int(sel.sum()),
                                         KidK_last=float(Ki[sel][-1] * dK[sel][-1]))
            print(f"   {fam:22s} {lab:18s}: exponent {s:.4f} +- {np.sqrt(cov[0, 0]):.4f} (n = {sel.sum()}); "
                  f"K_i dK of the last copy {Ki[sel][-1] * dK[sel][-1]:.4f}")
    res["type I central end check"] = dict(n=len(ends), max_abs_diff=float(worst), sample=ends)
    json.dump(res, open(os.path.join(OUT, "ext500_windows_report.json"), "w"), indent=1)
    print("wrote ext500_windows_report.json")


MEAS = os.path.join(OUT, "islets_ext500_measured.json")
MEAS_PTS = os.path.join(OUT, "islets_ext500_area_points.jsonl")
TYPE1 = "type I (period 4)"
X_END_I, DX_I = 2.3, 1.0 / 60  # type I: common grid in X = (K - K_i) K_i


def grid_of(r):
    """Sample points of A(K). Type I: X_j = j/60, j = 1, ..., 138 (0 < X <= 2.3) in X = (K - K_i) K_i, the same for every
    copy. The windows [K_i, K_f] stored for type I copies end either at the death of the central orbit (X = 2.0) or
    where long-lived member chains die (X = 6), so a 121-point grid on [K_i, K_f] samples the islet three times more
    coarsely in the second case; beyond X = 2.3 the stored curves hold < 0.1% of V and A < 0.5% of max A.
    Other families: the 119 interior points of a 121-point grid on [K_i, K_f] (windows consistent across copies)."""
    if r["family"] == TYPE1:
        return r["Ki"] + np.arange(1, int(round(X_END_I / DX_I)) + 1) * DX_I / r["Ki"]
    return np.linspace(r["Ki"], r["Kf"], 121)[1:-1]


def step_of(r):
    return DX_I / r["Ki"] if r["family"] == TYPE1 else (r["Kf"] - r["Ki"]) / 120


def end_of(r):
    """Upper end of the sampled range: X = 2.3 (measured, last grid point) for type I, K_f (A = 0) otherwise."""
    return r["Ki"] + X_END_I / r["Ki"] if r["family"] == TYPE1 else r["Kf"]


def _area(args):
    import islet_census as ic
    key, K, q, members = args
    ic.MAX_ITER = 10000
    return dict(key=key, K=K, A=float(ic.area_task((0, K, q, members, 400))["A"]))


def measure():
    """A(K) as islet_census.measure (grid_of(r), then 17 points within one grid step of the largest sample, those already
    sampled skipped; 1e4 iterations, 400^2 grid) for every fourth new copy beyond K = 100 (sorted by K_i, starting with
    the first) and, on the common type I grid, for the 15 type I copies of the paper (islets_final.json, flag
    paper=True), so that all type I curves are sampled alike."""
    from concurrent.futures import as_completed
    ext = json.load(open(EXT))
    sel = []
    for fam in (TYPE1, "type II (period 2)"):
        new = sorted([r for r in ext if r["family"] == fam and r["Ki"] > 100], key=lambda r: r["Ki"])
        sel += new[::4]
    fin = json.load(open(os.path.join(OUT, "islets_final.json")))
    sel += [dict(r, paper=True) for r in sorted([r for r in fin if r.get("family") == TYPE1], key=lambda r: r["Ki"])]
    done = {}
    if os.path.exists(MEAS_PTS):
        for line in open(MEAS_PTS):
            x = json.loads(line)
            done[(x["key"], round(x["K"], 12))] = x["A"]
    workers = int(os.environ.get("WORKERS", 18))

    def run(tasks, label):
        tasks = [t for t in tasks if (t[0], round(t[1], 12)) not in done]
        print(f"  {label}: {len(tasks)} area evaluations", flush=True)
        with ProcessPoolExecutor(workers) as ex, open(MEAS_PTS, "a") as f:
            futs = [ex.submit(_area, t) for t in tasks]
            for n, fu in enumerate(as_completed(futs), 1):
                x = fu.result()
                done[(x["key"], round(x["K"], 12))] = x["A"]
                f.write(json.dumps(x) + "\n")
                f.flush()
                if n % 200 == 0 or n == len(tasks):
                    print(f"    {n}/{len(tasks)}", flush=True)

    key_of = lambda r: f"{r['family']}|{r['Ki']:.6f}"  # noqa: E731
    run([(key_of(r), float(K), r["q"], r["members"]) for r in sel for K in grid_of(r)], "grid")
    tasks, refine = [], {}
    for r in sel:
        grid = grid_of(r)
        vals = [(K, done[(key_of(r), round(float(K), 12))]) for K in grid]
        kmax = max(vals, key=lambda v: v[1])[0]
        h = step_of(r)
        refine[key_of(r)] = [float(K) for K in np.linspace(kmax - h, kmax + h, 17)
                             if r["Ki"] < K < end_of(r) and min(abs(K - g) for g in grid) > 1e-9]
        tasks += [(key_of(r), K, r["q"], r["members"]) for K in refine[key_of(r)]]
    run(tasks, "refine")
    import islet_census as ic
    out = []
    for r in sel:
        # only this record's grid and refinement points (the points file may hold other samples of the same key)
        ks = sorted({round(float(K), 12) for K in grid_of(r)} | {round(K, 12) for K in refine[key_of(r)]})
        pts = [(k, done[(key_of(r), k)]) for k in ks]
        tail = [] if r["family"] == TYPE1 else [(r["Kf"], 0.0)]
        Ks = np.array([r["Ki"]] + [k for k, _ in pts] + [k for k, _ in tail])
        As = np.array([0.0] + [a for _, a in pts] + [a for _, a in tail])
        rr = dict(r)
        if r.get("paper"):
            rr["stored"] = dict(maxA=r["maxA"], V=r["V"], dK_1pct=r["dK_1pct"], n_points=len(r["A_curve"]),
                                X_window=(r["Kf"] - r["Ki"]) * r["Ki"])
        rr.update(A_curve=[[float(k), float(a)] for k, a in zip(Ks, As)], maxA=float(As.max()),
                  V=float(np.trapezoid(As, Ks)), dK_1pct=float(ic.length_from_area(np.c_[Ks, As])),
                  grid="X = j/60, j = 1..138" if r["family"] == TYPE1 else "121 points on [K_i, K_f]")
        out.append(rr)
    json.dump(out, open(MEAS, "w"), indent=1)
    print(f"wrote {MEAS} ({len(out)} islets)")


def areas_report():
    """Exponents of max A, V (and the 1%-area length) over the paper's copies (K_i <= 97, islets_final.json) together
    with the measured new copies (every fourth beyond K = 100)."""
    fin = json.load(open(os.path.join(OUT, "islets_final.json")))
    new = json.load(open(MEAS))
    res = {}
    for fam in (TYPE1, "type II (period 2)"):
        stored = sorted([r for r in fin if r.get("family") == fam], key=lambda r: r["Ki"])
        nn = sorted([r for r in new if r["family"] == fam and not r.get("paper")], key=lambda r: r["Ki"])
        # type I: the paper's copies re-measured on the common grid (stored curves listed for comparison)
        old = sorted([r for r in new if r["family"] == fam and r.get("paper")], key=lambda r: r["Ki"]) if fam == TYPE1 else stored
        sets = [("K_i <= 97 (paper)", old), ("9 <= K_i <= 500", old + nn), ("new copies only", nn)]
        if fam == TYPE1:
            sets.insert(0, ("K_i <= 97, stored curves", stored))
            for r in old:
                s = r["stored"]
                print(f"     paper copy K_i = {r['Ki']:6.2f} (stored X-window {s['X_window']:.2f}): max A {r['maxA'] / s['maxA']:.4f}, "
                      f"V {r['V'] / s['V']:.4f}, dK(1%) {r['dK_1pct'] / s['dK_1pct']:.4f} x stored")
        for lab, rows in sets:
            Ki = np.array([r["Ki"] for r in rows])
            line = dict(n=len(rows), Ki_range=[float(Ki.min()), float(Ki.max())])
            for q, key in (("maxA", "maxA"), ("V", "V"), ("dK_1pct", "dK_1pct")):
                Y = np.array([r[key] for r in rows])
                (s, c), cov = np.polyfit(np.log10(Ki), np.log10(Y), 1, cov=True)
                line[q] = dict(slope=float(s), se=float(np.sqrt(cov[0, 0])))
            res[f"{fam} | {lab}"] = line
            print(f"{fam:20s} {lab:18s} n={len(rows):2d}: max A {line['maxA']['slope']:.4f}+-{line['maxA']['se']:.4f}, "
                  f"V {line['V']['slope']:.4f}+-{line['V']['se']:.4f}, dK(1%) {line['dK_1pct']['slope']:.4f}+-{line['dK_1pct']['se']:.4f}")
        for r in nn[:: max(1, len(nn) // 4)]:
            print(f"     K_i = {r['Ki']:.2f}: K_i^2 max A = {r['Ki'] ** 2 * r['maxA']:.3f}, K_i^3 V = {r['Ki'] ** 3 * r['V']:.3f}")
    json.dump(res, open(os.path.join(OUT, "ext500_areas_report.json"), "w"), indent=1)
    print("wrote ext500_areas_report.json")


if __name__ == "__main__":
    {"windows": windows, "check": check, "windows_report": windows_report, "measure": measure,
     "areas_report": areas_report}[sys.argv[1]]()
