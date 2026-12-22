"""
E1 of RESULTS_REGISTRY.md section E (authors' decision of 2026-11-30): complete side-branch search of the type I tails.

Background (B9 T): beyond the end of the central window, X = (K - K_i) K_i > 2 (K > (2m+1) pi), the chains of a type I
islet continue in side branches. The census found them only where it detected them directly, and the bridging of
extend_copies.py finds one stable solution per restart, so the chain sets were incomplete; adding the images under
S, I_a and S o I_a (p4_type1_tails_complete.py) closed them under the symmetries, but the number of stable tail
orbits still differs between copies (4 in most, 2 in eight, 0 in three). Here every stable period-4 orbit near the
islet is searched for directly.

Search (subcommand `search`; 31 copies: the 15 of the paper and the 16 measured beyond K = 100). Starting chain sets:
those of p4_type1_tails_complete.json. At X = 2.01, 2.03, 2.06, 2.1, 2.15, 2.2, 2.25, 2.3 (the tail of the common type I
grid, which ends at X = 2.3): around each of the four points of the orbit of Proposition 5a -- (pi/2, 0), (3pi/2, pi),
(3pi/2, 0), (pi/2, pi), where the central chain ends at K = (2m+1) pi -- a box of half-width w = max(16, 1.5 x the
largest offset of a known stable tail orbit) / K (the known tail orbits lie within 9.5/K of these points) is covered
by an 801 x 801 grid and classified with the leak test (10^3 iterations: a superset of the regular set at 10^4;
p4_families.leak_regular, identical to the census classifier). In every 8-connected regular region, Newton's method
for q = 4 is started from the deepest point (distance transform), the point nearest the centroid and the four extreme
points (all points of regions with at most six); solutions that are linearly stable and of minimal period 4 are kept
(each orbit once).
Membership: an orbit already in the chain set at that K is skipped. Otherwise its window [K_i', K_f'] is computed as in
the census (stability_window; continuation step min(1e-3, 0.02/K), reach min(3, 60/K) as in extend_to_500.py), and the
orbit belongs to the islet if (a) K_i' = K_i (to 1e-6: the continuation back in K passes the bifurcations and ends at
the islet's birth, the census rule for branches), or (b) it is born where a chain of the islet ends -- 0 <= (K_i' - K_f)
K_i <= 0.05 and its orbit at K_i' within 1/K of that chain's orbit at K_f (the bridging rule of extend_copies.py,
restart at K_f + d within 0.05, scaled with the island size 1/K) -- or (c) it is born on the orbit of Proposition 5a
(|K_i' - (2m+1) pi| < 1e-5, within 1/K of its points). Accepted orbits are added with their images under S, I_a and
S o I_a (the images have the same window); the others are recorded with their windows. A second pass re-tests the
recorded orbits against the enlarged set of chain ends.
Output: per copy the final chain set, the orbits added (X, criterion, window), the orbits not accepted, and the number
of stable orbits of the chain set at each search X, with the closure test (images present) -> p4_type1_tail_search.json

Areas (subcommand `measure`): as in p4_type1_tails_complete.py -- the 19 tail samples X_j = j/60, j = 120..138, of the
common grid re-measured with islet_census.area_task (10^4 iterations, 400^2 grid, identical orbits counted once) with
the final chain sets, two controls (j = 100, 119) that must reproduce the stored values exactly; new curve = stored
curve (islets_final.json / islets_ext500_measured.json) with the tail samples replaced -> p4_type1_tail_search_measured.json

Beyond the grid (subcommand `beyond`): for six copies (K_i = 15.58, 28.20, 47.08, 72.23, 153.9, 480.7) the search is
repeated at X = 2.4, 2.6, 3, 3.5, 4, 5, 6 (box at least 24/K) and A is measured there with the completed chains, to
re-check the SI statement that beyond X = 2.3 the area stays below 0.5% of max A and holds less than 0.1% of V
-> p4_type1_tail_beyond_coarse.json (first run, 2026-12-02: A = 0 at X = 2.4-5.0, A > 0 only at X = 6.0, where the
chains are stable again just before their windows end; its V share is a trapezoid over steps of 1 in X and too coarse).
Subcommand `beyond_dense` (the one that counts): search at X = 2.4, 3, 4, 5, 5.8, 5.9, 5.95, 6.0, 6.05, 6.1, 6.15, then
A at X = 2.3 + 0.1 k up to 5.8 and X = 5.8 + 0.01 k up to 6.25; largest A and V beyond X = 2.3 (trapezoidal rule over
these samples, from the measured A at X = 2.3) -> p4_type1_tail_beyond_dense.json

NumPy/SciPy plus the numba leak kernel of p4_families.py; parallel over copies / samples (nothing else running).
Run:   python 02_2D_type_I_side_branches/p4_type1_tail_search.py search | measure | beyond
"""
import os, sys  # noqa: E401  -- repository paths, see project_paths.py at the repository root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from project_paths import R2D, R4D  # noqa: E402,F401
# Repository version: this step was run on the census before the type I side branches were completed, i.e. on the
# files that p4_type1_branches_install.py later backed up into results/standard_map_2D/v2_backup/ (see README.md).
CENSUS0 = os.path.join(R2D, "v2_backup")
import json
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")

import numpy as np  # noqa: E402
from scipy import ndimage  # noqa: E402

from fast_quadtree import TWO_PI, continue_orbit, find_periodic_orbit, is_minimal_period, stability_window, step, wrap  # noqa: E402

TYPE1 = "type I (period 4)"
DX = 1.0 / 60
J_TAIL = list(range(120, 139))
J_CONTROL = [100, 119]
X_SEARCH = (2.01, 2.03, 2.06, 2.1, 2.15, 2.2, 2.25, 2.3)
X_BEYOND = (2.4, 2.6, 3.0, 3.5, 4.0, 5.0, 6.0)
BEYOND_COPIES = (15.579412, 28.203391, 47.081404, 72.228940, 153.925047, 480.659515)
W0, W0_BEYOND = 16.0, 24.0   # minimum box half-width in units of 1/K
NG = 801
IT_SEARCH = 1000
ANCH = np.array([[np.pi / 2, 0.0], [3 * np.pi / 2, np.pi], [3 * np.pi / 2, 0.0], [np.pi / 2, np.pi]])
SRC = os.path.join(R2D, "p4_type1_tails_complete.json")
OUT_S = os.path.join(R2D, "p4_type1_tail_search.json")
OUT_M = os.path.join(R2D, "p4_type1_tail_search_measured.json")
OUT_B = os.path.join(R2D, "p4_type1_tail_beyond_coarse.json")
WORKERS = int(os.environ.get("WORKERS", 18))


def reach_of(K):
    return min(3.0, 60.0 / K)


def k_end(Ki):
    """(2m+1) pi: end of the central window (Proposition 5a); same expression as islet_census.report (dK_main)."""
    return (2 * math.floor((Ki / math.pi - 1) / 2) + 3) * math.pi


def orbit_pts(x, K, q=4):
    th, p = float(x[0]), float(x[1])
    out = []
    for _ in range(q):
        out.append(np.array([th, p]) % TWO_PI)
        th, p = step(th, p, K)
    return np.array(out)


def dmin(P, Q):
    return min(float(np.hypot(*wrap(a - b))) for a in P for b in Q)


def same(P, Q, tol=1e-6):
    return min(float(np.hypot(*wrap(q - P[0]))) for q in Q) < tol


def img_pts(P, K):
    """Orbit point sets of the images of an orbit under S, I_a and S o I_a (all at the same K)."""
    return [(-P) % TWO_PI, np.c_[-P[:, 0], P[:, 1] + K * np.sin(P[:, 0])] % TWO_PI,
            np.c_[P[:, 0], -P[:, 1] - K * np.sin(P[:, 0])] % TWO_PI]


def window(x, K):
    Ki, Kf, xi, xf = stability_window(np.asarray(x, float), K, 4, dK0=min(1e-3, 0.02 / K), reach=reach_of(K))
    return float(Ki), float(Kf), np.asarray(xi, float), np.asarray(xf, float)


def live_orbits(members, K):
    """Orbits of a chain set at K as islet_census.area_task obtains them (trace < 2; identical orbits once)."""
    h = min(1e-3, 0.02 / K)
    out = []
    for m in members:
        path = continue_orbit(np.asarray(m["x"], float), m["K"], 4, (np.sign(K - m["K"]) or 1.0) * h, K)
        if not path or abs(path[-1][0] - K) > 1.5 * h:
            continue
        r = find_periodic_orbit(*path[-1][1], K, 4)
        if r is None or np.trace(r[1]) >= 2:
            continue
        P = orbit_pts(r[0], K)
        if not any(same(P, Q) for Q, _ in out):
            out.append((P, float(np.trace(r[1]))))
    return out


def search_box(K, c, w, n=NG):
    """Stable minimal-period-4 orbits reached by Newton's method from the regular regions of a box around c."""
    g = (np.arange(n) + 0.5) / n * 2 * w - w
    TH, P = np.meshgrid(c[0] + g, c[1] + g, indexing="ij")
    from p4_families import leak_regular
    reg = leak_regular(TH, P, K, IT_SEARCH)
    lab, nl = ndimage.label(reg, structure=np.ones((3, 3), dtype=int))
    if nl == 0:
        return [], 0
    dist = ndimage.distance_transform_edt(reg)
    seeds = []
    for r, sl in enumerate(ndimage.find_objects(lab), start=1):
        sub = lab[sl] == r
        ii, jj = np.nonzero(sub)
        ii, jj = ii + sl[0].start, jj + sl[1].start
        if ii.size <= 6:
            pick = list(range(ii.size))
        else:
            d = dist[ii, jj]
            ci, cj = ii.mean(), jj.mean()
            pick = {int(np.argmax(d)), int(np.argmin((ii - ci) ** 2 + (jj - cj) ** 2)), int(np.argmin(ii)), int(np.argmax(ii)),
                    int(np.argmin(jj)), int(np.argmax(jj))}
        seeds += [(TH[ii[k], jj[k]], P[ii[k], jj[k]]) for k in pick]
    found = []
    for th, p in seeds:
        res = find_periodic_orbit(th, p, K, 4)
        if res is None:
            continue
        x, J = res
        tr = float(np.trace(J))
        if abs(tr) >= 2 or not is_minimal_period(x, K, 4):
            continue
        Pq = orbit_pts(x, K)
        if not any(same(Pq, Q) for Q, _, _ in found):
            found.append((Pq, tr, x % TWO_PI))
    return found, nl


def run_search(key, Ki, members, xs, w_min):
    """Direct search on a copy; returns the completed chain set and diagnostics."""
    Kend = k_end(Ki)
    chains = [dict(m) for m in members]
    ends = []                                   # (K_f, orbit points at K_f) of every chain of the set
    for m in chains:
        try:
            _, Kf, _, xf = window(m["x"], m["K"])
        except (IndexError, ValueError):
            continue
        Pf = orbit_pts(xf, Kf)
        if not any(abs(Kf - k) < 1e-9 and same(Pf, Q) for k, Q in ends):
            ends.append((Kf, Pf))
    added, rejected, per_x = [], [], []

    def judge(K, x, tr):
        try:
            Ki2, Kf2, xi2, xf2 = window(x, K)
        except (IndexError, ValueError):
            return None, dict(K=K, x=list(map(float, x)), trace=tr, window=None)
        Pi = orbit_pts(xi2, Ki2)
        crit = None
        if abs(Ki2 - Ki) < 1e-6:
            crit = "born with the islet (K_i' = K_i)"
        elif any(0 <= (Ki2 - kf) * Ki <= 0.05 and dmin(Pi, Pc) < 1.0 / K for kf, Pc in ends):
            crit = "born where a chain of the islet ends"
        elif abs(Ki2 - Kend) < 1e-5 and dmin(Pi, ANCH) < 1.0 / K:
            crit = "born on the orbit of Proposition 5a"
        info = dict(K=K, X=(K - Ki) * Ki, x=list(map(float, x)), trace=tr, Ki=Ki2, Kf=Kf2, X_i=(Ki2 - Ki) * Ki,
                    X_f=(Kf2 - Ki) * Ki, criterion=crit)
        return (Kf2, xf2) if crit else None, info

    def accept(K, x, Kf2, xf2, info):
        P = orbit_pts(x, K)
        new = [P] + img_pts(P, K)
        Pf = orbit_pts(xf2, Kf2)
        newf = [Pf] + img_pts(Pf, Kf2)
        for Q, Qf in zip(new, newf):
            if any(same(Q, R) for R in [orbit_pts(m["x"], m["K"]) for m in chains if abs(m["K"] - K) < 1e-12]):
                continue
            chains.append(dict(K=K, x=Q[0].tolist(), Ki=Ki, Kf=Kf2, found_by="search"))
            if not any(abs(Kf2 - k) < 1e-9 and same(Qf, R) for k, R in ends):
                ends.append((Kf2, Qf))
        added.append(info)

    for X in xs:
        K = Ki + X / Ki
        live = live_orbits(chains, K)
        off = max([max(min(float(np.max(np.abs(wrap(p - a)))) for a in ANCH) for p in Q) * K for Q, _ in live], default=0.0)
        w = max(w_min, 1.5 * off) / K
        cands, n_regions = [], 0
        for a in ANCH:
            f, nl = search_box(K, a, w)
            n_regions += nl
            for c in f:
                if not any(same(c[0], Q) for Q, _, _ in cands):
                    cands.append(c)
        n_new = 0
        for P, tr, x in cands:
            if any(same(P, Q) for Q, _ in live):
                continue
            ok, info = judge(K, x, tr)
            if ok:
                accept(K, x, ok[0], ok[1], info)
                live = live_orbits(chains, K)
                n_new += 1
            else:
                rejected.append(info)
        per_x.append(dict(X=X, box_half_width_K=w * K, regions=n_regions, stable_orbits_found=len(cands), added=n_new))
    # second pass: orbits not accepted, against the enlarged set of chain ends
    still = []
    for info in rejected:
        if info.get("window") is None and "Ki" not in info:
            still.append(info)
            continue
        K = info["K"]
        if any(same(orbit_pts(info["x"], K), Q) for Q, _ in live_orbits(chains, K)):
            continue
        ok, info2 = judge(K, np.array(info["x"]), info["trace"])
        if ok:
            info2["second_pass"] = True
            accept(K, np.array(info["x"]), ok[0], ok[1], info2)
        else:
            still.append(info2)
    counts, closure = [], []
    for X in xs:
        K = Ki + X / Ki
        live = live_orbits(chains, K)
        stable = [(Q, t) for Q, t in live if abs(t) < 2]
        miss = sum(not any(same(I, Q) for Q, _ in live) for Q, _ in stable for I in img_pts(Q, K))
        counts.append(dict(X=X, stable_orbits=len(stable), orbits_trace_below_2=len(live), missing_images=miss))
    return dict(key=key, Ki=Ki, n_chains_start=len(members), n_chains=len(chains), members=chains, added=added,
                not_accepted=still, per_x=per_x, counts=counts)


def _search_task(args):
    return run_search(*args)


def search():
    src = {c["key"]: c for c in json.load(open(SRC))["copies"]}
    tasks = [(k, c["Ki"], c["members"], X_SEARCH, W0) for k, c in src.items()]
    out = []
    with ProcessPoolExecutor(min(WORKERS, len(tasks))) as ex:
        for fu in as_completed([ex.submit(_search_task, t) for t in tasks]):
            r = fu.result()
            out.append(r)
            print(f"{r['key']:20s} chains {r['n_chains_start']} -> {r['n_chains']}; added {len(r['added'])} "
                  f"({', '.join(sorted({a['criterion'] for a in r['added']}))}); not accepted {len(r['not_accepted'])}; "
                  f"stable orbits at X = {'/'.join(str(x) for x in X_SEARCH)}: {[c['stable_orbits'] for c in r['counts']]}; "
                  f"missing images {[c['missing_images'] for c in r['counts']]}", flush=True)
    out.sort(key=lambda r: r["Ki"])
    with open(OUT_S, "w") as f:
        json.dump(dict(script="Phase1/p4_type1_tail_search.py search", X=list(X_SEARCH), box_min=W0, grid=NG,
                       iterations=IT_SEARCH, copies=out), f, indent=1)
    print("wrote", OUT_S)


def _area(args):
    import islet_census as ic
    key, j, K, members = args
    ic.MAX_ITER = 10000
    return dict(key=key, j=j, K=K, A=float(ic.area_task((0, K, 4, members, 400))["A"]))


def stored_curves():
    fin = {f"paper|{r['Ki']:.6f}": r for r in json.load(open(os.path.join(CENSUS0, "islets_final.json"))) if r.get("family") == TYPE1}
    ext = {f"ext500|{r['Ki']:.6f}": r for r in json.load(open(os.path.join(CENSUS0, "islets_ext500_measured.json")))
           if r.get("family") == TYPE1 and not r.get("paper")}
    return {**fin, **ext}


def measure():
    import islet_census as ic
    srch = json.load(open(OUT_S))["copies"]
    prev = {c["key"]: c for c in json.load(open(SRC))["copies"]}
    rec = stored_curves()
    tasks = []
    for c in srch:
        r = rec[c["key"]]
        grid = r["Ki"] + np.arange(1, 139) * DX / r["Ki"]          # identical to extend_to_500.grid_of
        tasks += [(c["key"], j, float(grid[j - 1]), c["members"]) for j in J_TAIL + J_CONTROL]
    print(f"{len(tasks)} area evaluations", flush=True)
    res = []
    with ProcessPoolExecutor(WORKERS) as ex:
        futs = [ex.submit(_area, t) for t in tasks]
        for n, fu in enumerate(as_completed(futs), 1):
            res.append(fu.result())
            if n % 50 == 0 or n == len(tasks):
                print(f"  {n}/{len(tasks)}", flush=True)
    out = []
    for c in srch:
        r = rec[c["key"]]
        stored = {round(k, 12): a for k, a in r["A_curve"]}
        new = {x["j"]: x for x in res if x["key"] == c["key"]}
        rows = [dict(j=j, X=j / 60, K=new[j]["K"], A_stored=stored.get(round(new[j]["K"], 12)), A_new=new[j]["A"],
                     control=j in J_CONTROL) for j in J_CONTROL + J_TAIL]
        ctrl = all(x["A_stored"] is not None and x["A_new"] == x["A_stored"] for x in rows if x["control"])
        repl = {round(x["K"], 12): x["A_new"] for x in rows if not x["control"]}
        curve = [[k, repl.get(round(k, 12), a)] for k, a in r["A_curve"]]
        arr = np.array(curve)
        maxA, V, L = float(arr[:, 1].max()), float(np.trapezoid(arr[:, 1], arr[:, 0])), float(ic.length_from_area(arr))
        p = prev[c["key"]]
        out.append(dict(key=c["key"], Ki=r["Ki"], n_chains=c["n_chains"], controls_reproduced=ctrl, samples=rows,
                        A_curve=curve, maxA_stored=r["maxA"], maxA=maxA, V_stored=r["V"], V=V,
                        dK_1pct_stored=r["dK_1pct"], dK_1pct=L, V_tails_complete=p["V"], dK_1pct_tails_complete=p["dK_1pct"]))
        print(f"{c['key']:20s} controls {ctrl}; max A x{maxA / r['maxA']:.6f}; V {V / r['V'] - 1:+.4%} vs stored "
              f"({V / p['V'] - 1:+.4%} vs symmetric completion); dK(1%) {L / r['dK_1pct'] - 1:+.4%} vs stored "
              f"({L / p['dK_1pct'] - 1:+.4%})", flush=True)
    with open(OUT_M, "w") as f:
        json.dump(dict(script="Phase1/p4_type1_tail_search.py measure", copies=out), f, indent=1)
    print("wrote", OUT_M)


def beyond():
    srch = {round(c["Ki"], 6): c for c in json.load(open(OUT_S))["copies"]}
    meas = {round(c["Ki"], 6): c for c in json.load(open(OUT_M))["copies"]}
    tasks = [(srch[k]["key"], srch[k]["Ki"], srch[k]["members"], X_BEYOND, W0_BEYOND) for k in BEYOND_COPIES]
    found = {}
    with ProcessPoolExecutor(min(WORKERS, len(tasks))) as ex:
        for fu in as_completed([ex.submit(_search_task, t) for t in tasks]):
            r = fu.result()
            found[r["key"]] = r
            print(f"{r['key']:20s} beyond X = 2.3: added {len(r['added'])}; stable orbits "
                  f"{[c['stable_orbits'] for c in r['counts']]} at X = {list(X_BEYOND)}", flush=True)
    atasks = []
    for k in BEYOND_COPIES:
        r = found[srch[k]["key"]]
        atasks += [(r["key"], i, r["Ki"] + X / r["Ki"], r["members"]) for i, X in enumerate(X_BEYOND)]
    res = []
    with ProcessPoolExecutor(WORKERS) as ex:
        for fu in as_completed([ex.submit(_area, t) for t in atasks]):
            res.append(fu.result())
    out = []
    for k in BEYOND_COPIES:
        r, m = found[srch[k]["key"]], meas[k]
        a23 = [s["A_new"] for s in m["samples"] if s["j"] == 138][0]
        pts = sorted([(x["K"], x["A"]) for x in res if x["key"] == r["key"]])
        Ks = np.array([m["Ki"] + 2.3 / m["Ki"]] + [p[0] for p in pts])
        As = np.array([a23] + [p[1] for p in pts])
        Vb = float(np.trapezoid(As, Ks))
        out.append(dict(key=r["key"], Ki=m["Ki"], X=list(X_BEYOND), A=[float(a) for a in As[1:]], A_at_2_3=a23,
                        max_A_beyond_over_maxA=float(As[1:].max() / m["maxA"]), V_beyond_over_V=Vb / m["V"],
                        added=r["added"], counts=r["counts"], n_chains=r["n_chains"]))
        print(f"{r['key']:20s} beyond X = 2.3: largest A {As[1:].max() / m['maxA']:.3%} of max A; V share {Vb / m['V']:.4%} "
              f"(trapezoid over X = 2.3, {', '.join(str(x) for x in X_BEYOND)})", flush=True)
    with open(OUT_B, "w") as f:
        json.dump(dict(script="Phase1/p4_type1_tail_search.py beyond", copies=out), f, indent=1)
    print("wrote", OUT_B)


X_BEYOND_SEARCH = (2.4, 3.0, 4.0, 5.0, 5.8, 5.9, 5.95, 6.0, 6.05, 6.1, 6.15)
X_BEYOND_AREA = tuple(np.round(np.arange(2.4, 5.8 - 1e-9, 0.1), 4)) + tuple(np.round(np.arange(5.8, 6.25 + 1e-9, 0.01), 4))
OUT_BD = os.path.join(R2D, "p4_type1_tail_beyond_dense.json")


def beyond_dense():
    srch = {round(c["Ki"], 6): c for c in json.load(open(OUT_S))["copies"]}
    meas = {round(c["Ki"], 6): c for c in json.load(open(OUT_M))["copies"]}
    tasks = [(srch[k]["key"], srch[k]["Ki"], srch[k]["members"], X_BEYOND_SEARCH, W0_BEYOND) for k in BEYOND_COPIES]
    found = {}
    with ProcessPoolExecutor(min(WORKERS, len(tasks))) as ex:
        for fu in as_completed([ex.submit(_search_task, t) for t in tasks]):
            r = fu.result()
            found[r["key"]] = r
            print(f"{r['key']:20s} search beyond X = 2.3: added {len(r['added'])} "
                  f"{[(round(a['X_i'], 3), round(a['X_f'], 3)) for a in r['added']]}; stable orbits "
                  f"{[c['stable_orbits'] for c in r['counts']]} at X = {list(X_BEYOND_SEARCH)}", flush=True)
    atasks = []
    for k in BEYOND_COPIES:
        r = found[srch[k]["key"]]
        atasks += [(r["key"], i, r["Ki"] + X / r["Ki"], r["members"]) for i, X in enumerate(X_BEYOND_AREA)]
    print(f"{len(atasks)} area evaluations", flush=True)
    res = []
    with ProcessPoolExecutor(WORKERS) as ex:
        for fu in as_completed([ex.submit(_area, t) for t in atasks]):
            res.append(fu.result())
    out = []
    for k in BEYOND_COPIES:
        r, m = found[srch[k]["key"]], meas[k]
        a23 = [s["A_new"] for s in m["samples"] if s["j"] == 138][0]
        pts = sorted([(x["K"], x["A"]) for x in res if x["key"] == r["key"]])
        Ks = np.array([m["Ki"] + 2.3 / m["Ki"]] + [p[0] for p in pts])
        As = np.array([a23] + [p[1] for p in pts])
        Vb = float(np.trapezoid(As, Ks))
        Xs = (Ks - m["Ki"]) * m["Ki"]
        nz = Xs[As > 0]
        out.append(dict(key=r["key"], Ki=m["Ki"], X=[float(x) for x in Xs], A=[float(a) for a in As],
                        max_A_beyond_over_maxA=float(As[1:].max() / m["maxA"]), V_beyond_over_V=Vb / m["V"],
                        X_range_A_positive=[float(nz.min()), float(nz.max())] if nz.size else None,
                        added=r["added"], counts=r["counts"], n_chains=r["n_chains"]))
        print(f"{r['key']:20s} beyond X = 2.3: largest A {As[1:].max() / m['maxA']:.3%} of max A; V share {Vb / m['V']:.4%}; "
              f"A > 0 for X in {[round(float(nz.min()), 2), round(float(nz.max()), 2)] if nz.size else None}", flush=True)
    with open(OUT_BD, "w") as f:
        json.dump(dict(script="Phase1/p4_type1_tail_search.py beyond_dense", X_search=list(X_BEYOND_SEARCH),
                       X_area=[float(x) for x in X_BEYOND_AREA], copies=out), f, indent=1)
    print("wrote", OUT_BD)


if __name__ == "__main__":
    {"search": search, "measure": measure, "beyond": beyond, "beyond_dense": beyond_dense}[sys.argv[1]]()
