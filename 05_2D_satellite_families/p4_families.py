"""
Phase 4 (pre-submission), item F: three further islet families of the census, followed to K ~ 100.

The census (islet_census.py) found 57 islets besides the four fitted families. Three of them recur in K like the type I
and II islets, and none lies on the lines scanned by Nieto et al. (p = 2 theta, p = 2 theta - 2 pi):

  acc13  period 3, born at K_eff^2 = K^2 - (2 pi n)^2 ~ 8 next to accelerator mode n (census n = 2..6): the elliptic
         1:3 resonance chain of the accelerator mode (its window ends near the 1:3 resonance K_eff = 3).
  acc14  period 4, born exactly at K_eff = 2, the 1:4 resonance of accelerator mode n (census n = 2..5). At the same K
         the period-2 orbit (theta_B, pi) <-> (theta_B + pi, pi), which ends every type II islet, period-doubles, so the
         islet (census definition: stable chains of one period born at the same K_i) also contains that doubled chain
         (found by the census for n = 2 only).
  t2s4   period 4, born at X = (K - K_i) K_i ~ 2 of type II copy (census: K_i = 11.89, 18.41, 31.16), where the type II
         central orbit comes close to period doubling (trace -> -2).

Continuation to new copies (why this way): copies of a satellite family sit at the same rescaled position relative to
their parent, so a new copy is located like the type I / II copies in extend_copies.py -- Newton's method started from
the previous copy at the same rescaled position -- except that the starting guess is the parent orbit point of the new
copy plus the previous offset from the parent, scaled by 1/K (island sizes scale as 1/K). Rescaled position: K_eff^2
for the accelerator satellites (exact), X = (K - K_i^II) K_i^II for the type II satellites. Each chain found is
completed by its images under the map's symmetry S(theta, p) = (-theta, -p) and the reversing involution
I_a(theta, p) = (-theta, p + K sin theta) (and S I_a): all images are periodic orbits with the same window, and the
census counts mirror chains as distinct chains. The census copies inside its range are recomputed this way and must
reproduce the census windows (`validate`).

Areas (why this way): the leak test and the area of a chain are those of the census (1e4 iterations, 400 x 400 grid,
connected leak-regular component around one orbit point, chains whose islands touch counted once), with two changes:
 (1) these islands are ~100 times smaller in area than the accelerator islands, so the grid box starts at half-width
     1/K instead of 4/K and is doubled (up to 6 times) until the component does not touch its edge -- the island then
     covers a comparable number of grid points in every copy (several thousand at the maxima); when the component
     reaches the box edge and a parent orbit point lies outside the box, the box is enlarged at once to 1.2 times the
     distance of that point, so that a merge with the parent island is detected without intermediate doublings;
 (2) satellite islands begin inside the island of their parent (the census-style component of the satellite is the
     parent's island during the first 10-25% of the window; p4 exploratory check of 2026-11-30). While a parent orbit
     point lies in the component, the region is the parent's island, already counted in the parent islet, so the
     satellite contributes zero area at that K (each connected region counted once, as in the census merge rule).
     The fraction of samples affected and the first separated sample are recorded.
The leak classifier is compiled with numba using the same operations in the same order as fast_quadtree.classify_leak
(no fastmath); `kernel_check` verifies identical labels on test grids.

    python p4_families.py kernel_check
    python p4_families.py windows       # -> results/standard_map_2D/p4_families_windows.json
    python p4_families.py validate      # recomputed census copies vs islets_final.json
    python p4_families.py measure       # A(K) -> results/standard_map_2D/p4_families_points.jsonl, p4_families_measured.json
    python p4_families.py report        # fits -> results/standard_map_2D/p4_families_report.json
"""
import os, sys  # noqa: E401  -- repository paths, see project_paths.py at the repository root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from project_paths import R2D, R4D  # noqa: E402,F401
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
from numba import njit
from scipy import ndimage

from fast_quadtree import (TWO_PI, LEAKS, classify_leak, find_periodic_orbit, stability_window, is_minimal_period, wrap,
                           step, continue_orbit)

OUT = R2D
K_MAX = 100.0
MAX_ITER = 10000
NGRID = 400
H0 = 1.0             # initial box half-width H0 / K (census: 4 / K; these islands are ~100x smaller in area)
MAX_DOUBLINGS = 6
WIN = os.path.join(OUT, "p4_families_windows.json")
PTS = os.path.join(OUT, "p4_families_points.jsonl")
MEAS = os.path.join(OUT, "p4_families_measured.json")
REP = os.path.join(OUT, "p4_families_report.json")

FAM = {
    "acc13": dict(label="1:3 satellites of the accelerator modes", q=3, seed=37, parent="acc", n0=2),
    "acc14": dict(label="1:4 satellites of the accelerator modes", q=4, seed=36, parent="acc", n0=2),
    "t2s4": dict(label="period-4 satellites of the type II islets", q=4, seed=32, parent="t2", n0=0),
}


# ------------------------------------------------------------------------------------------------ leak test (numba)
@njit(cache=True)
def _leak_flat(TH, P, K, max_iter, a0, b0, a1, b1):
    n = TH.size
    out = np.ones(n, dtype=np.bool_)
    for i in range(n):
        th = TH[i] % TWO_PI
        p = P[i] % TWO_PI
        for _ in range(max_iter):
            p = (p + K * np.sin(th)) % TWO_PI
            th = (th + p) % TWO_PI
            if (th > a0 and th < b0) or (th > a1 and th < b1):
                out[i] = False
                break
    return out


def leak_regular(TH, P, K, max_iter=MAX_ITER):
    r = _leak_flat(np.ascontiguousarray(TH, dtype=np.float64).ravel(), np.ascontiguousarray(P, dtype=np.float64).ravel(),
                   float(K), int(max_iter), LEAKS[0][0], LEAKS[0][1], LEAKS[1][0], LEAKS[1][1])
    return r.reshape(np.shape(TH))


def kernel_check():
    rng = np.random.default_rng(3)
    tot = diff = 0
    for K, c, w, it in ((12.9, (1.68, 0.0), 0.3, 10000), (25.3, (1.6, 0.05), 0.1, 10000), (7.5, (3.0, 3.0), 2.0, 1000),
                        (31.23, (1.62, 3.1), 0.2, 10000)):
        g = (np.arange(160) + 0.5) / 160 * 2 * w - w
        TH, P = np.meshgrid(c[0] + g, c[1] + g, indexing="ij")
        a = classify_leak(TH, P, K, it)
        b = leak_regular(TH, P, K, it)
        tot += a.size
        diff += int((a != b).sum())
        TH2, P2 = rng.uniform(0, TWO_PI, 20000), rng.uniform(0, TWO_PI, 20000)
        a2, b2 = classify_leak(TH2, P2, K, it), leak_regular(TH2, P2, K, it)
        tot += a2.size
        diff += int((a2 != b2).sum())
    print(f"kernel_check: {diff} of {tot} labels differ between numpy classify_leak and the numba kernel")
    return diff, tot


# ------------------------------------------------------------------------------------------------ geometry helpers
def chain_points(x, K, q):
    th, p = float(x[0]), float(x[1])
    out = []
    for _ in range(q):
        out.append(np.array([th, p]) % TWO_PI)
        th, p = step(th, p, K)
    return np.array(out)


def images(x, K):
    """Images of a point under S, I_a and S I_a (each maps periodic orbits to periodic orbits)."""
    th, p = x
    ia = np.array([-th, p + K * np.sin(th)]) % TWO_PI
    return [np.array([-th, -p]) % TWO_PI, ia, np.array([-ia[0], -ia[1]]) % TWO_PI]


def same_orbit(x, y, K, q, tol=1e-6):
    return np.hypot(*wrap(chain_points(x, K, q) - y).T).min() < tol


def theta_B(n, K):
    return math.pi - math.asin(2 * math.pi * n / K)


def accel_parent_points(n, K):
    """Accelerator modes +n and -n, and the period-2 orbits (theta_B, pi) <-> (theta_B + pi, pi) (and mirror)."""
    tb = theta_B(n, K)
    return np.array([[tb, 0.0], [TWO_PI - tb, 0.0], [tb, math.pi], [(tb + math.pi) % TWO_PI, math.pi],
                     [TWO_PI - tb, math.pi], [(math.pi - tb) % TWO_PI, math.pi]])


_FIN = None


def census():
    global _FIN
    if _FIN is None:
        _FIN = json.load(open(os.path.join(OUT, "islets_final.json")))
    return _FIN


def type2_copies():
    return sorted([r for r in census() if r.get("family") == "type II (period 2)"], key=lambda r: r["Ki"])


def orbit_at(member, q, K):
    h = min(1e-3, 0.02 / K)
    path = continue_orbit(member["x"], member["K"], q, (np.sign(K - member["K"]) or 1.0) * h, K)
    if not path or abs(path[-1][0] - K) > 1.5 * h:
        return None
    res = find_periodic_orbit(*path[-1][1], K, q)
    return None if res is None else res[0]


def t2_parent_points(j, K):
    """Orbit points (and symmetry images) of every chain of type II copy j alive at K."""
    r = type2_copies()[j]
    pts = []
    for m in r["members"]:
        x = orbit_at(m, 2, K)
        if x is None:
            continue
        for y in chain_points(x, K, 2):
            pts.append(y)
            pts += images(y, K)
    return np.array(pts) if pts else np.zeros((0, 2))


def parent_ref(fam, c):
    """Reference K of parent copy c (accelerator: 2 pi n; type II: K_i of copy c) and the rescaling factor."""
    if FAM[fam]["parent"] == "acc":
        return 2 * math.pi * c
    return type2_copies()[c]["Ki"]


def s_of_K(fam, c, K):
    """Rescaled position: K_eff^2 = K^2 - (2 pi n)^2 (accelerator satellites), X = (K - K_i) K_i (type II satellites)."""
    if FAM[fam]["parent"] == "acc":
        return K * K - (2 * math.pi * c) ** 2
    Kp = type2_copies()[c]["Ki"]
    return (K - Kp) * Kp


def K_of_s(fam, c, s):
    if FAM[fam]["parent"] == "acc":
        return math.sqrt((2 * math.pi * c) ** 2 + s)
    Kp = type2_copies()[c]["Ki"]
    return Kp + s / Kp


def parent_points(fam, c, K):
    return accel_parent_points(c, K) if FAM[fam]["parent"] == "acc" else t2_parent_points(c, K)


# ------------------------------------------------------------------------------------------------ windows
def window_with_bridging(x, K, q):
    """stability_window plus the census rule of following orbits through trace-touching / pitchfork points
    (as in extend_copies.py). Returns (Ki, Kf, xi, xf, bridged)."""
    R = min(3.0, 60.0 / K)
    dK0 = min(1e-4, 0.002 / K)
    Ki, Kf, xi, xf = stability_window(x, K, q, dK0=dK0, reach=R)
    bridged = []
    for _ in range(5):
        nxt = None
        for d in (1e-7, 1e-6, 1e-5, 1e-4):
            for off in ((0, 0), (0.002, 0), (-0.002, 0), (0, 0.002), (0, -0.002), (0.0005, 0), (-0.0005, 0)):
                res2 = find_periodic_orbit(xf[0] + off[0], xf[1] + off[1], Kf + d, q)
                if (res2 is not None and abs(np.trace(res2[1])) < 2 and is_minimal_period(res2[0], Kf + d, q)
                        and np.hypot(*wrap(res2[0] - xf)) < 0.01):
                    nxt = (res2[0], Kf + d)
                    break
            if nxt is not None:
                break
        if nxt is None:
            break
        _, Kf2, _, xf2 = stability_window(nxt[0], nxt[1], q, dK0=dK0, reach=R)
        if Kf2 <= Kf + 1e-10:
            break
        bridged.append((nxt[0].tolist(), float(nxt[1])))
        Kf, xf = Kf2, xf2
    return Ki, Kf, xi, xf, bridged


def complete_chains(x, K, q):
    """The chain through x and its distinct symmetry images at K (all periodic orbits of period q)."""
    out = [np.array(x) % TWO_PI]
    for y in images(x, K):
        res = find_periodic_orbit(*y, K, q)
        if res is None or np.hypot(*wrap(res[0] - y)) > 1e-8:
            continue
        if not any(same_orbit(z, res[0], K, q) for z in out):
            out.append(res[0])
    return out


def find_copy(fam, c_prev, prev, c_new, s_frac=0.3):
    """Locate the copy of family fam at parent copy c_new from the previous copy (record prev at parent copy c_prev).
    Returns a list of chain records (dict K, x, Ki, Kf) or []."""
    q = FAM[fam]["q"]
    s_i, s_f = prev["s_i"], prev["s_f"]
    s0 = s_i + s_frac * (s_f - s_i)
    K_old, K_new = K_of_s(fam, c_prev, s0), K_of_s(fam, c_new, s0)
    scale = parent_ref(fam, c_prev) / parent_ref(fam, c_new)
    P_old, P_new = parent_points(fam, c_prev, K_old), parent_points(fam, c_new, K_new)
    found = []
    for m in prev["chains"] + prev["other_chains"]:
        x_old = orbit_at(m, q, K_old)
        if x_old is None:
            continue
        for xo in chain_points(x_old, K_old, q)[:1]:
            j = int(np.argmin(np.hypot(*wrap(P_old - xo).T)))
            delta = wrap(xo - P_old[j])
            jn = int(np.argmin(np.hypot(*wrap(P_new - P_old[j]).T)))
            for fac in (1.0, 0.9, 1.1, 0.8, 1.25):
                guess = P_new[jn] + delta * scale * fac
                res = find_periodic_orbit(*guess, K_new, q)
                if (res is None or abs(np.trace(res[1])) >= 2 or not is_minimal_period(res[0], K_new, q)
                        or np.hypot(*wrap(res[0] - guess)) > 0.5 * np.hypot(*delta) * scale):
                    continue
                if not any(same_orbit(f, res[0], K_new, q) for f in found):
                    found.append(res[0])
                break
    chains = []
    for x in found:
        for y in complete_chains(x, K_new, q):
            if any(same_orbit(np.array(ch["x"]), y, K_new, q) for ch in chains):
                continue
            Ki, Kf, xi, xf, bridged = window_with_bridging(y, K_new, q)
            chains.append(dict(K=float(K_new), x=[float(y[0]), float(y[1])], Ki=float(Ki), Kf=float(Kf),
                               bridged=bridged))
    return chains


S_TOL = 1e-3   # births of the chains of one islet agree to ~1e-6 in K only (the window edge is where Newton or the
               # minimal-period test fails as a chain emerges from its parent), so chains are grouped by their birth in
               # the rescaled position s, within 1e-3 (1e-5 in K or less for K >= 12)


def record(fam, c, chains):
    """Islet record from its chains: K_i = smallest birth; chains born there (within S_TOL in s) form the islet."""
    Ki = min(ch["Ki"] for ch in chains)
    s0 = s_of_K(fam, c, Ki)
    born = [ch for ch in chains if abs(s_of_K(fam, c, ch["Ki"]) - s0) < S_TOL]
    Kf = max(ch["Kf"] for ch in born)
    return dict(family=fam, parent_copy=c, q=FAM[fam]["q"], Ki=Ki, Kf=Kf, dK=Kf - Ki, n_chains=len(born),
                s_i=s_of_K(fam, c, Ki), s_f=s_of_K(fam, c, Kf), chains=born,
                other_chains=[ch for ch in chains if abs(s_of_K(fam, c, ch["Ki"]) - s0) >= S_TOL])


def seed_record(fam):
    """The first census copy of the family, its chains completed by symmetry and their windows recomputed."""
    r = census()[FAM[fam]["seed"]]
    q = r["q"]
    c = FAM[fam]["n0"]
    chains = []
    for m in r["members"]:
        for y in complete_chains(np.array(m["x"]), m["K"], q):
            if any(same_orbit(np.array(ch["x"]), y, m["K"], q) for ch in chains if abs(ch["K"] - m["K"]) < 1e-12):
                continue
            Ki, Kf, xi, xf, bridged = window_with_bridging(y, m["K"], q)
            chains.append(dict(K=float(m["K"]), x=[float(y[0]), float(y[1])], Ki=float(Ki), Kf=float(Kf), bridged=bridged))
    # chains given at different K may be the same orbit: deduplicate at a common K inside all windows
    uniq = []
    for ch in chains:
        Kc = 0.5 * (r["Ki"] + r["Kf"])
        x = orbit_at(ch, q, Kc)
        if x is None:
            uniq.append(ch)
            continue
        if not any((orbit_at(u, q, Kc) is not None) and same_orbit(orbit_at(u, q, Kc), x, Kc, q) for u in uniq):
            uniq.append(ch)
    return record(fam, c, uniq)


def windows():
    out = {}
    for fam in FAM:
        t0 = time.time()
        prev = seed_record(fam)
        recs = [prev]
        c = prev["parent_copy"]
        print(f"{fam}: seed copy {c}: K_i = {prev['Ki']:.9f}, K_f = {prev['Kf']:.9f}, chains {prev['n_chains']} "
              f"(+{len(prev['other_chains'])} other), s_i = {prev['s_i']:.6f}", flush=True)
        while True:
            c_new = c + 1
            if FAM[fam]["parent"] == "t2" and c_new >= len(type2_copies()):
                break
            if K_of_s(fam, c_new, prev["s_i"]) > K_MAX:
                break
            chains = find_copy(fam, c, prev, c_new)
            if not chains:
                print(f"  {fam}: no copy found at parent copy {c_new}; stopping", flush=True)
                break
            rec = record(fam, c_new, chains)
            recs.append(rec)
            print(f"  {fam}: copy {c_new}: K_i = {rec['Ki']:.9f}, K_f = {rec['Kf']:.9f}, K_i dK = {rec['Ki'] * rec['dK']:.5f}, "
                  f"s_i = {rec['s_i']:.6f}, s_f = {rec['s_f']:.6f}, chains {rec['n_chains']} (+{len(rec['other_chains'])} other)",
                  flush=True)
            prev, c = rec, c_new
        out[fam] = dict(label=FAM[fam]["label"], q=FAM[fam]["q"], copies=recs, seconds=time.time() - t0)
    json.dump(out, open(WIN, "w"), indent=1)
    print(f"wrote {WIN}")


def validate():
    """Recomputed copies inside the census range against the census islets of the same period and birth."""
    win = json.load(open(WIN))
    cen = [r for r in census() if not r.get("extended")]
    worst = 0.0
    rows = []
    for fam, f in win.items():
        for rec in f["copies"]:
            if rec["Ki"] > 50:
                continue
            match = [r for r in cen if r["q"] == rec["q"] and abs(r["Ki"] - rec["Ki"]) < 1e-5]
            if not match:
                rows.append(dict(family=fam, Ki=rec["Ki"], census=None))
                print(f"  {fam}: K_i = {rec['Ki']:.9f} not in the census (missed by the census grid)")
                continue
            r = match[0]
            d = max(abs(r["Ki"] - rec["Ki"]), abs(r["Kf"] - rec["Kf"]))
            worst = max(worst, d)
            rows.append(dict(family=fam, Ki=rec["Ki"], Kf=rec["Kf"], census_Ki=r["Ki"], census_Kf=r["Kf"], max_diff=d,
                             chains=rec["n_chains"], census_chains=r["n_chains"]))
            print(f"  {fam}: K_i {rec['Ki']:.9f} vs census {r['Ki']:.9f}; K_f {rec['Kf']:.9f} vs {r['Kf']:.9f}; "
                  f"chains {rec['n_chains']} vs census {r['n_chains']}")
    print(f"largest |difference| of K_i, K_f: {worst:.2e}")
    json.dump(dict(rows=rows, max_diff=worst), open(os.path.join(OUT, "p4_families_validate.json"), "w"), indent=1)


# ------------------------------------------------------------------------------------------------ areas
@njit(cache=True)
def _classify(th0, p0, K, max_iter, a0, b0, a1, b1):
    th = th0 % TWO_PI
    p = p0 % TWO_PI
    for _ in range(max_iter):
        p = (p + K * np.sin(th)) % TWO_PI
        th = (th + p) % TWO_PI
        if (th > a0 and th < b0) or (th > a1 and th < b1):
            return False
    return True


@njit(cache=True)
def _bfs(TH0, P0, K, max_iter, a0, b0, a1, b1, par_i, par_j):
    """4-connected component of the leak-regular pixels that contains pixel (n/2, n/2), or else (n/2-1, n/2-1) -- the
    census rule -- grown pixel by pixel; a pixel is classified only when the component reaches it. Pixel (i, j) has
    the initial point (TH0[i], P0[j]). Stops early when a parent pixel joins the component.
    Returns (comp, found, merged, touches)."""
    n = TH0.size
    state = np.zeros((n, n), dtype=np.int8)       # 0 unknown, 1 regular, 2 escaped
    comp = np.zeros((n, n), dtype=np.bool_)
    qi = np.empty(n * n, dtype=np.int32)
    qj = np.empty(n * n, dtype=np.int32)
    si, sj = -1, -1
    for (ci, cj) in ((n // 2, n // 2), (n // 2 - 1, n // 2 - 1)):
        st = state[ci, cj]
        if st == 0:
            st = 1 if _classify(TH0[ci], P0[cj], K, max_iter, a0, b0, a1, b1) else 2
            state[ci, cj] = st
        if st == 1:
            si, sj = ci, cj
            break
    if si < 0:
        return comp, False, False, False
    isparent = np.zeros((n, n), dtype=np.bool_)
    for k in range(par_i.size):
        isparent[par_i[k], par_j[k]] = True
    comp[si, sj] = True
    qi[0] = si
    qj[0] = sj
    head, tail = 0, 1
    touches = False
    if isparent[si, sj]:
        return comp, True, True, False
    while head < tail:
        i = qi[head]
        j = qj[head]
        head += 1
        if i == 0 or i == n - 1 or j == 0 or j == n - 1:
            touches = True
        for d in range(4):
            ii = i + (1 if d == 0 else (-1 if d == 1 else 0))
            jj = j + (1 if d == 2 else (-1 if d == 3 else 0))
            if ii < 0 or ii >= n or jj < 0 or jj >= n or comp[ii, jj]:
                continue
            st = state[ii, jj]
            if st == 0:
                st = 1 if _classify(TH0[ii], P0[jj], K, max_iter, a0, b0, a1, b1) else 2
                state[ii, jj] = st
            if st == 1:
                comp[ii, jj] = True
                if isparent[ii, jj]:
                    return comp, True, True, touches
                qi[tail] = ii
                qj[tail] = jj
                tail += 1
    return comp, True, False, touches


@njit(cache=True)
def _search(TH0, P0, K, max_iter, a0, b0, a1, b1, par_i, par_j):
    """Exact shortcut of the census component test (same pixels, same classification, 4-connectivity).
    No parent pixel in the box: best-first growth towards the nearest box edge, stopped at the first pixel on the edge
    (the census rule then enlarges the box whatever the rest of the component is); a component that does not reach
    the edge is visited completely.
    Parent pixels in the box: best-first growth towards the nearest parent pixel; it stops when a parent pixel joins
    the component (merged) and otherwise ends after visiting the whole component.
    Returns (comp, found, merged, touches); comp is complete unless merged or (no parent in the box and touches)."""
    n = TH0.size
    state = np.zeros((n, n), dtype=np.int8)
    comp = np.zeros((n, n), dtype=np.bool_)
    si, sj = -1, -1
    for (ci, cj) in ((n // 2, n // 2), (n // 2 - 1, n // 2 - 1)):
        st = state[ci, cj]
        if st == 0:
            st = 1 if _classify(TH0[ci], P0[cj], K, max_iter, a0, b0, a1, b1) else 2
            state[ci, cj] = st
        if st == 1:
            si, sj = ci, cj
            break
    if si < 0:
        return comp, False, False, False
    npar = par_i.size
    isparent = np.zeros((n, n), dtype=np.bool_)
    for k in range(npar):
        isparent[par_i[k], par_j[k]] = True
    comp[si, sj] = True
    if isparent[si, sj]:
        return comp, True, True, False
    # binary heap of (priority, i, j); priority = squared distance to the nearest parent pixel (0 when no parent)
    cap = n * n
    hp = np.empty(cap, dtype=np.float64)
    hi = np.empty(cap, dtype=np.int32)
    hj = np.empty(cap, dtype=np.int32)
    size = 0
    hp[0] = 0.0
    hi[0] = si
    hj[0] = sj
    size = 1
    touches = False
    while size > 0:
        i = hi[0]
        j = hj[0]
        size -= 1
        if size > 0:                                  # pop root: move last to root and sift down
            hp[0] = hp[size]
            hi[0] = hi[size]
            hj[0] = hj[size]
            k = 0
            while True:
                l = 2 * k + 1
                if l >= size:
                    break
                r = l + 1
                m = r if (r < size and hp[r] < hp[l]) else l
                if hp[m] < hp[k]:
                    hp[k], hp[m] = hp[m], hp[k]
                    hi[k], hi[m] = hi[m], hi[k]
                    hj[k], hj[m] = hj[m], hj[k]
                    k = m
                else:
                    break
        if i == 0 or i == n - 1 or j == 0 or j == n - 1:
            touches = True
            if npar == 0:
                return comp, True, False, True
        for d in range(4):
            ii = i + (1 if d == 0 else (-1 if d == 1 else 0))
            jj = j + (1 if d == 2 else (-1 if d == 3 else 0))
            if ii < 0 or ii >= n or jj < 0 or jj >= n or comp[ii, jj]:
                continue
            st = state[ii, jj]
            if st == 0:
                st = 1 if _classify(TH0[ii], P0[jj], K, max_iter, a0, b0, a1, b1) else 2
                state[ii, jj] = st
            if st != 1:
                continue
            comp[ii, jj] = True
            if isparent[ii, jj]:
                return comp, True, True, touches
            if npar > 0:
                pr = 1e300
                for k2 in range(npar):
                    dd = (ii - par_i[k2]) ** 2 + (jj - par_j[k2]) ** 2
                    if dd < pr:
                        pr = dd
            else:                                      # no parent in the box: head for the nearest box edge
                pr = float(min(ii, n - 1 - ii, jj, n - 1 - jj))
            k = size                                   # push and sift up
            hp[k] = pr
            hi[k] = ii
            hj[k] = jj
            size += 1
            while k > 0:
                par = (k - 1) // 2
                if hp[k] < hp[par]:
                    hp[k], hp[par] = hp[par], hp[k]
                    hi[k], hi[par] = hi[par], hi[k]
                    hj[k], hj[par] = hj[par], hj[k]
                    k = par
                else:
                    break
    return comp, True, False, touches


def component_search(x, K, parents, h0, n=NGRID, max_iter=MAX_ITER):
    """Same result as component() (see _search), with far fewer leak tests."""
    w = h0
    comp = None
    for _ in range(MAX_DOUBLINGS + 1):
        g = (np.arange(n) + 0.5) / n * 2 * w - w
        TH0 = x[0] + g
        P0 = x[1] + g
        pi_, pj_ = [], []
        for pp in parents:
            d = wrap(pp - x)
            if abs(d[0]) < w and abs(d[1]) < w:
                pi_.append(min(int((d[0] + w) / (2 * w) * n), n - 1))
                pj_.append(min(int((d[1] + w) / (2 * w) * n), n - 1))
        comp, found, merged, touches = _search(TH0, P0, float(K), int(max_iter), LEAKS[0][0], LEAKS[0][1], LEAKS[1][0],
                                               LEAKS[1][1], np.array(pi_, dtype=np.int64), np.array(pj_, dtype=np.int64))
        if not found:
            return dict(a=0.0, w=w, comp=None, merged=False, edge=False)
        if merged:
            return dict(a=float(comp.sum() * (2 * w / n) ** 2), w=w, comp=comp, merged=True, edge=False)
        if not touches:
            return dict(a=float(comp.sum() * (2 * w / n) ** 2), w=w, comp=comp, merged=False, edge=False)
        dpar = min((float(np.abs(wrap(pp - x)).max()) for pp in parents), default=np.inf)
        w = max(2 * w, 1.2 * dpar) if dpar > w else 2 * w
    return dict(a=float(comp.sum() * (2 * w / n) ** 2), w=w, comp=comp, merged=True, edge=True)


def component_bfs(x, K, parents, h0, n=NGRID, max_iter=MAX_ITER):
    """Same result as component() (identical pixel classification and 4-connectivity, same box rule), computed by
    growing the component from the centre instead of classifying the whole grid."""
    w = h0
    comp = None
    for _ in range(MAX_DOUBLINGS + 1):
        g = (np.arange(n) + 0.5) / n * 2 * w - w
        TH0 = x[0] + g
        P0 = x[1] + g
        pi_, pj_ = [], []
        for pp in parents:
            d = wrap(pp - x)
            if abs(d[0]) < w and abs(d[1]) < w:
                pi_.append(min(int((d[0] + w) / (2 * w) * n), n - 1))
                pj_.append(min(int((d[1] + w) / (2 * w) * n), n - 1))
        comp, found, merged, touches = _bfs(TH0, P0, float(K), int(max_iter), LEAKS[0][0], LEAKS[0][1], LEAKS[1][0],
                                            LEAKS[1][1], np.array(pi_, dtype=np.int64), np.array(pj_, dtype=np.int64))
        if not found:
            return dict(a=0.0, w=w, comp=None, merged=False, edge=False)
        if merged:
            return dict(a=float(comp.sum() * (2 * w / n) ** 2), w=w, comp=comp, merged=True, edge=False)
        if not touches:
            return dict(a=float(comp.sum() * (2 * w / n) ** 2), w=w, comp=comp, merged=False, edge=False)
        dpar = min((float(np.abs(wrap(pp - x)).max()) for pp in parents), default=np.inf)
        w = max(2 * w, 1.2 * dpar) if dpar > w else 2 * w
    return dict(a=float(comp.sum() * (2 * w / n) ** 2), w=w, comp=comp, merged=True, edge=True)


def component(x, K, parents, h0, n=NGRID, max_iter=MAX_ITER):
    """Connected leak-regular component around x (census rule: grid centred on x, pixel n/2 or n/2-1), box doubled until
    the component does not touch its edge. merged: a parent orbit point lies in the component."""
    w = h0
    comp = None
    for _ in range(MAX_DOUBLINGS + 1):
        g = (np.arange(n) + 0.5) / n * 2 * w - w
        TH, P = np.meshgrid(x[0] + g, x[1] + g, indexing="ij")
        isl = leak_regular(TH, P, K, max_iter)
        lab, _ = ndimage.label(isl)
        c = lab[n // 2, n // 2] or lab[n // 2 - 1, n // 2 - 1]
        if c == 0:
            return dict(a=0.0, w=w, comp=None, merged=False, edge=False)
        comp = lab == c
        for pp in parents:
            d = wrap(pp - x)
            if abs(d[0]) < w and abs(d[1]) < w:
                i = min(int((d[0] + w) / (2 * w) * n), n - 1)
                k = min(int((d[1] + w) / (2 * w) * n), n - 1)
                if comp[i, k]:
                    return dict(a=float(comp.sum() * (2 * w / n) ** 2), w=w, comp=comp, merged=True, edge=False)
        if not (comp[0, :].any() or comp[-1, :].any() or comp[:, 0].any() or comp[:, -1].any()):
            return dict(a=float(comp.sum() * (2 * w / n) ** 2), w=w, comp=comp, merged=False, edge=False)
        # the component reaches the box edge: double the box, or enlarge it at once to just contain the nearest parent
        # orbit point (1.2 times its distance), so that a merge with the parent island is seen in one more step
        dpar = min((float(np.abs(wrap(pp - x)).max()) for pp in parents), default=np.inf)
        w = max(2 * w, 1.2 * dpar) if dpar > w else 2 * w
    return dict(a=float(comp.sum() * (2 * w / n) ** 2), w=w, comp=comp, merged=True, edge=True)


def area_sample(args):
    """Islet area at K (census area_task with the two changes described in the module docstring)."""
    key, fam, c, K, q, chains = args
    parents = parent_points(fam, c, K)
    pts_list = []
    for m in chains:
        x = orbit_at(m, q, K)
        if x is None:
            continue
        res = find_periodic_orbit(*x, K, q)
        if res is None or np.trace(res[1]) >= 2:
            continue
        P = chain_points(res[0], K, q)
        if any(np.hypot(*wrap(Q - P[0]).T).min() < 1e-6 for Q in pts_list):
            continue
        pts_list.append(P)
    meas = []
    comp_fn = component if os.environ.get("P4_FULL_GRID") else component_search
    for P in pts_list:
        cm = comp_fn(P[0], K, parents, H0 / K)
        meas.append((P[0], cm))

    def inside(k, pt):
        c0, cm = meas[k]
        if cm["comp"] is None:
            return False
        w = cm["w"]
        d = wrap(pt - c0)
        if abs(d[0]) >= w or abs(d[1]) >= w:
            return False
        return bool(cm["comp"][min(int((d[0] + w) / (2 * w) * NGRID), NGRID - 1), min(int((d[1] + w) / (2 * w) * NGRID), NGRID - 1)])

    parent_of = list(range(len(pts_list)))

    def find(i):
        while parent_of[i] != i:
            parent_of[i] = parent_of[parent_of[i]]
            i = parent_of[i]
        return i
    per_chain, merged = [], 0
    for k, P in enumerate(pts_list):
        cm = meas[k][1]
        if cm["merged"]:
            per_chain.append(0.0)
            merged += 1
            continue
        own = max(sum(inside(k, pt) for pt in P), 1)
        per_chain.append(q * cm["a"] / own)
        for j, other in enumerate(pts_list):
            if j != k and not meas[j][1]["merged"] and any(inside(k, pt) for pt in other):
                parent_of[find(j)] = find(k)
    groups = {}
    for k in range(len(pts_list)):
        groups.setdefault(find(k), []).append(per_chain[k])
    total = sum(max(v) for v in groups.values()) if groups else 0.0
    return dict(key=key, K=float(K), A=float(total), n_live=len(pts_list), n_merged=merged,
                widths=[float(m[1]["w"] * K) for m in meas])


def measure():
    win = json.load(open(WIN))
    leak_regular(np.zeros((2, 2)), np.zeros((2, 2)), 10.0, 10)   # compile before forking
    done = {}
    if os.path.exists(PTS):
        for line in open(PTS):
            x = json.loads(line)
            done[(x["key"], round(x["K"], 12))] = x
    workers = int(os.environ.get("WORKERS", 18))

    def key_of(rec):
        return f"{rec['family']}|{rec['Ki']:.9f}"

    def run(tasks, label):
        tasks = [t for t in tasks if (t[0], round(t[3], 12)) not in done]
        print(f"  {label}: {len(tasks)} area evaluations", flush=True)
        t0 = time.time()
        with ProcessPoolExecutor(workers) as ex, open(PTS, "a") as f:
            futs = [ex.submit(area_sample, t) for t in tasks]
            for i, fu in enumerate(as_completed(futs), 1):
                x = fu.result()
                done[(x["key"], round(x["K"], 12))] = x
                f.write(json.dumps(x) + "\n")
                f.flush()
                if i % 200 == 0 or i == len(tasks):
                    print(f"    {i}/{len(tasks)} ({time.time() - t0:.0f} s)", flush=True)

    recs = [rec for f in win.values() for rec in f["copies"]]
    grid = {key_of(r): np.linspace(r["Ki"], r["Kf"], 121)[1:-1] for r in recs}
    run([(key_of(r), r["family"], r["parent_copy"], float(K), r["q"], r["chains"]) for r in recs for K in grid[key_of(r)]],
        "grid")
    refine = {}
    tasks = []
    for r in recs:
        vals = [(K, done[(key_of(r), round(float(K), 12))]["A"]) for K in grid[key_of(r)]]
        kmax = max(vals, key=lambda v: v[1])[0]
        h = (r["Kf"] - r["Ki"]) / 120
        refine[key_of(r)] = [float(K) for K in np.linspace(kmax - h, kmax + h, 17)
                             if r["Ki"] < K < r["Kf"] and min(abs(K - g) for g in grid[key_of(r)]) > 1e-12]
        tasks += [(key_of(r), r["family"], r["parent_copy"], K, r["q"], r["chains"]) for K in refine[key_of(r)]]
    run(tasks, "refine")
    out = []
    for r in recs:
        ks = sorted({round(float(K), 12) for K in grid[key_of(r)]} | {round(K, 12) for K in refine[key_of(r)]})
        pts = [done[(key_of(r), k)] for k in ks]
        Ks = np.array([r["Ki"]] + [p["K"] for p in pts] + [r["Kf"]])
        As = np.array([0.0] + [p["A"] for p in pts] + [0.0])
        sep = [p for p in pts if p["n_live"] > p["n_merged"] and p["A"] > 0]
        rr = dict(r, A_curve=[[float(k), float(a)] for k, a in zip(Ks, As)], maxA=float(As.max()),
                  K_maxA=float(Ks[int(np.argmax(As))]), V=float(np.trapezoid(As, Ks)),
                  n_samples=len(pts), n_samples_merged=sum(1 for p in pts if p["n_merged"] > 0),
                  first_separated_s=(s_of_K(r["family"], r["parent_copy"], sep[0]["K"]) if sep else None),
                  box_halfwidth_times_K=[min(min(p["widths"]) for p in pts if p["widths"]),
                                         max(max(p["widths"]) for p in pts if p["widths"])])
        out.append(rr)
    json.dump(out, open(MEAS, "w"), indent=1)
    print(f"wrote {MEAS} ({len(out)} islets)")


# ------------------------------------------------------------------------------------------------ report
def length_from_area(curve, frac=0.01):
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


def fit(x, y):
    (s, c), cov = np.polyfit(np.log10(x), np.log10(y), 1, cov=True)
    return float(s), float(np.sqrt(cov[0, 0]))


def fitc(K, Y):
    """exponent with the 1/K^2 term (11_error_budget_tables/p4_corrections.py): log10 Y = b log10 K + c + d K^-2"""
    K, Y = np.asarray(K, float), np.asarray(Y, float)
    A = np.c_[np.log10(K), np.ones_like(K), K ** -2.0]
    y = np.log10(Y)
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    r = y - A @ coef
    cov = float(r @ r) / (len(K) - 3) * np.linalg.inv(A.T @ A)
    return float(coef[0]), float(np.sqrt(cov[0, 0]))


def _thin(curve):
    """every second interior sample dropped, the ends and the largest sample kept (as systematics_budget.thin)"""
    c = sorted(curve)
    kp = int(np.argmax([a for _, a in c]))
    return [c[i] for i in range(len(c)) if i in (0, len(c) - 1, kp) or i % 2 == 0]


def report():
    """Exponents (plain and with the 1/K^2 term) of the window, the 1%-area length, max A and V; sampling contribution
    (every second sample dropped for V and the 1%-length, largest sample on either interleaved half-grid for max A); no
    settings contribution (leak-test settings were not varied for these families)."""
    meas = json.load(open(MEAS))
    res = {}
    for fam in FAM:
        rows = sorted([r for r in meas if r["family"] == fam and r["maxA"] > 0], key=lambda r: r["Ki"])
        Ki = np.array([r["Ki"] for r in rows])
        line = dict(label=FAM[fam]["label"], n=len(rows), Ki=Ki.tolist())
        data = {"dK_orbit": [r["dK"] for r in rows], "dK_1pct": [length_from_area(r["A_curve"]) for r in rows],
                "maxA": [r["maxA"] for r in rows], "V": [r["V"] for r in rows]}
        thin = [_thin(r["A_curve"]) for r in rows]
        alt = {"dK_1pct": [length_from_area(c) for c in thin], "V": [float(np.trapezoid([a for _, a in c], [k for k, _ in c])) for c in thin]}
        ev = [max(a for _, a in sorted(r["A_curve"])[1:-1][0::2]) for r in rows]
        od = [max(a for _, a in sorted(r["A_curve"])[1:-1][1::2]) for r in rows]
        for q, Y in data.items():
            for nm, f_ in (("plain", fit), ("corr", fitc)):
                b, se = f_(Ki, Y)
                if q == "maxA":
                    samp = max(abs(f_(Ki, ev)[0] - b), abs(f_(Ki, od)[0] - b))
                elif q in alt:
                    samp = abs(f_(Ki, alt[q])[0] - b)
                else:
                    samp = 0.0
                line[f"{q}_{nm}"] = dict(value=b, stat=se, sampling=float(samp))
        line["KidK"] = [float(r["Ki"] * r["dK"]) for r in rows]
        line["Ki2maxA"] = [float(r["Ki"] ** 2 * r["maxA"]) for r in rows]
        line["Ki3V"] = [float(r["Ki"] ** 3 * r["V"]) for r in rows]
        line["s_i"] = [r["s_i"] for r in rows]
        line["s_f"] = [r["s_f"] for r in rows]
        line["s_maxA"] = [s_of_K(fam, r["parent_copy"], r["K_maxA"]) for r in rows]
        line["first_separated_s"] = [r["first_separated_s"] for r in rows]
        line["n_samples"] = [r["n_samples"] for r in rows]
        line["n_samples_merged"] = [r["n_samples_merged"] for r in rows]
        line["n_chains"] = [r["n_chains"] for r in rows]
        if fam == "acc14":
            line["birth_minus_Keff2"] = [float(r["Ki"] - math.sqrt((2 * math.pi * r["parent_copy"]) ** 2 + 4)) for r in rows]
        res[fam] = line
        print(f"{fam} ({line['label']}), {line['n']} copies, K_i = {Ki.min():.2f}-{Ki.max():.2f}, chains {sorted(set(line['n_chains']))}")
        for q in data:
            a, b = line[f"{q}_plain"], line[f"{q}_corr"]
            print(f"   {q:9s}: plain {a['value']:.4f} +- {a['stat']:.4f} (samp {a['sampling']:.4f});  with 1/K^2 {b['value']:.4f} +- {b['stat']:.4f} (samp {b['sampling']:.4f})")
        print(f"   K_i dK: {np.round(line['KidK'], 4).tolist()}")
        print(f"   K_i^2 max A: {np.round(line['Ki2maxA'], 3).tolist()}")
        print(f"   K_i^3 V: {np.round(line['Ki3V'], 4).tolist()}")
        print(f"   s_i: {np.round(line['s_i'], 5).tolist()}; s_f: {np.round(line['s_f'], 5).tolist()}")
        print(f"   s at max A: {np.round(line['s_maxA'], 3).tolist()}")
        print(f"   merged samples: {line['n_samples_merged']} of {line['n_samples']}; first separated s: "
              f"{np.round([x or 0 for x in line['first_separated_s']], 3).tolist()}")
        if fam == "acc14":
            print(f"   K_i - sqrt((2 pi n)^2 + 4): {np.array(line['birth_minus_Keff2']).round(9).tolist()}")
    json.dump(res, open(REP, "w"), indent=1)
    print(f"wrote {REP}")


def _both(t):
    os.environ["P4_FULL_GRID"] = "1"
    t0 = time.time()
    a = area_sample(t)
    t1 = time.time()
    del os.environ["P4_FULL_GRID"]
    b = area_sample(t)
    return a, b, t1 - t0, time.time() - t1


def bfs_check():
    """component_bfs against the full-grid component() on stored samples of every family (identical areas expected)."""
    win = json.load(open(WIN))
    done = [json.loads(l) for l in open(PTS)] if os.path.exists(PTS) else []
    recs = {f"{r['family']}|{r['Ki']:.9f}": r for f in win.values() for r in f["copies"]}
    rng = np.random.default_rng(5)
    picks = [done[i] for i in rng.choice(len(done), size=min(10, len(done)), replace=False)] if done else []
    tasks = [(x["key"], recs[x["key"]]["family"], recs[x["key"]]["parent_copy"], x["K"], recs[x["key"]]["q"],
              recs[x["key"]]["chains"]) for x in picks]
    for fam in ("acc14", "t2s4"):
        rr = [r for k, r in recs.items() if r["family"] == fam]
        for r in (rr[1], rr[6]):
            for fr in (0.05, 0.3, 0.6):
                tasks.append((f"{fam}|{r['Ki']:.9f}", fam, r["parent_copy"], r["Ki"] + fr * (r["Kf"] - r["Ki"]), r["q"], r["chains"]))
    worst = 0.0
    n_same = 0
    leak_regular(np.zeros((2, 2)), np.zeros((2, 2)), 10.0, 10)
    with ProcessPoolExecutor(int(os.environ.get("WORKERS", 18))) as ex:
        res = list(ex.map(_both, tasks))
    for t, (a, b, ta, tb) in zip(tasks, res):
        same = (a["A"] == b["A"] and a["n_merged"] == b["n_merged"] and a["widths"] == b["widths"])
        n_same += same
        worst = max(worst, abs(a["A"] - b["A"]))
        print(f"  {t[0]} K={t[3]:.6f}: full {a['A']:.6e} (merged {a['n_merged']}, {ta:.1f} s)  bfs {b['A']:.6e} "
              f"(merged {b['n_merged']}, {tb:.1f} s)  {'IDENTICAL' if same else 'DIFFERENT'}", flush=True)
    print(f"bfs_check: {n_same} of {len(tasks)} samples identical; largest |difference| {worst:.3e}")
    json.dump(dict(n=len(tasks), identical=n_same, max_abs_diff=worst), open(os.path.join(OUT, "p4_families_bfs_check.json"), "w"))


if __name__ == "__main__":
    {"kernel_check": kernel_check, "windows": windows, "validate": validate, "measure": measure,
     "report": report, "bfs_check": bfs_check}[sys.argv[1]]()
