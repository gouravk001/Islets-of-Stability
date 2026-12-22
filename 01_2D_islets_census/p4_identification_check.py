"""
Check of the census identification step against its description in the article (Sect. 2.2, SI S1, S6; 2026-11-30).

The article said that a chain's period is "the smallest q that converges to a linearly stable orbit of minimal period q
inside the region". The code that produced detect.json (fast_quadtree.island_chains, final form 2026-11-02 18:46 IST;
the detection ran 18:51-19:16) accepts the smallest q for which Newton's method converges to a linearly stable orbit
inside the region, without a minimal-period test. The minimal-period test (fast_quadtree.is_minimal_period, added
19:18) is applied when the detections are continued in K (continue_orbit / stability_window, used by
islet_census.group), where an orbit whose minimal period is a proper divisor of q stops the continuation at its first
step and the detection is discarded (window_task returns None).

This script measures the consequences from the stored files:
  1. every detection in results/standard_map_2D/detect.json is tested with is_minimal_period; for those that fail, the true
     (minimal) period d, whether islet_census.window_task discards it, and whether it is an orbit of a census islet:
     each member chain of every census islet of period d whose window contains the K of the detection is continued to
     that K (as in islet_census.area_task) and compared with the detected orbit (all d orbit points, 1e-6). A detection
     that matches no member this way is classified with the census's own grouping rules (islet_census.group), applied
     to the window it would have had if identified with period d: same islet if the birth values agree after rounding
     to 5 decimals; within the islet, same chain if the windows agree and the orbits at K_f are closer than 1e-2. It
     is then an orbit of a census chain, a chain of a census islet that the census does not contain (also tested: is
     it the image under S(theta, p) = (-theta, -p) of a census chain?), or an islet the census does not contain;
  2. every islet the census does not contain (one: a stable period-3 orbit detected at K = 13.95): its window
     (stability_window with q = 3, as in the census), its trace, its orbit points and those of its image under
     S(theta, p) = (-theta, -p), the symmetry lines it lies on, and why the census did not find it: the detection is
     repeated at the census K values inside its window (stable_area with min depth 9, max depth 10, 10^3 iterations,
     as in islet_census.detect_task; deterministic, so the same points as the census run), and for every orbit point
     of the two chains the region of the detection grid that contains it, its number of marked pixels (regions with
     fewer than 3 are ignored), the seed (deepest interior pixel) and the result of Newton's method for q = 3 from the
     seed, together with what island_chains returns for these regions.
Method choices: the tolerances are the census ones (is_minimal_period 1e-7, symmetry lines 1e-6); orbit identity 1e-6
(orbits converged to 1e-11). Light, single-threaded NumPy. Runs from any directory.
Output: results/standard_map_2D/p4_identification_check.json
"""
import os, sys  # noqa: E401  -- repository paths, see project_paths.py at the repository root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from project_paths import R2D, R4D  # noqa: E402,F401
import json
import os

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")

import numpy as np  # noqa: E402
from scipy import ndimage  # noqa: E402

from fast_quadtree import (TWO_PI, continue_orbit, find_periodic_orbit, is_minimal_period, island_chains,  # noqa: E402
                           stability_window, stable_area, step, wrap)
from islet_census import MAX_ITER, on_paper_lines, on_symmetry_line, window_task  # noqa: E402

OUT = os.path.join(R2D, "p4_identification_check.json")


def true_period(x, K, q, tol=1e-7):
    for d in range(1, q + 1):
        if q % d:
            continue
        th, p = x
        for _ in range(d):
            th, p = step(th, p, K)
        if np.hypot(wrap(th - x[0]), wrap(p - x[1])) < tol:
            return d
    return q


def orbit_points(x, K, q):
    th, p = x
    out = []
    for _ in range(q):
        out.append(np.array([th, p]) % TWO_PI)
        th, p = step(th, p, K)
    return np.array(out)


def member_orbit_at(m, q, K):
    """Census member chain continued to K (as in islet_census.area_task); None if it does not reach K."""
    h = min(1e-3, 0.02 / K)
    path = continue_orbit(m["x"], m["K"], q, (np.sign(K - m["K"]) or 1.0) * h, K)
    if not path or abs(path[-1][0] - K) > 1.5 * h:
        return None
    res = find_periodic_orbit(*path[-1][1], K, q)
    return None if res is None else res[0]


def regions_at(K, orbit_pts, q, md):
    """Repeat the census detection at K and describe the regions that contain the given orbit points."""
    area, pts, _ = stable_area(K, min_depth=md, max_depth=md + 1, max_iter=MAX_ITER, return_points=True)
    n = 2 ** md
    img = np.zeros((n, n), dtype=bool)
    ij = (np.asarray(pts) / TWO_PI * n).astype(int) % n
    img[ij[:, 0], ij[:, 1]] = True
    big = ndimage.binary_dilation(np.tile(img, (3, 3)), iterations=1)[n:2 * n, n:2 * n]
    lab, nc = ndimage.label(big)
    parent = list(range(nc + 1))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    for a, b in list(zip(lab[0, :], lab[-1, :])) + list(zip(lab[:, 0], lab[:, -1])):
        if a and b:
            parent[find(a)] = find(b)
    lab = np.vectorize(find)(lab) if nc else lab
    depth_map = ndimage.distance_transform_edt(np.tile(lab > 0, (3, 3)))[n:2 * n, n:2 * n]
    stable = find_periodic_orbit(*orbit_pts[0], K, q)
    stable_pts = orbit_points(stable[0], K, q) if stable else np.empty((0, 2))
    rows = []
    for o in orbit_pts:
        i, j = (o / TWO_PI * n).astype(int) % n
        r = int(lab[i, j])
        if r == 0:
            rows.append(dict(point=o.tolist(), region=None, marked_pixels=0, note="pixel not regular on the detection grid"))
            continue
        mask = lab == r
        flat = int(np.argmax(np.where(mask, depth_map, -1)))
        si, sj = divmod(flat, n)
        seed = np.array([(si + 0.5) / n * TWO_PI, (sj + 0.5) / n * TWO_PI])
        res = find_periodic_orbit(seed[0], seed[1], K, q)
        if res is None:
            newton = dict(result="fails")
        else:
            xr = res[0] % TWO_PI
            tr = float(np.trace(res[1]))
            same = bool(len(stable_pts) and min(np.hypot(*wrap(s - xr)) for s in stable_pts) < 1e-6)
            mirror = bool(len(stable_pts) and min(np.hypot(*wrap(-s - xr)) for s in stable_pts) < 1e-6)
            newton = dict(result="stable orbit of the islet" if (same or mirror) and abs(tr) < 2 else
                          ("unstable orbit" if abs(tr) >= 2 else "other stable orbit"), x=xr.tolist(), trace=tr)
        rows.append(dict(point=o.tolist(), region=r, marked_pixels=int(np.count_nonzero(img & mask)),
                         seed=seed.tolist(), seed_distance=float(np.hypot(*wrap(seed - o))), newton_q=newton))
    chains = island_chains(K, pts, n=n, max_iter=MAX_ITER, q_max=12)
    regs = {r["region"] for r in rows if r["region"]}
    ch = [dict(period=c["period"], orbit=c["orbit"], trace=c["trace"]) for c in chains if regs & set(c["regions"])]
    return rows, ch


def main():
    det = json.load(open(os.path.join(R2D, "detect.json")))
    census = [r for r in json.load(open(os.path.join(R2D, "islets.json"))) if not r.get("extended")]
    n_det = sum(len(r["chains"]) for r in det)
    bad = []
    for r in det:
        for c in r["chains"]:
            x = np.array(c["orbit"])
            if is_minimal_period(x, r["K"], c["period"]):
                continue
            K, q = r["K"], c["period"]
            d = true_period(x, K, q)
            dropped = window_task((K, q, c["orbit"])) is None
            pts = orbit_points(x, K, d)
            match = None
            for isl in census:
                if isl["q"] != d or not (isl["Ki"] - 1e-9 <= K <= isl["Kf"] + 1e-9):
                    continue
                for m in isl["members"]:
                    xm = member_orbit_at(m, d, K)
                    if xm is not None and min(np.hypot(*wrap(p_ - xm % TWO_PI)) for p_ in pts) < 1e-6:
                        match = dict(Ki=isl["Ki"], Kf=isl["Kf"], q=isl["q"])
                        break
                if match:
                    break
            bad.append(dict(K=K, assigned_q=q, minimal_period=d, discarded_by_grouping=dropped, census_islet=match,
                            orbit=c["orbit"], trace_assigned=c["trace"]))
            print(f"K={K:6.2f} assigned q={q:2d} minimal period {d:2d} | discarded at grouping: {dropped} | "
                  f"orbit of census islet: {match}", flush=True)

    # detections that are not orbits of a census chain: apply the census's own grouping rules (islet_census.group) to
    # the window they would have had if identified with their minimal period d -- same islet if the birth values agree
    # after rounding to 5 decimals; within an islet, same chain if the windows agree (5 decimals) and the orbits at K_f
    # are closer than 1e-2 (first point of one chain against the d points of the other)
    member_windows = {}
    for b in bad:
        if b["census_islet"] is not None:
            b["status"] = "orbit of a census chain"
            continue
        K, d = b["K"], b["minimal_period"]
        res = find_periodic_orbit(*b["orbit"], K, d)
        Ki, Kf, xi, xf = stability_window(res[0], K, d, dK0=min(1e-3, 0.02 / K))
        b["window"] = dict(Ki=Ki, Kf=Kf)
        same_islet = [isl for isl in census if isl["q"] == d and any(round(m["Ki"], 5) == round(Ki, 5) for m in isl["members"])]
        b["status"] = "islet not in the census"
        if same_islet:
            isl = same_islet[0]
            b["census_islet"] = dict(Ki=isl["Ki"], Kf=isl["Kf"], q=isl["q"], n_chains=isl["n_chains"])
            ptsf = orbit_points(np.array(xf), Kf, d)
            same_chain, s_image = False, False
            for m in isl["members"]:
                key = (d, tuple(m["x"]), m["K"])
                if key not in member_windows:
                    member_windows[key] = stability_window(np.array(m["x"]), m["K"], d, dK0=min(1e-3, 0.02 / m["K"]))
                mKi, mKf, mxi, mxf = member_windows[key]
                if round(mKf, 5) != round(Kf, 5):
                    continue
                mpts = orbit_points(np.array(mxf), mKf, d)
                if min(np.hypot(*wrap(mp - ptsf[0])) for mp in mpts) < 1e-2:
                    same_chain = True
                if min(np.hypot(*wrap(mp + ptsf[0])) for mp in mpts) < 1e-6:
                    s_image = True
            b["status"] = "orbit of a census chain" if same_chain else "chain of a census islet, not in the census"
            b["S_image_of_a_census_chain"] = s_image
        print(f"K={K:6.2f} (minimal period {d}): window {Ki:.6f}-{Kf:.6f} -> {b['status']}"
              + (f", S-image of a census chain: {b.get('S_image_of_a_census_chain')}" if same_islet else ""), flush=True)

    missed = [b for b in bad if b["status"] == "islet not in the census"]
    report = []
    for b in missed:
        K, d = b["K"], b["minimal_period"]
        res = find_periodic_orbit(*b["orbit"], K, d)
        Ki, Kf, xi, xf = stability_window(res[0], K, d, dK0=min(1e-3, 0.02 / K))
        pts = orbit_points(res[0], K, d)
        mirror = (-pts) % TWO_PI
        on_p0 = float(min(abs(wrap(p_[1])) for p_ in pts))
        diag = {}
        Ks_in = [k for k in np.round(np.arange(7.0, 50.0 + 1e-9, 0.01), 6) if Ki <= k <= Kf]
        for k in Ks_in:
            # the orbit at k, followed from the detection by continuation (no jumps in K)
            h = min(1e-3, 0.02 / K)
            path = continue_orbit(res[0], K, d, (np.sign(k - K) or 1.0) * h, float(k))
            rp = find_periodic_orbit(*(path[-1][1] if path else res[0]), float(k), d)
            opts = orbit_points(rp[0], float(k), d)
            rows, ch = regions_at(float(k), np.vstack([opts, (-opts) % TWO_PI]), d, 9 if k < 25 else 10)
            diag[f"{k:.2f}"] = dict(trace=float(np.trace(rp[1])), regions=rows, island_chains=ch)
            print(f"  K={k:.2f}: trace {np.trace(rp[1]):.3f}; marked pixels per orbit point "
                  f"{[r_['marked_pixels'] for r_ in rows]}; Newton q={d} from the seeds: "
                  f"{[r_.get('newton_q', {}).get('result') for r_ in rows]}; island_chains: "
                  f"{[(c_['period'], np.round(c_['orbit'], 4).tolist() if c_['orbit'] else None) for c_ in ch]}", flush=True)
        report.append(dict(K_detected=K, period=d, Ki=Ki, Kf=Kf, dK=Kf - Ki, trace_at_detection=float(np.trace(res[1])),
                           orbit_points=pts.tolist(), mirror_orbit_points=mirror.tolist(),
                           min_abs_p_of_orbit_points=on_p0,
                           on_symmetry_line=bool(on_symmetry_line(res[0], K, d)),
                           on_scanned_lines=bool(on_paper_lines(res[0], K, d)),
                           census_K_values_in_window=[float(k) for k in Ks_in], detection=diag))
        print(f"missed islet: period {d}, K_i = {Ki:.6f}, K_f = {Kf:.6f}, dK = {Kf - Ki:.6f}; |p| of nearest orbit point "
              f"{on_p0:.1e}; on theta = 0, pi or p = 2 theta: {on_symmetry_line(res[0], K, d)}; on the scanned lines: "
              f"{on_paper_lines(res[0], K, d)}", flush=True)

    out = dict(script="Phase1/p4_identification_check.py", detections=n_det, non_minimal=len(bad),
               non_minimal_discarded_by_grouping=sum(b["discarded_by_grouping"] for b in bad),
               non_minimal_orbits_of_census_chains=sum(b["status"] == "orbit of a census chain" for b in bad),
               non_minimal_chains_missing_from_census_islets=sum(b["status"] == "chain of a census islet, not in the census" for b in bad),
               non_minimal_chains_missing_S_images=sum(bool(b.get("S_image_of_a_census_chain")) for b in bad),
               non_minimal_islets_not_in_census=sum(b["status"] == "islet not in the census" for b in bad),
               non_minimal_by_assigned_q={str(q): sum(b["assigned_q"] == q for b in bad) for q in sorted({b["assigned_q"] for b in bad})},
               non_minimal_rows=bad, missed_islets=report)
    with open(OUT, "w") as f:
        json.dump(out, f, indent=1)
    print(f"{n_det} detections; {len(bad)} with an orbit of non-minimal period, {out['non_minimal_discarded_by_grouping']} "
          f"discarded at grouping: {out['non_minimal_orbits_of_census_chains']} orbits of census chains, "
          f"{out['non_minimal_chains_missing_from_census_islets']} chains of census islets missing from the census "
          f"({out['non_minimal_chains_missing_S_images']} of them S-images of census chains), "
          f"{out['non_minimal_islets_not_in_census']} islets not in the census; wrote {OUT}")


if __name__ == "__main__":
    main()
