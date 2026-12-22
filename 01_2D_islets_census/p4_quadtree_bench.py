"""
Leak-test cost of the census quadtree against a recursive quadtree (SI, Sect. S1, "Classifier and search (2D)").

The SI states: "In tests with minimum depth 7 and maximum depth 9 (at K = 12.75 and 30) it needed 53--60 times fewer
leak-test evaluations than a recursive implementation that evaluates the four corners of every cell separately and
refines wherever the corner labels (regular, L1, L2) differ; with the same regular-against-escaped criterion, the
recursive implementation needs only about 5 times more evaluations, so most of the saving comes from not refining
between the two exit basins."
These numbers were computed on 2026-11-17 (scratchpad script qt_test.py: 53.0 and 60.1) and checked on 2026-11-27
(scratchpad script qt_bench.py: 53.1 / 60.2 and 5.2 / 5.2). Both scripts were lost with the scratchpad and no result
file was stored, so this script regenerates the comparison and stores it (RESULTS_REGISTRY.md, B9 item Q).

Implementations compared, all with the census leak test (leaks L1 = (0.1 pi, 0.3 pi), L2 = (1.7 pi, 1.9 pi) in theta,
10^3 iterations, regular = never enters a leak):
  breadth-first        fast_quadtree.stable_area, the census detector. Corners live on an integer dyadic grid and every
                       grid point is classified once (neighbouring cells share corners); a cell is split while its
                       corners disagree on regular against escaped, or while it is above min_depth.
                       Count = its n_eval (distinct points classified).
  recursive, 3 labels  quadtree_map.adaptive_refine, the project's first (recursive) implementation, used for the early
                       demo figures. The four corners of every visited cell are classified anew (4 evaluations per
                       cell) with the labels regular / L1 / L2, and a cell is split wherever they differ, or while it is
                       above min_depth. Count = stats["n_evals"].
  recursive, 2 labels  the same recursion, with the same cell geometry (midpoints by bisection, as in adaptive_refine)
                       and the same 4 evaluations per cell, but a cell is split only where its corners differ on regular
                       against escaped, i.e. the census criterion. quadtree_map has no such option, so it is written
                       here; it separates the saving due to shared corners (breadth-first vs this) from the saving due to
                       not refining between the two exit basins (this vs 3 labels).
Also recorded: the regular points of the uniform depth-9 grid that the breadth-first quadtree did not classify, i.e. the
limitation stated in S1 ("islets that fall between the points of the minimum-depth grid can be missed").

Method choices: min depth 7, max depth 9, K = 12.75 and 30 and 10^3 iterations are the settings quoted in the SI (the
census itself uses depths 9-10 for K < 25 and 10-11 above; the smaller depths keep the pure-Python recursion to
seconds). The ratio is a count of leak tests, not of time; wall times are stored only for information. The uniform
grid uses the same coordinates as stable_area (k * 2 pi / 2^9), so its points are the same floating-point numbers.
Light, single-threaded NumPy (no Numba). Runs from any directory.
Output: results/standard_map_2D/p4_quadtree_bench.json
"""
import os, sys  # noqa: E401  -- repository paths, see project_paths.py at the repository root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from project_paths import R2D, R4D  # noqa: E402,F401
import json
import os
import time

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")

import numpy as np  # noqa: E402

from fast_quadtree import TWO_PI, classify_leak, stable_area  # noqa: E402
from quadtree_map import QuadCell, adaptive_refine, classify_points, islet_area  # noqa: E402

MIN_DEPTH, MAX_DEPTH, MAX_ITER = 7, 9, 1000
K_VALUES = (12.75, 30.0)
OUT = os.path.join(R2D, "p4_quadtree_bench.json")


def recursive_two_labels(K, min_depth, max_depth, max_iter):
    """adaptive_refine with the census criterion (regular vs escaped): same recursion, same cell geometry,
    4 corner evaluations per visited cell. Returns n_evals."""
    stats = {"n_evals": 0}

    def recurse(cell, depth):
        th = np.array([cell.theta_lo, cell.theta_hi, cell.theta_lo, cell.theta_hi])
        pp = np.array([cell.p_lo, cell.p_lo, cell.p_hi, cell.p_hi])
        regular = classify_points(th, pp, K, max_iter) == 0
        stats["n_evals"] += 4
        uniform = bool(np.all(regular == regular[0]))
        if (uniform and depth >= min_depth) or depth >= max_depth:
            return
        th_mid = 0.5 * (cell.theta_lo + cell.theta_hi)
        p_mid = 0.5 * (cell.p_lo + cell.p_hi)
        for c in (QuadCell(cell.theta_lo, th_mid, cell.p_lo, p_mid), QuadCell(th_mid, cell.theta_hi, cell.p_lo, p_mid),
                  QuadCell(cell.theta_lo, th_mid, p_mid, cell.p_hi), QuadCell(th_mid, cell.theta_hi, p_mid, cell.p_hi)):
            recurse(c, depth + 1)

    recurse(QuadCell(0.0, TWO_PI, 0.0, TWO_PI), 0)
    return stats["n_evals"]


def run(K):
    M = 2 ** MAX_DEPTH
    h = TWO_PI / M
    t0 = time.time()
    area_bf, pts_bf, n_bf = stable_area(K, min_depth=MIN_DEPTH, max_depth=MAX_DEPTH, max_iter=MAX_ITER, return_points=True)
    t_bf = time.time() - t0
    t0 = time.time()
    root, st3 = adaptive_refine((0.0, TWO_PI), (0.0, TWO_PI), K, max_depth=MAX_DEPTH, min_depth=MIN_DEPTH, max_iter=MAX_ITER)
    t_3 = time.time() - t0
    t0 = time.time()
    n_2 = recursive_two_labels(K, MIN_DEPTH, MAX_DEPTH, MAX_ITER)
    t_2 = time.time() - t0
    # uniform depth-9 grid, same coordinates as stable_area
    k = np.arange(M + 1)
    TH, P = np.meshgrid(k * h, k * h, indexing="ij")
    uni = classify_leak(TH.ravel(), P.ravel(), K, MAX_ITER).reshape(M + 1, M + 1)
    isl_u = {(int(i), int(j)) for i, j in zip(*np.nonzero(uni))}
    isl_bf = {(int(round(a / h)), int(round(b / h))) for a, b in pts_bf}
    res = dict(
        K=K,
        breadth_first=dict(n_eval=int(n_bf), area=float(area_bf), regular_points=len(isl_bf), time_s=round(t_bf, 2)),
        recursive_3label=dict(n_evals=int(st3["n_evals"]), leaves=int(st3["n_leaves"]), area=float(islet_area(root)),
                              time_s=round(t_3, 2)),
        recursive_2label=dict(n_evals=int(n_2), time_s=round(t_2, 2)),
        ratio_3label=st3["n_evals"] / n_bf,
        ratio_2label=n_2 / n_bf,
        ratio_3label_over_2label=st3["n_evals"] / n_2,
        uniform_depth9=dict(points=int((M + 1) ** 2), regular_points=len(isl_u),
                            breadth_first_points_regular_on_uniform=bool(isl_bf <= isl_u),
                            regular_points_not_classified_by_breadth_first=len(isl_u - isl_bf)),
    )
    print(f"K={K} depth {MIN_DEPTH}-{MAX_DEPTH}: breadth-first {n_bf} evaluations ({t_bf:.1f}s); "
          f"recursive 3 labels {st3['n_evals']} (x{res['ratio_3label']:.1f}, {t_3:.1f}s); "
          f"recursive 2 labels {n_2} (x{res['ratio_2label']:.1f}, {t_2:.1f}s); "
          f"uniform depth-9 grid: {len(isl_u)} regular points, {len(isl_u - isl_bf)} not classified by the breadth-first "
          f"quadtree; its regular points all regular on the grid: {isl_bf <= isl_u}", flush=True)
    return res


if __name__ == "__main__":
    runs = [run(K) for K in K_VALUES]
    out = dict(
        script="Phase1/p4_quadtree_bench.py",
        settings=dict(min_depth=MIN_DEPTH, max_depth=MAX_DEPTH, max_iter=MAX_ITER, K=list(K_VALUES)),
        runs=runs,
        summary=dict(ratio_3label=[min(r["ratio_3label"] for r in runs), max(r["ratio_3label"] for r in runs)],
                     ratio_2label=[min(r["ratio_2label"] for r in runs), max(r["ratio_2label"] for r in runs)],
                     ratio_3label_over_2label=[min(r["ratio_3label_over_2label"] for r in runs),
                                               max(r["ratio_3label_over_2label"] for r in runs)]),
        earlier_runs="2026-11-17 scratchpad qt_test.py: breadth-first 16989 / 16681 vs adaptive_refine 900324 / 1003236 "
                     "(x53.0 / x60.1) at K = 12.75 / 30; 2026-11-27 scratchpad qt_bench.py (recursion replayed on a "
                     "precomputed grid): x53.1 / x60.2 with 3 labels, x5.2 / x5.2 with 2 labels",
    )
    with open(OUT, "w") as f:
        json.dump(out, f, indent=1)
    print("wrote", OUT)
