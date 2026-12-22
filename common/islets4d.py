"""
Tools for the corrected Phase 3: islets of the 4D coupled standard map (Froeschle map)

    p1' = p1 + K sin t1 + eps sin(t1 - t2),   t1' = t1 + p1'
    p2' = p2 + K sin t2 - eps sin(t1 - t2),   t2' = t2 + p2'      (all mod 2pi)

The diagonal t1 = t2, p1 = p2 is invariant (the coupling vanishes on it), so every periodic orbit x_t of the
2D standard map gives a synchronized 4D periodic orbit (x_t, x_t). Its linearization splits exactly into a
symmetric block (the 2D standard-map Jacobian, a = K cos t) and an antisymmetric block (a = K cos t + 2 eps).
The 4D islet around it exists while both blocks are elliptic (|trace| < 2).

Islet hypervolume (analogue of the paper's area): q x the 4D volume of initial conditions near (x_0, x_0)
whose orbits never leave the sequence of boxes around (x_t, x_t) during T iterations - the paper's leak idea,
with "leaving the island's neighbourhood" as the leak. Boxes are BOX_FACTOR x the extent of the 2D island
(connected component, paper's leak test) at each orbit point. Volumes are Monte Carlo estimates.
"""
import os, sys  # noqa: E401  -- repository paths, see project_paths.py at the repository root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from project_paths import R2D, R4D  # noqa: E402,F401
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
from fast_quadtree import TWO_PI, continue_orbit, find_periodic_orbit, island_area_at, step, wrap  # noqa: E402

BOX_FACTOR = 1.3


_CENTRAL_FILE = os.path.join(R4D, "type1_central.json")
_central_cache = None


def _true_window_end(m, q):
    """End of the stability window of the chain through member m, by continuation and bisection (to 1e-9),
    ignoring the stored K_f (which, for copies located by continuation, may include bridging)."""
    from fast_quadtree import stability_window
    try:
        return float(stability_window(np.array(m["x"], dtype=float), m["K"], q, dK0=min(1e-3, 0.02 / m["K"]))[1])
    except (IndexError, ValueError):
        return float("inf")


def central_member(r):
    """The islet's central chain: born at K_i; for type I the chain whose own stability window ends at the odd
    multiple of pi (the symmetric chain through (pi/2, 0) at that point: the paper's / Phase 1's main window),
    otherwise the longest-lived chain born at K_i."""
    global _central_cache
    born = [m for m in r["members"] if abs(m["Ki"] - r["Ki"]) < 1e-3] or r["members"]
    if r["q"] == 4:
        end = (2 * np.floor((r["Ki"] / np.pi - 1) / 2) + 3) * np.pi
        if _central_cache is None:
            _central_cache = json.load(open(_CENTRAL_FILE)) if os.path.exists(_CENTRAL_FILE) else {}
        key = f"{r['Ki']:.6f}"
        e = _central_cache.get(key)
        stale = e is not None and (e["index"] >= len(born) or born[e["index"]]["x"] != e["x"]
                                   or born[e["index"]]["K"] != e["K"])
        if e is None or stale:
            kf = [_true_window_end(m, 4) for m in born]
            j = int(np.argmin([abs(k - end) for k in kf]))
            _central_cache[key] = dict(index=j, Kf_true=kf[j], end=float(end), x=born[j]["x"], K=born[j]["K"],
                                       all_Kf_true=kf)
            os.makedirs(os.path.dirname(_CENTRAL_FILE), exist_ok=True)
            with open(_CENTRAL_FILE, "w") as f:
                json.dump(_central_cache, f, indent=1)
        return born[_central_cache[key]["index"]]
    # ties in K_f (a chain and the post-pitchfork orbit that continues it share the window): prefer the member
    # stored beyond the pitchfork (larger K), whose continuation covers the whole window
    return max(born, key=lambda m: (round(m["Kf"], 7), m["K"]))


def orbit_path(m, q):
    """Continue the central 2D orbit over its whole existence; list of (K, x, trace) sorted in K."""
    h = min(1e-3, 0.02 / m["K"])
    fwd = continue_orbit(m["x"], m["K"], q, h, m["K"] + 4.0)
    bwd = continue_orbit(m["x"], m["K"], q, -h, m["K"] - 4.0)
    return sorted(bwd[1:] + fwd, key=lambda r: r[0])


def orbit_at(path, K, q):
    """Synchronized orbit point x_0 at K, by Newton from the nearest continued point."""
    Ks = np.array([r[0] for r in path])
    i = int(np.argmin(np.abs(Ks - K)))
    res = find_periodic_orbit(*path[i][1], K, q)
    if res is None or np.hypot(*wrap(res[0] - path[i][1])) > 0.2:
        return None
    return res[0]


def orbit_points(x, K, q):
    th, p = x
    pts = []
    for _ in range(q):
        pts.append(np.array([th, p]) % TWO_PI)
        th, p = step(th, p, K)
    return np.array(pts)


def block_traces(x, K, q, eps):
    """Traces of the symmetric and antisymmetric monodromy blocks of the synchronized orbit."""
    th, p = x
    Ms, Ma = np.eye(2), np.eye(2)
    for _ in range(q):
        a = K * np.cos(th)
        Ms = np.array([[1 + a, 1.0], [a, 1.0]]) @ Ms
        b = a + 2 * eps
        Ma = np.array([[1 + b, 1.0], [b, 1.0]]) @ Ma
        th, p = step(th, p, K)
    return np.trace(Ms), np.trace(Ma)


def window_4d(path, q, eps, tol=1e-9):
    """[K_i, K_f]: first and last K at which both blocks are elliptic (edges refined by bisection),
    and the fraction of [K_i, K_f] where they are not (interior gaps)."""
    ok = []
    for K, x, _ in path:
        ts, ta = block_traces(x, K, q, eps)
        ok.append(abs(ts) < 2 and abs(ta) < 2)
    ok = np.array(ok)
    if not ok.any():
        return None
    i0, i1 = np.nonzero(ok)[0][[0, -1]]

    def stable(K, xs):
        res = find_periodic_orbit(*xs, K, q)
        if res is None or np.hypot(*wrap(res[0] - xs)) > 0.2:
            return None
        ts, ta = block_traces(res[0], K, q, eps)
        return res[0] if abs(ts) < 2 and abs(ta) < 2 else None

    def refine(k_in, x_in, k_out):
        while abs(k_out - k_in) > tol:
            km = 0.5 * (k_in + k_out)
            xs = stable(km, x_in)
            if xs is not None:
                k_in, x_in = km, xs
            else:
                k_out = km
        return k_in
    def outward(i, sgn):
        """Last stable (K, x) and first K beyond it, stepping past the end of the path if necessary (the
        continuation stops one step before the orbit turns unstable, so the edge may lie beyond the path)."""
        j = i + sgn
        if 0 <= j < len(path):
            return path[i][0], path[i][1], path[j][0]
        h = abs(path[1][0] - path[0][0]) if len(path) > 1 else 1e-4
        k_in, x_in = path[i][0], path[i][1]
        for _ in range(50):
            xs = stable(k_in + sgn * h, x_in)
            if xs is None:
                break
            k_in, x_in = k_in + sgn * h, xs
        return k_in, x_in, k_in + sgn * h
    Ki = refine(*outward(i0, -1))
    Kf = refine(*outward(i1, +1))
    gap = 1.0 - ok[i0:i1 + 1].mean()
    return dict(Ki=float(Ki), Kf=float(Kf), gap=float(gap))


def island_boxes(x, K, q, n_grid=400, max_iter=10000):
    """Boxes around each orbit point: BOX_FACTOR x the extent of the 2D island (connected component of the
    paper's leak test) at that point. Returns (centres (q,2), half-widths (q,2), component areas) or None."""
    pts = orbit_points(x, K, q)
    halfw, areas = [], []
    for t in range(q):
        a, w, mask = island_area_at(pts[t], K, 4.0 / K, n=n_grid, max_iter=max_iter, return_mask=True)
        if mask is None or a == 0:
            return None
        g = (np.arange(n_grid) + 0.5) / n_grid * 2 * w - w
        ii, jj = np.nonzero(mask)
        ext = np.array([np.abs(g[ii]).max(), np.abs(g[jj]).max()]) + 2 * w / n_grid
        halfw.append(BOX_FACTOR * ext)
        areas.append(a)
    return pts, np.array(halfw), areas


def _inside(th, p, c, w):
    return (np.abs(wrap(th - c[0])) < w[0]) & (np.abs(wrap(p - c[1])) < w[1])


def nearest_mask(th, p, own, others, scale):
    """True where (th, p) is closer to the orbit point `own` than to every point in `others` (distances on the
    torus, each coordinate divided by `scale`). Used so that a regular point near two touching islands of
    different chains is counted for one of them only (nearest-centre rule)."""
    if others is None or len(others) == 0:
        return np.ones(np.shape(th), dtype=bool)
    d_own = (wrap(th - own[0]) / scale[0]) ** 2 + (wrap(p - own[1]) / scale[1]) ** 2
    d_oth = np.min([(wrap(th - o[0]) / scale[0]) ** 2 + (wrap(p - o[1]) / scale[1]) ** 2 for o in others], axis=0)
    return d_own <= d_oth


class _Centroid:
    """Running sum of a set of orbits' positions relative to the orbit point c0, sampled at t = 0, q, 2q, ...
    A regular orbit near an elliptic point circles it, so the centroid of its phase-0 samples lies inside its
    own island. Where the islands of two chains touch and the leak-test component around c0 contains both,
    this assigns every survivor to exactly one island (no double counting, no cut through an island)."""

    def __init__(self, c0, th, p):
        self.c0 = np.asarray(c0, dtype=float)
        self.s_th = wrap(th - self.c0[0])
        self.s_p = wrap(p - self.c0[1])
        self.n = 1

    def keep(self, mask):
        if not mask.all():
            self.s_th, self.s_p = self.s_th[mask], self.s_p[mask]

    def add(self, th, p):
        self.s_th += wrap(th - self.c0[0])
        self.s_p += wrap(p - self.c0[1])
        self.n += 1

    def assigned(self, others, scale):
        return nearest_mask(self.c0[0] + self.s_th / self.n, self.c0[1] + self.s_p / self.n, self.c0, others, scale)


def box_area_2d(centres, halfw, K, q, T=10000, n=400, others=None):
    """2D area of the points of box 0 whose standard-map orbit stays in the box sequence for T steps.
    At eps = 0 the 4D volume factorizes: V4 = q * box_area_2d**2. With `others` (orbit points of the islet's
    other islands), a survivor counts only if the centroid of its orbit sampled every q steps is nearer to this
    chain's point than to any other island's point (see _Centroid)."""
    g0 = (np.arange(n) + 0.5) / n * 2 - 1
    U, W = np.meshgrid(g0, g0, indexing="ij")
    th = (centres[0, 0] + U.ravel() * halfw[0, 0]) % TWO_PI
    p = (centres[0, 1] + W.ravel() * halfw[0, 1]) % TWO_PI
    use = others is not None and len(others) > 0
    acc = _Centroid(centres[0], th, p) if use else None
    for s in range(1, T + 1):
        p = (p + K * np.sin(th)) % TWO_PI
        th = (th + p) % TWO_PI
        k = s % q
        keep = _inside(th, p, centres[k], halfw[k])
        th, p = th[keep], p[keep]
        if use:
            acc.keep(keep)
            if k == 0:
                acc.add(th, p)
        if th.size == 0:
            break
    n_in = acc.assigned(others, halfw[0]).sum() if use and th.size else th.size
    return n_in / n ** 2 * (4 * halfw[0, 0] * halfw[0, 1])


def escape_volume_4d(centres, halfw, K, q, eps, N=100000, T=10000, seed=0, return_survivors=False, others=None):
    """
    Monte Carlo 4D islet hypervolume: q x vol(box_0 x box_0) x fraction of N uniform points whose orbit
    stays in the box sequence (both subsystems) for T steps. Returns dict with V, its standard error and
    the fraction of survivors that started in the outer 5% shell of the box (should be ~0 if the box
    really encloses the island). With `others` (orbit points of the islet's other islands), a survivor counts
    only if, for both subsystems, the centroid of its orbit sampled every q steps is nearer to this chain's
    point than to any other island's point (see _Centroid).
    """
    rng = np.random.default_rng(seed)
    u = rng.uniform(-1, 1, (N, 4))
    c, w = centres[0], halfw[0]
    t1 = (c[0] + u[:, 0] * w[0]) % TWO_PI
    p1 = (c[1] + u[:, 1] * w[1]) % TWO_PI
    t2 = (c[0] + u[:, 2] * w[0]) % TWO_PI
    p2 = (c[1] + u[:, 3] * w[1]) % TWO_PI
    idx = np.arange(N)
    use = others is not None and len(others) > 0
    if use:
        a1, a2 = _Centroid(c, t1, p1), _Centroid(c, t2, p2)
    for s in range(1, T + 1):
        cp = eps * np.sin(t1 - t2)
        p1 = (p1 + K * np.sin(t1) + cp) % TWO_PI
        p2 = (p2 + K * np.sin(t2) - cp) % TWO_PI
        t1 = (t1 + p1) % TWO_PI
        t2 = (t2 + p2) % TWO_PI
        k = s % q
        keep = _inside(t1, p1, centres[k], halfw[k]) & _inside(t2, p2, centres[k], halfw[k])
        if not keep.all():
            idx, t1, p1, t2, p2 = idx[keep], t1[keep], p1[keep], t2[keep], p2[keep]
            if use:
                a1.keep(keep)
                a2.keep(keep)
        if use and k == 0:
            a1.add(t1, p1)
            a2.add(t2, p2)
        if idx.size == 0:
            break
    if use and idx.size:
        idx = idx[a1.assigned(others, w) & a2.assigned(others, w)]
    f = idx.size / N
    box_vol = (4 * w[0] * w[1]) ** 2
    edge = float((np.abs(u[idx]) > 0.95).any(axis=1).mean()) if idx.size else 0.0
    out = dict(V=q * f * box_vol, err=q * box_vol * np.sqrt(f * (1 - f) / N), frac=f, edge=edge)
    if return_survivors:
        out["survivors"] = idx
        out["initial"] = u
    return out
