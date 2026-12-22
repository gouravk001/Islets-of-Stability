"""
Fast symmetry-free islet search for the standard map.

- classify_leak: the paper's leak classifier (L1 = [0.1pi, 0.3pi] x [0, 2pi], L2 = [1.7pi, 1.9pi] x [0, 2pi]),
  vectorised with the active set compacted every step, so chaotic orbits that leave early stop costing time.
- stable_area: breadth-first quadtree over the full torus. Points live on an integer dyadic grid and every
  corner is classified once (neighbouring cells share corners). A cell is split while its corners disagree
  (or below min_depth); cells still mixed at max_depth count by their fraction of island corners.
  Returns the island area and the island corner points (for locating the periodic orbits inside).
- find_periodic_orbit / orbit_period: Newton iteration on M^q(x) = x (mod 2pi) to identify the period of the
  orbit at the centre of an islet, which is how the paper classifies islets (type I: period 4, type II: period 2).
"""
import os, sys  # noqa: E401  -- repository paths, see project_paths.py at the repository root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from project_paths import R2D, R4D  # noqa: E402,F401
import itertools
import numpy as np

TWO_PI = 2 * np.pi
LEAKS = ((0.1 * np.pi, 0.3 * np.pi), (1.7 * np.pi, 1.9 * np.pi))


def classify_leak(theta, p, K, max_iter=1000):
    """True where the orbit never enters a leak within max_iter steps (island), as in the paper."""
    theta = np.asarray(theta, dtype=float) % TWO_PI
    p = np.asarray(p, dtype=float) % TWO_PI
    island = np.ones(theta.shape, dtype=bool)
    idx = np.arange(theta.size)
    th, pp = theta.ravel().copy(), p.ravel().copy()
    for _ in range(max_iter):
        if idx.size == 0:
            break
        pp = (pp + K * np.sin(th)) % TWO_PI
        th = (th + pp) % TWO_PI
        out = ((th > LEAKS[0][0]) & (th < LEAKS[0][1])) | ((th > LEAKS[1][0]) & (th < LEAKS[1][1]))
        if out.any():
            island.ravel()[idx[out]] = False
            keep = ~out
            idx, th, pp = idx[keep], th[keep], pp[keep]
    return island


def stable_area(K, min_depth=8, max_depth=11, max_iter=1000, bounds=((0.0, TWO_PI), (0.0, TWO_PI)),
                return_points=False):
    """Island area in the (theta, p) box, by adaptive breadth-first quadtree refinement."""
    D = max_depth
    M = 2 ** D
    base = M + 1
    lo = np.array([bounds[0][0], bounds[1][0]])
    h = np.array([(bounds[0][1] - bounds[0][0]) / M, (bounds[1][1] - bounds[1][0]) / M])
    cell_area = h[0] * h[1]
    bits = np.array(list(itertools.product([0, 1], repeat=2)), dtype=np.int64)

    cells = np.zeros((1, 2), dtype=np.int64)
    done_keys = np.empty(0, dtype=np.int64)
    done_vals = np.empty(0, dtype=bool)
    area = 0.0
    n_eval = 0
    for depth in range(D + 1):
        side = 2 ** (D - depth)
        corners = cells[:, None, :] + bits[None, :, :] * side
        keys = corners[..., 0] * base + corners[..., 1]
        uniq = np.unique(keys)
        if done_keys.size:
            pos = np.minimum(np.searchsorted(done_keys, uniq), done_keys.size - 1)
            new = uniq[done_keys[pos] != uniq]
        else:
            new = uniq
        if new.size:
            x = lo + np.stack([new // base, new % base], axis=1) * h
            vals = classify_leak(x[:, 0], x[:, 1], K, max_iter)
            n_eval += new.size
            done_keys = np.concatenate([done_keys, new])
            done_vals = np.concatenate([done_vals, vals])
            order = np.argsort(done_keys)
            done_keys, done_vals = done_keys[order], done_vals[order]
        st = done_vals[np.searchsorted(done_keys, keys)]
        all_st = st.all(axis=1)
        mixed = ~(all_st | (~st).all(axis=1))
        if depth < min_depth:
            mixed[:] = True
            all_st[:] = False
        a = cell_area * float(side) ** 2
        area += a * np.count_nonzero(all_st)
        if depth == D:
            area += a * np.sum(st[mixed].sum(axis=1) / 4.0)
            break
        if not mixed.any():
            break
        cells = (cells[mixed][:, None, :] + bits[None, :, :] * (side // 2)).reshape(-1, 2)

    if not return_points:
        return area
    k = done_keys[done_vals]
    pts = lo + np.stack([k // base, k % base], axis=1) * h
    return area, pts, n_eval


def step(theta, p, K):
    p = p + K * np.sin(theta)
    return theta + p, p


def wrap(d):
    return (d + np.pi) % TWO_PI - np.pi


def find_periodic_orbit(theta0, p0, K, q, tol=1e-11, iters=50):
    """Newton solve of M^q(x) = x (mod 2pi) starting near (theta0, p0). Returns (theta, p) or None."""
    x = np.array([theta0, p0], dtype=float)
    for _ in range(iters):
        th, pp = x
        J = np.eye(2)
        for _ in range(q):
            c = K * np.cos(th)
            # Jacobian of (theta, p) -> (theta + p + K sin theta, p + K sin theta)
            Js = np.array([[1 + c, 1.0], [c, 1.0]])
            J = Js @ J
            th, pp = step(th, pp, K)
        F = wrap(np.array([th, pp]) - x)
        if np.abs(F).max() < tol:
            return x % TWO_PI, J
        try:
            dx = np.linalg.solve(J - np.eye(2), -F)
        except np.linalg.LinAlgError:
            return None
        x = x + dx
    return None


def orbit_period(theta0, p0, K, q_max=12):
    """Smallest q <= q_max for which a periodic orbit of period q exists near the point; returns
    (q, (theta, p), trace) for the first linearly stable one found, else None."""
    for q in range(1, q_max + 1):
        res = find_periodic_orbit(theta0, p0, K, q)
        if res is None:
            continue
        x, J = res
        # reject solutions far from the seed (Newton jumped to another orbit) and unstable ones
        if np.hypot(*wrap(x - np.array([theta0, p0]))) > 0.5:
            continue
        tr = np.trace(J)
        if abs(tr) < 2:
            return q, x, tr
    return None


def island_chains(K, pts, n=512, max_iter=1000, q_max=16):
    """
    Group island points into chains of islands and find each chain's period.

    Island points are rasterised on an n x n torus grid and labelled as connected regions with periodic
    boundaries. A point from each region is iterated: the chain's period is the smallest q for which the
    orbit returns to the starting region every q steps. Returns a list of dicts with the period, the
    number of grid points in the chain, and a periodic orbit (if Newton converges to a stable one).
    Single-point regions (e.g. grid points lying exactly on unstable orbits along theta = 0, pi) are dropped.
    """
    from scipy import ndimage
    if len(pts) == 0:
        return []
    img = np.zeros((n, n), dtype=bool)
    ij = (np.asarray(pts) / TWO_PI * n).astype(int) % n
    img[ij[:, 0], ij[:, 1]] = True
    big = ndimage.binary_dilation(np.tile(img, (3, 3)), iterations=1)[n:2 * n, n:2 * n]
    lab, nc = ndimage.label(big)
    # merge labels across the periodic edges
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

    # seed each region at its deepest interior pixel (approximately the island centre)
    depth_map = ndimage.distance_transform_edt(np.tile(lab > 0, (3, 3)))[n:2 * n, n:2 * n]
    regions = {}
    for r in np.unique(lab[ij[:, 0], ij[:, 1]]):
        if r == 0:
            continue
        mask = lab == r
        if np.count_nonzero(img & mask) < 3:
            continue
        flat = np.argmax(np.where(mask, depth_map, -1))
        i, j = divmod(flat, n)
        regions[r] = dict(seed=np.array([(i + 0.5) / n * TWO_PI, (j + 0.5) / n * TWO_PI]),
                          n_points=int(np.count_nonzero(img & mask)),
                          radius=max(depth_map[i, j], 1.0) / n * TWO_PI)

    chains, assigned = [], set()
    for r, reg in sorted(regions.items(), key=lambda kv: -kv[1]["n_points"]):
        if r in assigned:
            continue
        # period = smallest q for which Newton on M^q(x) = x, started at the island's interior seed,
        # converges to a linearly stable orbit lying inside the same island
        q, orbit = None, None
        for qq in range(1, q_max + 1):
            res = find_periodic_orbit(reg["seed"][0], reg["seed"][1], K, qq)
            if res is None or abs(np.trace(res[1])) >= 2:
                continue
            x = res[0]
            if lab[int(x[0] / TWO_PI * n) % n, int(x[1] / TWO_PI * n) % n] == r:
                q, orbit = qq, res
                break
        members = {r}
        if q:
            th, p = orbit[0]
            for _ in range(q):
                members.add(lab[int(th / TWO_PI * n) % n, int(p / TWO_PI * n) % n])
                th, p = step(th, p, K)
                th, p = th % TWO_PI, p % TWO_PI
            members.discard(0)
        assigned |= members
        chains.append(dict(period=q, n_points=sum(regions[m]["n_points"] for m in members if m in regions),
                           regions=sorted(int(m) for m in members),
                           orbit=None if orbit is None else orbit[0].tolist(),
                           trace=None if orbit is None else float(np.trace(orbit[1]))))
    return chains


def is_minimal_period(x, K, q, tol=1e-7):
    """True if the period-q orbit through x does not close after a proper divisor d of q."""
    for d in range(1, q):
        if q % d:
            continue
        th, p = x
        for _ in range(d):
            th, p = step(th, p, K)
        if np.hypot(wrap(th - x[0]), wrap(p - x[1])) < tol:
            return False
    return True


def continue_orbit(x0, K0, q, dK, K_stop, max_steps=100000):
    """
    Follow a period-q orbit from (x0, K0) in steps of dK (sign gives direction) until it disappears
    (Newton fails, jumps to another orbit, or collapses onto an orbit of lower period) or turns
    hyperbolic with trace >= 2. Orbits with trace <= -2 are followed but not marked stable, so brief
    period-doubling excursions inside an islet do not split it. Returns list of (K, x, trace).
    """
    out = []
    x, K = np.array(x0, dtype=float), K0
    for _ in range(max_steps):
        res = find_periodic_orbit(x[0], x[1], K, q)
        if res is None:
            break
        x_new, J = res
        if np.hypot(*wrap(x_new - x)) > 0.2 or not is_minimal_period(x_new, K, q):
            break
        tr = np.trace(J)
        if tr >= 2:
            break
        x = x_new
        out.append((K, x.copy(), tr))
        K += dK
        if (dK > 0 and K > K_stop) or (dK < 0 and K < K_stop):
            break
    return out


def stability_window(x0, K0, q, dK0=1e-3, tol=1e-9, reach=3.0):
    """
    K interval [K_i, K_f] of the islet around the period-q orbit through (x0, K0): from the first to
    the last K (within +-reach of K0) at which the orbit exists with |trace| < 2. Interior excursions
    below trace = -2 are bridged. Edges are refined by bisection. Returns (K_i, K_f, x_at_Ki, x_at_Kf).
    """
    def stable_at(K, x):
        res = find_periodic_orbit(x[0], x[1], K, q)
        if res is None or abs(np.trace(res[1])) >= 2 or np.hypot(*wrap(res[0] - x)) > 0.2:
            return None
        return res[0] if is_minimal_period(res[0], K, q) else None

    edges = []
    for sgn in (-1, 1):
        path = continue_orbit(x0, K0, q, sgn * dK0, K0 + sgn * reach)
        stable = [(K, x) for K, x, tr in path if abs(tr) < 2]
        K_in, x_in = stable[-1]
        step_ = sgn * dK0
        while abs(step_) > tol:
            step_ /= 2
            xs = stable_at(K_in + step_, x_in)
            if xs is not None:
                K_in, x_in = K_in + step_, xs
        edges.append((K_in, x_in))
    return edges[0][0], edges[1][0], edges[0][1], edges[1][1]


def island_area_at(x, K, half_width, n=200, max_iter=1000, max_doublings=4, return_mask=False):
    """
    Area of the single island containing the point x, from a uniform n x n grid of leak-classified
    initial conditions in a box of half-width `half_width` centred on x. Only the connected component
    containing x counts, so neighbouring islands are excluded. If that component touches the box edge
    the box is doubled (up to max_doublings times), so the result does not depend on the box.
    Returns (area, half_width_used), plus the component mask if return_mask.
    """
    from scipy import ndimage
    w = half_width
    for _ in range(max_doublings + 1):
        g = (np.arange(n) + 0.5) / n * 2 * w - w
        TH, P = np.meshgrid(x[0] + g, x[1] + g, indexing="ij")
        isl = classify_leak(TH, P, K, max_iter)
        lab, _ = ndimage.label(isl)
        c = lab[n // 2, n // 2] or lab[n // 2 - 1, n // 2 - 1]
        if c == 0:
            return (0.0, w, None) if return_mask else (0.0, w)
        comp = lab == c
        if not (comp[0, :].any() or comp[-1, :].any() or comp[:, 0].any() or comp[:, -1].any()):
            break
        w *= 2
    a = comp.sum() * (2 * w / n) ** 2
    return (a, w, comp) if return_mask else (a, w)
