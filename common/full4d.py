"""
Full 4D islets: every combination of the islet's 2D islands, not only the synchronized one.

A 2D islet has chains a = 1..m of q islands. In the coupled map, subsystem 1 near point i of chain a and
subsystem 2 near point j of chain b form a 4D periodic orbit of period q. These orbits fall into classes
(a, b, k = j - i mod q): the q members of a class are images of each other (equal 4D volume), and swapping
the subsystems maps (a, b, k) onto (b, a, -k). So

    V4_full = sum over classes of  multiplicity x vol(class representative),

with multiplicity q for self-conjugate classes and 2q otherwise. k = 0, a = b are the synchronized
("diagonal") classes; the others are "off-diagonal" and feel a coupling force eps sin(theta1 - theta2).
At eps = 0, V4_full = (total 2D islet area)^2 exactly.

Each class representative's volume: the 4D periodic orbit (Newton, continued in eps from the uncoupled
product point), boxes around its q points sized from the two 2D islands it combines (1.3 x their extent),
and the Monte Carlo leak test: points in box 0 whose orbit stays in the box sequence for T steps.
"""
import os, sys  # noqa: E401  -- repository paths, see project_paths.py at the repository root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from project_paths import R2D, R4D  # noqa: E402,F401
import json
import os

import numpy as np

from coupled_map_4d import _tangent_step
from islets4d import TWO_PI, wrap, island_boxes, box_area_2d, _Centroid
from fast_quadtree import continue_orbit, find_periodic_orbit, step

P1 = os.path.join(R2D, "islets_final.json")


# ---------------------------------------------------------------- 4D periodic orbits
def monodromy4(x, K, eps, q):
    """M^q of x = (theta1, p1, theta2, p2) (unwrapped) and its Jacobian."""
    J = np.eye(4)
    y = np.array(x, dtype=float)
    for _ in range(q):
        cols = []
        for j in range(4):
            v = J[:, j]
            dp1, dt1, dp2, dt2 = _tangent_step(y[0], y[2], v[1], v[0], v[3], v[2], K, eps)
            cols.append([dt1, dp1, dt2, dp2])
        J = np.array(cols).T
        c = eps * np.sin(y[0] - y[2])
        p1 = y[1] + K * np.sin(y[0]) + c
        p2 = y[3] + K * np.sin(y[2]) - c
        y = np.array([y[0] + p1, p1, y[2] + p2, p2])
    return y, J


def orbit4(x0, K, eps, q, n_steps=None):
    """4D period-q orbit continued from the uncoupled point x0 to eps. Returns (x, elliptic) or None."""
    x = np.array(x0, dtype=float)
    res = None
    for e in (np.linspace(0, eps, (n_steps or max(2, int(np.ceil(eps / 0.01)))) + 1)[1:] if eps > 0 else [0.0]):
        ok = False
        for _ in range(60):
            y, J = monodromy4(x, K, e, q)
            F = wrap(y - x)
            if np.abs(F).max() < 1e-11:
                ok = True
                break
            try:
                x = x + np.linalg.solve(J - np.eye(4), -F)
            except np.linalg.LinAlgError:
                return None
        if not ok or np.abs(wrap(x - x0)).max() > 0.3:
            return None
        res = (x % TWO_PI, J)
    x, J = res
    return x, bool(np.all(np.abs(np.abs(np.linalg.eigvals(J)) - 1) < 1e-6))


def orbit4_points(x, K, eps, q):
    pts = []
    y = np.array(x, dtype=float)
    for _ in range(q):
        pts.append(y % TWO_PI)
        c = eps * np.sin(y[0] - y[2])
        p1 = y[1] + K * np.sin(y[0]) + c
        p2 = y[3] + K * np.sin(y[2]) - c
        y = np.array([y[0] + p1, p1, y[2] + p2, p2])
    return np.array(pts)


# ---------------------------------------------------------------- leak test along a class
def class_volume(centres4, hw1, hw2, K, q, eps, N=100000, T=10000, seed=0, others1=None, others2=None):
    """
    Monte Carlo 4D volume of points in box 0 (centre centres4[0], half-widths hw1[0] x hw2[0]) whose orbit
    stays in the box sequence for T steps. centres4: (q, 4) orbit points (theta1, p1, theta2, p2);
    hw1, hw2: (q, 2) half-widths of the subsystem-1 and subsystem-2 boxes. Returns (V, err, edge fraction).
    """
    rng = np.random.default_rng(seed)
    u = rng.uniform(-1, 1, (N, 4))
    c = centres4[0]
    t1 = (c[0] + u[:, 0] * hw1[0, 0]) % TWO_PI
    p1 = (c[1] + u[:, 1] * hw1[0, 1]) % TWO_PI
    t2 = (c[2] + u[:, 2] * hw2[0, 0]) % TWO_PI
    p2 = (c[3] + u[:, 3] * hw2[0, 1]) % TWO_PI
    idx = np.arange(N)
    # island assignment (see islets4d._Centroid): each subsystem's phase-0 orbit centroid must be nearest to its
    # own island's orbit point, so touching islands of different chains are not counted twice
    use = others1 is not None and len(others1) > 0
    if use:
        a1, a2 = _Centroid(c[:2], t1, p1), _Centroid(c[2:], t2, p2)
    for s in range(1, T + 1):
        cp = eps * np.sin(t1 - t2)
        p1 = (p1 + K * np.sin(t1) + cp) % TWO_PI
        p2 = (p2 + K * np.sin(t2) - cp) % TWO_PI
        t1 = (t1 + p1) % TWO_PI
        t2 = (t2 + p2) % TWO_PI
        k = s % q
        ck = centres4[k]
        keep = ((np.abs(wrap(t1 - ck[0])) < hw1[k, 0]) & (np.abs(wrap(p1 - ck[1])) < hw1[k, 1])
                & (np.abs(wrap(t2 - ck[2])) < hw2[k, 0]) & (np.abs(wrap(p2 - ck[3])) < hw2[k, 1]))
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
        idx = idx[a1.assigned(others1, hw1[0]) & a2.assigned(others2, hw2[0])]
    f = idx.size / N
    box = 16 * hw1[0, 0] * hw1[0, 1] * hw2[0, 0] * hw2[0, 1]
    edge = float((np.abs(u[idx]) > 0.95).any(axis=1).mean()) if idx.size else 0.0
    return box * f, box * np.sqrt(f * (1 - f) / N), edge


# ---------------------------------------------------------------- the islet's 2D chains
def chain_points(fam, Ki, q, K):
    """Orbit points (q, 2) of every distinct stable 2D chain of the islet alive at K (no boxes)."""
    if fam == "accelerator":
        tb = np.pi - np.arcsin(np.clip(TWO_PI * round(Ki / TWO_PI) / K, 0, 1))
        seeds = [np.array([tb, 0.0]), np.array([TWO_PI - tb, 0.0])]
        xs = [find_periodic_orbit(*s_, K, 1) for s_ in seeds]
        xs = [r[0] for r in xs if r is not None and abs(np.trace(r[1])) < 2]
    else:
        name = {"type II": "type II (period 2)", "type I": "type I (period 4)"}[fam]
        r = [r for r in json.load(open(P1)) if r.get("family") == name and abs(r["Ki"] - Ki) < 1e-3][0]
        xs = []
        h = min(1e-3, 0.02 / K)
        for m in r["members"]:
            path = continue_orbit(m["x"], m["K"], q, (np.sign(K - m["K"]) or 1.0) * h, K)
            if not path or abs(path[-1][0] - K) > 1.5 * h:
                continue
            res = find_periodic_orbit(*path[-1][1], K, q)
            if res is None or abs(np.trace(res[1])) >= 2:
                continue
            xs.append(res[0])
    out = []
    for x in xs:
        th, p = x
        pts = []
        for _ in range(q):
            pts.append(np.array([th, p]) % TWO_PI)
            th, p = step(th, p, K)
        pts = np.array(pts)
        if any(np.hypot(*wrap(o[1] - pts[0]).T).min() < 1e-6 for o in out):
            continue
        out.append((np.array(x, dtype=float), pts))
    return out


def others_of(allpts, own, tol=1e-6):
    """All points of `allpts` (n, 2) except those within tol of `own` (torus, max-norm)."""
    allpts = np.asarray(allpts, dtype=float).reshape(-1, 2)
    d = np.abs(wrap(allpts - np.asarray(own))).max(axis=1)
    return allpts[d > tol]


def chains_2d(fam, Ki, q, K):
    """Distinct stable 2D chains of the islet alive at K: list of (orbit point x0, centres (q,2), half-widths (q,2))."""
    out = []
    for x, _ in chain_points(fam, Ki, q, K):
        b = island_boxes(x, K, q)
        if b is None:
            continue
        out.append((x, b[0], b[1]))
    return out


def classes(m, q):
    out = []
    for a in range(m):
        for b in range(a, m):
            for k in range(q):
                if a == b and k > (q - k) % q:
                    continue
                self_conj = a == b and k == (q - k) % q
                out.append((a, b, k, q if self_conj else 2 * q))
    return out


def full_volume(fam, Ki, q, K, eps, N=100000, T=10000):
    """V4_full at K and its decomposition. Returns dict."""
    ch = chains_2d(fam, Ki, q, K)
    allpts = np.concatenate([c_ for _, c_, _ in ch]) if ch else np.empty((0, 2))
    rows, V, Vdiag = [], 0.0, 0.0
    for a, b, k, mult in classes(len(ch), q):
        xa, ca, wa = ch[a]
        xb, cb, wb = ch[b]
        x0 = np.array([*ca[0], *cb[k]])
        res = orbit4(x0, K, eps, q)
        if res is None:
            rows.append(dict(a=a, b=b, k=k, mult=mult, V=0.0, err=0.0, found=False))
            continue
        x, ell = res
        cent = orbit4_points(x, K, eps, q)
        hw2 = np.roll(wb, -k, axis=0)
        v, err, edge = class_volume(cent, wa, hw2, K, q, eps, N=N, T=T, seed=a * 100 + b * 10 + k,
                                    others1=others_of(allpts, ca[0]), others2=others_of(allpts, cb[k]))
        diag = a == b and k == 0
        rows.append(dict(a=a, b=b, k=k, mult=mult, V=float(v), err=float(err), edge=edge, elliptic=ell,
                         diagonal=diag, found=True))
        V += mult * v
        if diag:
            Vdiag += mult * v
    A2 = None
    if eps == 0:
        A2 = sum(q * box_area_2d(c_, w_, K, q, T=T, n=500, others=others_of(allpts, c_[0])) for _, c_, w_ in ch) ** 2
    return dict(fam=fam, Ki=Ki, K=K, eps=eps, n_chains=len(ch), V=V, V_diag=Vdiag, A_total_sq=A2,
                classes=rows)
