"""
Phase 3 of the plan of 2026-11-28 (leakage science; RESULTS_REGISTRY.md B8): compiled kernels for long leak-test runs
(T up to 1e8-1e9) and for frequency analysis along long orbits.

Why a separate kernel. kernels4d.leak_kernel handles several box sizes and evaluates the box test with the modulo
wrap (d + pi) % 2pi - pi; with ~16 floating-point modulo operations per step it runs at ~8e7 point-steps/s on 20
threads, i.e. ~1 h per run to T = 1e8. For the long runs only the base box (F = 1.3) is needed, and the box test can
use an exact branch wrap (d = a - c with a, c in [0, 2pi) lies in (-2pi, 2pi); one conditional subtraction or
addition of 2pi brings it to [-pi, pi)), which needs no modulo at all. The map itself is kept as in leak_kernel
(mode "exact": the same four modulo operations in the same order, so orbits are bit-identical to leak_kernel's) or,
optionally, reduced with x - 2pi floor(x / 2pi) (mode "fast", not bit-identical: different round-off, statistically
equivalent dynamics; used only if validated against "exact").

    survive_kernel  escape step of every orbit from the box sequence (Tmax + 1: never), the island assignment at
                    checkpoints (as in leak_kernel; type I) and the final state of every orbit
    advance_kernel  N orbits advanced by n steps (no box test), for frequency analysis in windows along an orbit
    strobe_p3       complex signals d1, d2 of the two subsystems every q steps (kernels4d.strobe_kernel, mode 1)
    exchange_p3     block-averaged action proxies |d1|^2, |d2|^2 of the two subsystems along long records
"""
import os, sys  # noqa: E401  -- repository paths, see project_paths.py at the repository root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from project_paths import R2D, R4D  # noqa: E402,F401
import numpy as np
from numba import njit, prange

TWO_PI = 2 * np.pi
PI = np.pi


@njit(inline="always")
def _bwrap(d):
    """exact wrap of d in (-2pi, 2pi) to [-pi, pi)"""
    if d >= PI:
        return d - TWO_PI
    if d < -PI:
        return d + TWO_PI
    return d


@njit(inline="always")
def _modwrap(d):
    """the modulo wrap of kernels4d._wrap (used for the centroids, so that the assignment matches leak_kernel)"""
    return (d + PI) % TWO_PI - PI


@njit(inline="always")
def _red(x, fast):
    if fast:
        return x - TWO_PI * np.floor(x / TWO_PI)
    return x % TWO_PI


@njit(inline="always")
def _inside(a1, m1, a2, m2, C, H1, H2, k):
    return (abs(_bwrap(a1 - C[k, 0])) < H1[k, 0] and abs(_bwrap(m1 - C[k, 1])) < H1[k, 1]
            and abs(_bwrap(a2 - C[k, 2])) < H2[k, 0] and abs(_bwrap(m2 - C[k, 3])) < H2[k, 1])


@njit(inline="always")
def _nearest(cx, cy, ox, oy, O, sx, sy):
    if O.shape[0] == 0:
        return True
    d_own = (_modwrap(cx - ox) / sx) ** 2 + (_modwrap(cy - oy) / sy) ** 2
    d_oth = 1e300
    for j in range(O.shape[0]):
        d = (_modwrap(cx - O[j, 0]) / sx) ** 2 + (_modwrap(cy - O[j, 1]) / sy) ** 2
        if d < d_oth:
            d_oth = d
    return d_own <= d_oth


@njit(parallel=True, cache=True)
def survive_kernel(T1, P1, T2, P2, C, H1, H2, K, eps, q, Tmax, cps, O1, O2, use_assign, fast):
    """
    Leak test in the base box sequence (C (q, 4), half-widths H1, H2 (q, 2)) up to Tmax steps.
    Returns esc (N,) int64: first step at which the orbit is outside its box (0: initial point outside; Tmax + 1:
    never), asg (N, ncp) bool: island assignment at the checkpoints cps (meaningful while the orbit is inside), and
    the final state (a1, m1, a2, m2) of every orbit (the state at escape for escaped orbits).
    """
    N = T1.shape[0]
    ncp = cps.shape[0]
    esc = np.full(N, Tmax + 1, np.int64)
    asg = np.ones((N, ncp), np.bool_)
    fa1 = np.empty(N)
    fm1 = np.empty(N)
    fa2 = np.empty(N)
    fm2 = np.empty(N)
    for i in prange(N):
        a1 = T1[i]
        m1 = P1[i]
        a2 = T2[i]
        m2 = P2[i]
        if not _inside(a1, m1, a2, m2, C, H1, H2, 0):
            esc[i] = 0
            fa1[i] = a1
            fm1[i] = m1
            fa2[i] = a2
            fm2[i] = m2
            continue
        s1t = _modwrap(a1 - C[0, 0])
        s1p = _modwrap(m1 - C[0, 1])
        s2t = _modwrap(a2 - C[0, 2])
        s2p = _modwrap(m2 - C[0, 3])
        n = 1
        ci = 0
        for s in range(1, Tmax + 1):
            cp = eps * np.sin(a1 - a2)
            m1 = _red(m1 + K * np.sin(a1) + cp, fast)
            m2 = _red(m2 + K * np.sin(a2) - cp, fast)
            a1 = _red(a1 + m1, fast)
            a2 = _red(a2 + m2, fast)
            k = s % q
            if not _inside(a1, m1, a2, m2, C, H1, H2, k):
                esc[i] = s
                break
            if use_assign:
                if k == 0:
                    s1t += _modwrap(a1 - C[0, 0])
                    s1p += _modwrap(m1 - C[0, 1])
                    s2t += _modwrap(a2 - C[0, 2])
                    s2p += _modwrap(m2 - C[0, 3])
                    n += 1
                while ci < ncp and cps[ci] == s:
                    ok1 = _nearest(C[0, 0] + s1t / n, C[0, 1] + s1p / n, C[0, 0], C[0, 1], O1, H1[0, 0], H1[0, 1])
                    ok2 = _nearest(C[0, 2] + s2t / n, C[0, 3] + s2p / n, C[0, 2], C[0, 3], O2, H2[0, 0], H2[0, 1])
                    asg[i, ci] = ok1 and ok2
                    ci += 1
        fa1[i] = a1
        fm1[i] = m1
        fa2[i] = a2
        fm2[i] = m2
    return esc, asg, fa1, fm1, fa2, fm2


@njit(parallel=True, cache=True)
def advance_kernel(T1, P1, T2, P2, K, eps, nsteps, fast):
    """N orbits of the coupled map advanced by nsteps (no box test); returns the new states."""
    N = T1.shape[0]
    o1 = np.empty(N)
    o2 = np.empty(N)
    o3 = np.empty(N)
    o4 = np.empty(N)
    for i in prange(N):
        a1 = T1[i]
        m1 = P1[i]
        a2 = T2[i]
        m2 = P2[i]
        for _ in range(nsteps):
            cp = eps * np.sin(a1 - a2)
            m1 = _red(m1 + K * np.sin(a1) + cp, fast)
            m2 = _red(m2 + K * np.sin(a2) - cp, fast)
            a1 = _red(a1 + m1, fast)
            a2 = _red(a2 + m2, fast)
        o1[i] = a1
        o2[i] = m1
        o3[i] = a2
        o4[i] = m2
    return o1, o2, o3, o4


@njit(parallel=True, cache=True)
def strobe_p3(T1, P1, T2, P2, K, eps, q, nsamp, X1, X2, fast):
    """
    kernels4d.strobe_kernel (mode 1) with the map arithmetic of survive_kernel / advance_kernel (so that the orbits
    are those of the leakage runs): d1 = wrap(theta1 - X1) + i wrap(p1 - X1), d2 likewise, sampled every q steps
    (sample 0 = initial point). Returns Z1, Z2 (N, nsamp) complex and the state after nsamp * q steps (to chain
    windows).
    """
    N = T1.shape[0]
    Z1 = np.empty((N, nsamp), np.complex128)
    Z2 = np.empty((N, nsamp), np.complex128)
    o1 = np.empty(N)
    o2 = np.empty(N)
    o3 = np.empty(N)
    o4 = np.empty(N)
    for i in prange(N):
        a1 = T1[i]
        m1 = P1[i]
        a2 = T2[i]
        m2 = P2[i]
        for j in range(nsamp):
            Z1[i, j] = complex(_modwrap(a1 - X1[0]), _modwrap(m1 - X1[1]))
            Z2[i, j] = complex(_modwrap(a2 - X2[0]), _modwrap(m2 - X2[1]))
            for _ in range(q):
                cp = eps * np.sin(a1 - a2)
                m1 = _red(m1 + K * np.sin(a1) + cp, fast)
                m2 = _red(m2 + K * np.sin(a2) - cp, fast)
                a1 = _red(a1 + m1, fast)
                a2 = _red(a2 + m2, fast)
        o1[i] = a1
        o2[i] = m1
        o3[i] = a2
        o4[i] = m2
    return Z1, Z2, o1, o2, o3, o4


@njit(parallel=True, cache=True)
def exchange_p3(T1, P1, T2, P2, K, eps, q, nblocks, B, X1, X2, fast):
    """
    Action proxies of the two subsystems along N orbits: block means of |d1|^2 and |d2|^2 (d as in strobe_p3) over
    nblocks consecutive blocks of B samples of M^q (record = nblocks * B * q steps). Averaging over a block removes
    the fast rotation of |d|^2 around the elliptic point (frequencies nu and 2 nu per sample), leaving the slow
    exchange. Returns E1, E2 (N, nblocks) and the state at the end of the record.
    """
    N = T1.shape[0]
    E1 = np.zeros((N, nblocks))
    E2 = np.zeros((N, nblocks))
    o1 = np.empty(N)
    o2 = np.empty(N)
    o3 = np.empty(N)
    o4 = np.empty(N)
    for i in prange(N):
        a1 = T1[i]
        m1 = P1[i]
        a2 = T2[i]
        m2 = P2[i]
        for b in range(nblocks):
            s1 = 0.0
            s2 = 0.0
            for j in range(B):
                x = _modwrap(a1 - X1[0])
                y = _modwrap(m1 - X1[1])
                s1 += x * x + y * y
                x = _modwrap(a2 - X2[0])
                y = _modwrap(m2 - X2[1])
                s2 += x * x + y * y
                for _ in range(q):
                    cp = eps * np.sin(a1 - a2)
                    m1 = _red(m1 + K * np.sin(a1) + cp, fast)
                    m2 = _red(m2 + K * np.sin(a2) - cp, fast)
                    a1 = _red(a1 + m1, fast)
                    a2 = _red(a2 + m2, fast)
            E1[i, b] = s1 / B
            E2[i, b] = s2 / B
        o1[i] = a1
        o2[i] = m1
        o3[i] = a2
        o4[i] = m2
    return E1, E2, o1, o2, o3, o4
