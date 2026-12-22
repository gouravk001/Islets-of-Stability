"""
Compiled (numba) kernels for the 4D measurements -- Phase 0 of the plan of 2026-11-28 (see RESULTS_REGISTRY.md, B7).

Why these kernels, and why they are exact replacements of the numpy code
-----------------------------------------------------------------------
* The map step is written with the same operations in the same order as islets4d.escape_volume_4d and
  full4d.class_volume. numpy's sin, the compiled sin and the float modulo were checked to agree bit for bit
  (5e6 values; a chaotic orbit stays bit-identical over 2e4 steps), and fastmath is off, so every orbit is
  reproduced exactly; validate_kernels.py checks that the survivor sets of the old measurements are identical.
* One run serves every box size and every observation time. The boxes used for the leak test are the island
  boxes (centre C[k], half-widths H[k]) scaled by a common factor b, so an orbit stays inside the box sequence of
  size b up to step T exactly when its running maximum of the normalized excursion
      e(s) = max over the four coordinates of |wrap(x_s - C[s mod q])| / H[s mod q]
  stays below b for all s <= T (the original test is the strict inequality |wrap(.)| < b H). The kernel stores,
  for every orbit and every b, the first step at which e reaches b ("escape step"; 0 if the initial point lies
  outside box b), and the island assignment at a few checkpoints. Survival in box b up to T is then
  esc[b] > T. Comparing box sizes on the same orbits removes most of the Monte Carlo noise from the comparison.
* The island assignment (islets4d._Centroid) compares distances measured in units of the box half-widths of box 0;
  scaling all boxes by b scales both distances alike, so the assignment does not depend on b (up to rounding in
  exact ties) and is evaluated once, with the base half-widths.
* Orbits are iterated until they leave the largest box or reach Tmax; an orbit outside the largest box cannot be
  inside any smaller one, so nothing is lost.
"""
import os, sys  # noqa: E401  -- repository paths, see project_paths.py at the repository root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from project_paths import R2D, R4D  # noqa: E402,F401
import numpy as np
from numba import njit, prange

TWO_PI = 2 * np.pi
PI = np.pi


@njit(inline="always")
def _wrap(d):
    return (d + PI) % TWO_PI - PI


@njit(inline="always")
def _exc(a1, m1, a2, m2, C, H1, H2, k):
    """Normalized excursion of (theta1, p1, theta2, p2) from the box of island k (max over the 4 coordinates)."""
    e = abs(_wrap(a1 - C[k, 0])) / H1[k, 0]
    x = abs(_wrap(m1 - C[k, 1])) / H1[k, 1]
    if x > e:
        e = x
    x = abs(_wrap(a2 - C[k, 2])) / H2[k, 0]
    if x > e:
        e = x
    x = abs(_wrap(m2 - C[k, 3])) / H2[k, 1]
    if x > e:
        e = x
    return e


@njit(inline="always")
def _nearest(cx, cy, ox, oy, O, sx, sy):
    """islets4d.nearest_mask for one point: True if (cx, cy) is at least as close to (ox, oy) as to every point of
    O (distances on the torus, coordinates divided by (sx, sy))."""
    if O.shape[0] == 0:
        return True
    d_own = (_wrap(cx - ox) / sx) ** 2 + (_wrap(cy - oy) / sy) ** 2
    d_oth = 1e300
    for j in range(O.shape[0]):
        d = (_wrap(cx - O[j, 0]) / sx) ** 2 + (_wrap(cy - O[j, 1]) / sy) ** 2
        if d < d_oth:
            d_oth = d
    return d_own <= d_oth


@njit(parallel=True, cache=True)
def leak_kernel(T1, P1, T2, P2, C, H1, H2, K, eps, q, Tmax, bvals, cps, O1, O2, use_assign):
    """
    Leak test of N orbits of the coupled standard map in the box sequence (C, H1, H2), for all box scales bvals
    (increasing) at once.

    T1, P1, T2, P2 : initial points (N,)
    C              : (q, 4) island centres (theta1, p1, theta2, p2) of steps 0..q-1
    H1, H2         : (q, 2) half-widths of the subsystem-1 / subsystem-2 boxes (base size)
    bvals          : (nb,) box scales relative to the base boxes, increasing
    cps            : (ncp,) checkpoints (increasing, <= Tmax) at which the island assignment is evaluated
    O1, O2         : (m, 2) orbit points of the other islands (subsystem 1 / 2), for the assignment
    Returns esc (N, nb) int32: first step at which the orbit is outside box b (0: initial point outside it;
    Tmax + 1: never), and asg (N, ncp) bool: assignment at each checkpoint (meaningful only for orbits still in
    the box considered at that checkpoint).
    """
    N = T1.shape[0]
    nb = bvals.shape[0]
    ncp = cps.shape[0]
    esc = np.full((N, nb), Tmax + 1, np.int32)
    asg = np.ones((N, ncp), np.bool_)
    bmax = bvals[nb - 1]
    for i in prange(N):
        a1 = T1[i]
        m1 = P1[i]
        a2 = T2[i]
        m2 = P2[i]
        e = _exc(a1, m1, a2, m2, C, H1, H2, 0)
        for j in range(nb):
            if e >= bvals[j]:
                esc[i, j] = 0
        if e >= bmax:
            continue
        # centroid sums of the phase-0 samples (t = 0, q, 2q, ...), relative to the own island point
        s1t = _wrap(a1 - C[0, 0])
        s1p = _wrap(m1 - C[0, 1])
        s2t = _wrap(a2 - C[0, 2])
        s2p = _wrap(m2 - C[0, 3])
        n = 1
        ci = 0
        for s in range(1, Tmax + 1):
            cp = eps * np.sin(a1 - a2)
            m1 = (m1 + K * np.sin(a1) + cp) % TWO_PI
            m2 = (m2 + K * np.sin(a2) - cp) % TWO_PI
            a1 = (a1 + m1) % TWO_PI
            a2 = (a2 + m2) % TWO_PI
            k = s % q
            es = _exc(a1, m1, a2, m2, C, H1, H2, k)
            if es > e:
                for j in range(nb):
                    if esc[i, j] > s and es >= bvals[j]:
                        esc[i, j] = s
                e = es
                if e >= bmax:
                    break
            if k == 0:
                s1t += _wrap(a1 - C[0, 0])
                s1p += _wrap(m1 - C[0, 1])
                s2t += _wrap(a2 - C[0, 2])
                s2p += _wrap(m2 - C[0, 3])
                n += 1
            while ci < ncp and cps[ci] == s:
                if use_assign:
                    ok1 = _nearest(C[0, 0] + s1t / n, C[0, 1] + s1p / n, C[0, 0], C[0, 1], O1, H1[0, 0], H1[0, 1])
                    ok2 = _nearest(C[0, 2] + s2t / n, C[0, 3] + s2p / n, C[0, 2], C[0, 3], O2, H2[0, 0], H2[0, 1])
                    asg[i, ci] = ok1 and ok2
                ci += 1
    return esc, asg


@njit(parallel=True, cache=True)
def sali_kernel(T1, P1, T2, P2, K, eps, nmax, cps):
    """
    FTLE and minimum SALI of N orbits, exactly as phase3_census.sali_ftle (two deviation vectors started as
    (dp1, dt1, dp2, dt2) = (1, 1, 1, 1)/2 and (1, -1, -1, 1)/2, tangent map at the pre-step angles, renormalized
    every step; FTLE = mean log growth of the first vector; SALI = smallest min(|v+u|, |v-u|) so far), reported
    at the checkpoints cps (so the convergence in the integration length is read off one run).
    Returns ftle (N, ncp), smin (N, ncp).
    """
    N = T1.shape[0]
    ncp = cps.shape[0]
    ftle = np.zeros((N, ncp))
    smin = np.zeros((N, ncp))
    for i in prange(N):
        t1 = T1[i]
        p1 = P1[i]
        t2 = T2[i]
        p2 = P2[i]
        v0, v1, v2, v3 = 0.5, 0.5, 0.5, 0.5
        u0, u1, u2, u3 = 0.5, -0.5, -0.5, 0.5
        ls = 0.0
        sm = np.sqrt(2.0)
        ci = 0
        for s in range(1, nmax + 1):
            c = eps * np.cos(t1 - t2)
            A1 = K * np.cos(t1) + c
            A2 = K * np.cos(t2) + c
            # tangent step for v
            dp1 = v0 + A1 * v1 - c * v3
            dp2 = v2 + A2 * v3 - c * v1
            v1 = v1 + dp1
            v3 = v3 + dp2
            v0 = dp1
            v2 = dp2
            # tangent step for u
            dp1 = u0 + A1 * u1 - c * u3
            dp2 = u2 + A2 * u3 - c * u1
            u1 = u1 + dp1
            u3 = u3 + dp2
            u0 = dp1
            u2 = dp2
            # base orbit (coupled_step_4d)
            cpl = eps * np.sin(t1 - t2)
            p1 = (p1 + K * np.sin(t1) + cpl) % TWO_PI
            p2 = (p2 + K * np.sin(t2) - cpl) % TWO_PI
            t1 = (t1 + p1) % TWO_PI
            t2 = (t2 + p2) % TWO_PI
            nv = np.sqrt(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3)
            nu = np.sqrt(u0 * u0 + u1 * u1 + u2 * u2 + u3 * u3)
            ls += np.log(nv)
            v0 = v0 / nv
            v1 = v1 / nv
            v2 = v2 / nv
            v3 = v3 / nv
            u0 = u0 / nu
            u1 = u1 / nu
            u2 = u2 / nu
            u3 = u3 / nu
            a = np.sqrt((v0 + u0) * (v0 + u0) + (v1 + u1) * (v1 + u1) + (v2 + u2) * (v2 + u2) + (v3 + u3) * (v3 + u3))
            b = np.sqrt((v0 - u0) * (v0 - u0) + (v1 - u1) * (v1 - u1) + (v2 - u2) * (v2 - u2) + (v3 - u3) * (v3 - u3))
            mn = a if a < b else b
            if mn < sm:
                sm = mn
            while ci < ncp and cps[ci] == s:
                ftle[i, ci] = ls / s
                smin[i, ci] = sm
                ci += 1
    return ftle, smin


@njit(parallel=True, cache=True)
def strobe_kernel(T1, P1, T2, P2, K, eps, q, nsamp, X1, X2, mode):
    """
    Complex signals of N orbits sampled every q steps (the stroboscopic map M^q around the islet's central orbit),
    for frequency analysis. X1, X2: (2,) the orbit points (theta, p) of the two subsystems' islands at phase 0.
    mode 0 (synchronized islets): z_s = (d1 + d2)/2 and z_a = (d1 - d2)/2, with d = wrap(theta - X) + i wrap(p - X)
    -- the coordinates in which the linearization splits exactly into the symmetric and antisymmetric blocks, so
    z_s and z_a carry the frequencies nu_s and nu_a even where the two are close (1:1 near-resonance);
    mode 1: z_1 = d1 and z_2 = d2. Returns two (N, nsamp) complex arrays (sample 0 = initial point).
    """
    N = T1.shape[0]
    Z1 = np.empty((N, nsamp), np.complex128)
    Z2 = np.empty((N, nsamp), np.complex128)
    for i in prange(N):
        t1 = T1[i]
        p1 = P1[i]
        t2 = T2[i]
        p2 = P2[i]
        for j in range(nsamp):
            d1 = complex(_wrap(t1 - X1[0]), _wrap(p1 - X1[1]))
            d2 = complex(_wrap(t2 - X2[0]), _wrap(p2 - X2[1]))
            if mode == 0:
                Z1[i, j] = 0.5 * (d1 + d2)
                Z2[i, j] = 0.5 * (d1 - d2)
            else:
                Z1[i, j] = d1
                Z2[i, j] = d2
            for _ in range(q):
                cp = eps * np.sin(t1 - t2)
                p1 = (p1 + K * np.sin(t1) + cp) % TWO_PI
                p2 = (p2 + K * np.sin(t2) - cp) % TWO_PI
                t1 = (t1 + p1) % TWO_PI
                t2 = (t2 + p2) % TWO_PI
    return Z1, Z2


@njit(inline="always")
def _slope_sign(z, w, nu):
    """Sign of d|phi|^2/dnu at nu, phi(nu) = sum_n z_n w_n exp(-2 pi i nu n): with S0 = sum x_n e_n and
    S1 = sum n x_n e_n, d|phi|^2/dnu = 4 pi Im(conj(S0) S1). Bisecting on this sign locates the maximum of the
    windowed amplitude to near machine precision (maximizing |phi|^2 itself stalls at ~sqrt(eps) of the peak width)."""
    s0r = 0.0
    s0i = 0.0
    s1r = 0.0
    s1i = 0.0
    th = -2.0 * PI * nu
    c1 = np.cos(th)
    sn = np.sin(th)
    cr = 1.0
    ci = 0.0
    for n in range(z.shape[0]):
        a = z[n].real * w[n]
        b = z[n].imag * w[n]
        xr = a * cr - b * ci
        xi = a * ci + b * cr
        s0r += xr
        s0i += xi
        s1r += n * xr
        s1i += n * xi
        cr, ci = cr * c1 - ci * sn, cr * sn + ci * c1
        if (n & 255) == 255:
            r = np.sqrt(cr * cr + ci * ci)
            cr /= r
            ci /= r
    return s0r * s1i - s0i * s1r


@njit(parallel=True, cache=True)
def naff_refine(Z, w, nu0, half_width, tol):
    """Main frequency of each row of Z: bisection on the sign of d|phi|^2/dnu on [nu0 - hw, nu0 + hw] (nu0: FFT peak,
    hw: one FFT bin; the true peak lies within half a bin of nu0 and the Hann main lobe is two bins wide, so the
    slope is positive at the left end and negative at the right end). Rows where this bracket fails get NaN."""
    N = Z.shape[0]
    out = np.empty(N)
    for i in prange(N):
        a = nu0[i] - half_width
        b = nu0[i] + half_width
        ga = _slope_sign(Z[i], w, a)
        gb = _slope_sign(Z[i], w, b)
        if not (ga > 0.0 and gb < 0.0):
            out[i] = np.nan
            continue
        for _ in range(200):
            m = 0.5 * (a + b)
            if b - a <= tol or m == a or m == b:
                break
            if _slope_sign(Z[i], w, m) > 0.0:
                a = m
            else:
                b = m
        out[i] = 0.5 * (a + b)
    return out


def main_frequency(Z, tol=1e-15):
    """Main frequency (cycles per sample, in [-0.5, 0.5)) of each row of the complex array Z: Hann window, FFT peak,
    refinement by bisection on the slope of the windowed amplitude (naff_refine). For a quasi-periodic signal the
    error of the Hann-windowed estimate falls fast with the number of samples N (Laskar's frequency analysis);
    validate_kernels.py checks the accuracy on test signals and on orbits of the uncoupled map."""
    Z = np.ascontiguousarray(Z, dtype=np.complex128)
    n = Z.shape[1]
    w = 1.0 - np.cos(2 * np.pi * np.arange(n) / n)
    F = np.fft.fft(Z * w, axis=1)
    k = np.argmax(np.abs(F), axis=1)
    nu0 = np.fft.fftfreq(n)[k]
    return naff_refine(Z, w, nu0, 1.0 / n, tol)
