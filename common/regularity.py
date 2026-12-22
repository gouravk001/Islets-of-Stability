"""
Regularity of leak-test survivors (Phase 1, step 2 of the plan of 2026-11-28).

Three indicators, because each misses a different kind of chaotic orbit:
* FTLE (largest finite-time Lyapunov exponent) and SALI (smallest alignment index), exactly the paper's method
  (phase3_census.sali_ftle; regular: FTLE < 0.05 and SALI_min > 1e-8), evaluated after 1e4, 3e4 and 1e5 steps:
  a sticky chaotic orbit can look regular over a short run, so the regular fraction must converge with the run
  length. SALI falls as exp(-(l1 - l2) n) and misses orbits with two nearly equal positive exponents; the FTLE
  catches those when l1 is not small.
* Frequency drift (Laskar's frequency-map criterion): the main frequencies of the two subsystem signals in two
  successive windows of nw samples of the stroboscopic map M^q. On an invariant torus the frequencies are constant
  (drift at the level of the estimation error, ~1e-10 or below for nw = 4096); a chaotic orbit's frequencies wander.
  For synchronized islets the signals are the symmetric and antisymmetric combinations z_s, z_a, in which the
  linearization splits exactly, so the two frequencies stay separated near the 1:1 resonance.
"""
import os, sys  # noqa: E401  -- repository paths, see project_paths.py at the repository root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from project_paths import R2D, R4D  # noqa: E402,F401
import numpy as np

from kernels4d import main_frequency, sali_kernel, strobe_kernel

SALI_N = np.array([10000, 30000, 100000], dtype=np.int64)


def _circ(a, b):
    d = np.abs(a - b) % 1.0
    return np.minimum(d, 1.0 - d)


def indicators(t1, p1, t2, p2, K, eps, q, X1, X2, mode, sali_n=SALI_N, nws=(4096, 16384), batch=250):
    """FTLE and SALI_min at the run lengths sali_n, and for each window length nw in nws the frequency drift between
    the windows [0, nw) and [nw, 2 nw) of the M^q samples (mode 0: z_s, z_a about the synchronized orbit point
    X1 = X2; mode 1: z_1, z_2 about X1, X2); one orbit run serves all window lengths."""
    t1, p1, t2, p2 = (np.ascontiguousarray(a, dtype=float) for a in (t1, p1, t2, p2))
    n = len(t1)
    out = dict(ftle=np.zeros((n, len(sali_n))), sali=np.zeros((n, len(sali_n))),
               drift=np.full((n, len(nws)), np.nan), nu1=np.full(n, np.nan), nu2=np.full(n, np.nan))
    if n == 0:
        return out
    f, s = sali_kernel(t1, p1, t2, p2, float(K), float(eps), int(max(sali_n)), np.asarray(sali_n, dtype=np.int64))
    out["ftle"], out["sali"] = f, s
    X1 = np.ascontiguousarray(X1, dtype=float)
    X2 = np.ascontiguousarray(X2, dtype=float)
    nmax = 2 * max(nws)
    for a in range(0, n, batch):
        sl = slice(a, min(a + batch, n))
        Z1, Z2 = strobe_kernel(t1[sl], p1[sl], t2[sl], p2[sl], float(K), float(eps), int(q), nmax, X1, X2, int(mode))
        for j, nw in enumerate(nws):
            f11, f12 = main_frequency(Z1[:, :nw]), main_frequency(Z1[:, nw:2 * nw])
            f21, f22 = main_frequency(Z2[:, :nw]), main_frequency(Z2[:, nw:2 * nw])
            out["drift"][sl, j] = np.maximum(_circ(f11, f12), _circ(f21, f22))
            if j == len(nws) - 1:
                out["nu1"][sl], out["nu2"][sl] = f11, f21
    return out


def regular_sali(ind, j):
    """Paper's criterion at run length index j."""
    return (ind["ftle"][:, j] < 0.05) & (ind["sali"][:, j] > 1e-8)


def regular_drift(ind, thr, j=-1):
    """Frequency-drift criterion for window length index j (NaN, i.e. no clean spectral peak, counts as not regular)."""
    return np.nan_to_num(ind["drift"][:, j], nan=1.0) < thr
