"""
4D islet hypervolumes with the compiled leak test (kernels4d.leak_kernel) for all box sizes and observation times
in one run -- Phase 1 of the plan of 2026-11-28 (RESULTS_REGISTRY.md, B7).

Sampling design (and why)
-------------------------
* Box sizes are given as factors F of the island extent (the existing measurements use F = 1.3). Stratum 0 is the
  original sample: N0 = 1e5 points, numpy default_rng(seed).uniform(-1, 1, (N0, 4)) in the F = 1.3 box, so the
  F = 1.3 results reproduce islets4d.escape_volume_4d / full4d.class_volume orbit by orbit (validate_kernels.py).
* Larger boxes add nested shells (1.3, 1.6], (1.6, 2.0], (2.0, 2.5], (2.5, 3.0], each sampled uniformly (rejection
  from the enclosing box) at the density of stratum 0, so every box size is measured with about the same relative
  precision; F < 1.3 uses the points of stratum 0 that lie in the smaller box. The estimate for box F is
  V(F) = sum over strata s inside F of vol_s * n_s(F) / N_s, with binomial variance per stratum.
* All box sizes are evaluated on the same orbits (an orbit is in box F up to T exactly when its running maximum
  normalized excursion stays below F/1.3), so differences between box sizes are measured with little noise.
"""
import os, sys  # noqa: E401  -- repository paths, see project_paths.py at the repository root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from project_paths import R2D, R4D  # noqa: E402,F401
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from kernels4d import TWO_PI, leak_kernel  # noqa: E402

BASE = 1.3
FACTORS = np.array([1.0, 1.15, 1.3, 1.6, 2.0, 2.5, 3.0])
CHECKPOINTS = np.array([1000, 3000, 10000, 30000, 100000], dtype=np.int64)


def strata(n_base=100000, seed=0, factors=FACTORS, base=BASE):
    """Stratified initial points in units of the base (F = 1.3) half-widths: list of (u (n, 4), relative volume).
    Stratum 0 is exactly the original sample; the shells use their own generator (seed + 1000)."""
    out = [(np.random.default_rng(seed).uniform(-1, 1, (n_base, 4)), 1.0)]
    r = [f / base for f in factors if f > base + 1e-12]
    rng = np.random.default_rng(seed + 1000)
    lo = 1.0
    for hi in r:
        vol = hi ** 4 - lo ** 4
        n = int(round(n_base * vol))
        pts = []
        got = 0
        while got < n:
            u = rng.uniform(-hi, hi, (int(1.3 * (n - got)) + 1000, 4))
            u = u[np.abs(u).max(axis=1) >= lo]
            pts.append(u)
            got += len(u)
        out.append((np.concatenate(pts)[:n], vol))
        lo = hi
    return out


def initial_points(u, C, H1, H2):
    """Points of box 0 for the unit-box coordinates u (as in escape_volume_4d / class_volume)."""
    t1 = (C[0, 0] + u[:, 0] * H1[0, 0]) % TWO_PI
    p1 = (C[0, 1] + u[:, 1] * H1[0, 1]) % TWO_PI
    t2 = (C[0, 2] + u[:, 2] * H2[0, 0]) % TWO_PI
    p2 = (C[0, 3] + u[:, 3] * H2[0, 1]) % TWO_PI
    return t1, p1, t2, p2


def _arr2(o):
    return np.zeros((0, 2)) if o is None or len(o) == 0 else np.ascontiguousarray(np.asarray(o, dtype=float).reshape(-1, 2))


def measure(C, H1, H2, K, eps, q, others1=None, others2=None, n_base=100000, seed=0, factors=FACTORS,
            checkpoints=CHECKPOINTS, base=BASE, keep_survivors=None):
    """
    Leak test in the box sequence (C (q,4), H1, H2 (q,2) = base half-widths, i.e. F = 1.3) for all box factors and
    checkpoints. Returns dict with 'frac'[f][t] = sum_s vol_s n_s / N_s (volume relative to the base box 0), its
    standard error, the edge fraction (survivors that started in the outer 5% of box F), the fraction of survivors
    that started outside the base box, and the counts per stratum. keep_survivors=(F, T): also return the initial
    points (theta1, p1, theta2, p2) of the survivors of that box and time, with the stratum weight of each.
    """
    C = np.ascontiguousarray(C, dtype=float)
    H1 = np.ascontiguousarray(H1, dtype=float)
    H2 = np.ascontiguousarray(H2, dtype=float)
    O1, O2 = _arr2(others1), _arr2(others2)
    use = O1.shape[0] > 0  # as in escape_volume_4d / class_volume: assignment only when other islands exist
    bvals = np.asarray(factors, dtype=float) / base
    cps = np.asarray(checkpoints, dtype=np.int64)
    Tmax = int(cps.max())
    nf, nt = len(factors), len(cps)
    num = np.zeros((nf, nt))
    var = np.zeros((nf, nt))
    edge = np.zeros((nf, nt))
    outside = np.zeros((nf, nt))
    nsurv = np.zeros((nf, nt), dtype=np.int64)
    counts = []
    surv = []
    for si, (u, vol) in enumerate(strata(n_base, seed, factors, base)):
        t1, p1, t2, p2 = initial_points(u, C, H1, H2)
        esc, asg = leak_kernel(t1, p1, t2, p2, C, H1, H2, float(K), float(eps), int(q), Tmax, bvals, cps, O1, O2, use)
        umax = np.abs(u).max(axis=1)
        cnt = np.zeros((nf, nt), dtype=np.int64)
        for fi in range(nf):
            for ti in range(nt):
                s = (esc[:, fi] > cps[ti]) & asg[:, ti]
                c = int(s.sum())
                cnt[fi, ti] = c
                if c:
                    p = c / len(u)
                    num[fi, ti] += vol * p
                    var[fi, ti] += vol ** 2 * p * (1 - p) / len(u)
                    edge[fi, ti] += int((umax[s] > 0.95 * bvals[fi]).sum())
                    outside[fi, ti] += c if si > 0 else 0
                    nsurv[fi, ti] += c
                if keep_survivors is not None and abs(factors[fi] - keep_survivors[0]) < 1e-12 \
                        and cps[ti] == keep_survivors[1] and c:
                    # survivors of box keep_survivors[0] at T = keep_survivors[1], with, for every box factor,
                    # whether they also stay in that box up to the same T (for regular fractions per box size)
                    inbox = np.stack([(esc[s, fj] > cps[ti]) & asg[s, ti] for fj in range(nf)], axis=1)
                    surv.append((t1[s], p1[s], t2[s], p2[s], np.full(c, vol / len(u)), np.full(c, si), inbox,
                                 esc[s].copy()))
        counts.append(dict(n=len(u), vol=vol, counts=cnt.tolist()))
    with np.errstate(invalid="ignore", divide="ignore"):
        out = dict(factors=[float(f) for f in factors], checkpoints=[int(t) for t in cps], frac=num.tolist(),
                   err=np.sqrt(var).tolist(), n_surv=nsurv.tolist(),
                   edge=np.where(nsurv > 0, edge / np.maximum(nsurv, 1), 0.0).tolist(),
                   from_outside_base=np.where(nsurv > 0, outside / np.maximum(nsurv, 1), 0.0).tolist(),
                   strata=counts)
    if keep_survivors is not None:
        # (theta1, p1, theta2, p2, weight = stratum volume / stratum size, stratum, in-box flags (n, nf),
        #  escape steps (n, nf))
        out["survivors"] = tuple(np.concatenate(z) for z in zip(*surv)) if surv else None
    return out


def sync_boxes(i, K):
    """Exactly the construction of phase3_census.volume_at (via resonance_analysis._setup): returns
    (isl, C (q,4), w (q,2), others) or (isl, None, None, None)."""
    from resonance_analysis import _setup
    isl, _, s = _setup(i, K)
    if s is None:
        return isl, None, None, None
    c, w, oth = s
    return isl, np.hstack([c, c]), w, oth


def sync_point(i, K, eps=0.01, **kw):
    """Synchronized 4D islet i at K: hypervolume q * box_vol * frac for every box factor and checkpoint."""
    isl, C, w, oth = sync_boxes(i, K)
    if C is None:
        return dict(i=i, K=K, ok=False)
    r = measure(C, w, w, K, eps, isl["q"], oth, oth, **kw)
    box = (4 * w[0, 0] * w[0, 1]) ** 2
    q = isl["q"]
    r.update(i=i, family=isl["family"], label=isl["label"], K=float(K), eps=eps, q=q, ok=True, box_vol=float(box),
             V=(q * box * np.array(r["frac"])).tolist(), V_err=(q * box * np.array(r["err"])).tolist())
    return r


def json_safe(x):
    if isinstance(x, dict):
        return {k: json_safe(v) for k, v in x.items() if k != "survivors"}
    if isinstance(x, (list, tuple)):
        return [json_safe(v) for v in x]
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    return x


if __name__ == "__main__":
    print(json.dumps(json_safe(sync_point(int(sys.argv[1]), float(sys.argv[2]))), indent=1)[:2000])
