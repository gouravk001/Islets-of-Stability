"""
Phase 3 of the plan of 2026-11-28 (RESULTS_REGISTRY.md B8), items 2 and 3: frequency analysis of the leaking orbits.

Questions. (a) Where in frequency space do the orbits lie that are lost early, late, or never (paper Sect. 6: the loss
continues over hundreds of beat periods; does the slow tail come from drift along resonance lines -- Arnold
diffusion in the wide sense -- or from chaotic orbits that stick for a long time)? (b) Do the frequencies of the
surviving orbits drift (a direct measure of diffusion), and does the drift grow with time? (c) What is each orbit's
own exchange period? (Registry B2.3: the exchange in surviving orbits is much slower than the linear beat period
q/|nu_s - nu_a| of the central orbit, which therefore is only an order-of-magnitude clock.)

Orbits: the first N_F = 1e4 points of the leakage sample (default_rng(1).uniform(-1, 1, (N, 4)) in the census box at
the leakage K -- phase3_leak.islet_setup), i.e. the first 1e4 orbits of the group A runs of phase3_leak.py; all
kernels use the map arithmetic of those runs (kernels_p3, mode "fast"), so the orbits are the same, bit for bit
(checked in `check`). Islets accelerator n = 4, type II K_i = 24.81, type I K_i = 21.90; eps = 0.001, 0.00316, 0.01,
0.0316 (values of the group A grid). For type II at its peak X = 1.80 the folded and true block frequencies agree for
eps <= 0.05 (phase3_sumres.py: X_a(eps) > 1.80), so the central beat period is well defined.

Per orbit:
  fate     escape step from the box sequence up to T_END = 1e7 (survive_kernel; for type I also the island
           assignment, the orbit counting as lost at the first checkpoint where it is assigned to another island)
  windows  at T_k = 1e3, 1e5, 1e6, 1e7: two consecutive windows of NW = 16384 samples of M^q (strobe_p3); in each the
           main frequencies (kernels4d.main_frequency) of the subsystem signals d1, d2 (nu_1, nu_2) and of the
           symmetric and antisymmetric combinations z_s, z_a = (d1 +- d2)/2 (nu_s, nu_a; the regularity criterion
           of regularity.py / App. A uses these); local drift = largest change of nu_s, nu_a between the two windows
           (as regularity.py), long-time drift = largest change between the first window at T_k and at 1e3
  exchange record of NB = 4096 blocks of B samples from T = 1e3 (exchange_p3), B = the power of 2 nearest to
           0.05 / f_b (f_b = |nu_s - nu_a| of the central orbit, cycles per sample), clipped to [4, 1024], so the
           block Nyquist frequency is ~10 f_b and the record ~200 beat periods; exchange signal
           x = (E1 - E2) / (E1 + E2) (relative action difference of the two subsystems); exchange frequency = main
           frequency of x - mean(x) (Hann window, kernels4d.main_frequency), exchange period = q B / |nu_x| steps;
           exchange amplitude = std(x) * sqrt(2)
A window or record is used only for orbits still inside (and, for type I, assigned) at its end.

    python phase3_freq.py check      # bit-identity with the leakage orbits; estimators on test signals
    python phase3_freq.py run        # -> results/coupled_maps_4D/p3_freq.jsonl (summaries) + p3_freq/<islet>__<eps>.npz
    python phase3_freq.py report     # -> p3_freq_report.json, p3_freq_map.png, p3_freq_drift.png
"""
import os, sys  # noqa: E401  -- repository paths, see project_paths.py at the repository root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from project_paths import R2D, R4D  # noqa: E402,F401
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
OUT = R4D
RUN = os.path.join(OUT, "p3_freq.jsonl")
NPZ = os.path.join(OUT, "p3_freq")
REPORT = os.path.join(OUT, "p3_freq_report.json")
ISLETS = ["accelerator n=4", "type II K_i=24.81", "type I K_i=21.90"]
EPS = [0.001, 0.00316, 0.01, 0.0316]
N_F = 10_000
T0 = 1_000
T_END = 10_000_000
TW = [1_000, 100_000, 1_000_000, 10_000_000]
NW = 16384
NB = 4096
BATCH = 200


def _circ(a, b):
    d = np.abs(a - b) % 1.0
    return np.minimum(d, 1.0 - d)


def central_beat(isl, K, eps):
    """nu_s, nu_a and f_b = |nu_s - nu_a| (cycles per M^q) of the synchronized orbit at (K, eps). Folded values
    arccos(tr/2)/(2 pi), except for the symmetric q = 2 orbit (a_1 = a_2, type II below the pitchfork), where the
    exact unfolded values of phase3_sumres.unfolded are used: there the folded values of the two blocks have opposite
    senses between X_a(eps) and X_s, and their difference is not the beat (phase3_sumres.py)."""
    from islets4d import orbit_path, orbit_at, block_traces, orbit_points
    from resonance_analysis import nu_of
    x = orbit_at(orbit_path(isl["member"], isl["q"]), K, isl["q"])
    if isl["q"] == 2:
        a = [K * np.cos(pt[0]) for pt in orbit_points(x, K, 2)]
        if abs(a[0] - a[1]) < 1e-9:
            from phase3_sumres import unfolded
            ns, na = unfolded(np.array([0.5 * (a[0] + a[1])]), eps)
            return float(ns[0]), float(na[0]), abs(float(ns[0]) - float(na[0]))
    ts, ta = block_traces(x, K, isl["q"], eps)
    ns, na = float(nu_of(np.array([ts]))[0]), float(nu_of(np.array([ta]))[0])
    return ns, na, abs(ns - na)


def block_size(f_b):
    return int(np.clip(2 ** round(np.log2(0.05 / f_b)), 4, 1024))


def fate(label, eps, n=None, T=None):
    """Escape step (type I: loss time including reassignment at the checkpoints) of the first n orbits up to T
    (defaults: the module values N_F and T_END at call time)."""
    from phase3_leak import islet_setup, initial, checkpoints
    from kernels_p3 import survive_kernel
    n = N_F if n is None else n
    T = T_END if T is None else T
    i, isl, K, C, w, O, src = islet_setup(label)
    use = isl["family"] == "type I" and O.shape[0] > 0
    t1, p1, t2, p2 = initial(C, w, n)
    cps = checkpoints(T)
    esc, asg, *_ = survive_kernel(t1, p1, t2, p2, C, w, w, K, float(eps), int(isl["q"]), int(T), cps, O, O, use, True)
    lost = esc.copy()
    if use:
        for j, Tc in enumerate(cps):          # first checkpoint at which an orbit still in the box is unassigned
            m = (~asg[:, j]) & (esc > Tc) & (lost > Tc)
            lost[m] = Tc
    return dict(i=i, isl=isl, K=K, C=C, w=w, O=O, use=use, t1=t1, p1=p1, t2=t2, p2=p2, esc=esc, lost=lost)


def one(label, eps):
    from kernels_p3 import advance_kernel, strobe_p3, exchange_p3
    from kernels4d import main_frequency
    t_start = time.time()
    F = fate(label, eps)
    isl, K, C, q = F["isl"], F["K"], F["C"], int(F["isl"]["q"])
    X1 = np.ascontiguousarray(C[0, 0:2])
    X2 = np.ascontiguousarray(C[0, 2:4])
    ns_c, na_c, f_b = central_beat(isl, K, eps)
    B = block_size(f_b)
    lost = F["lost"]
    sel = np.flatnonzero(lost > T0)                       # inside at T0 = 1e3
    n = sel.size
    nu = np.full((n, len(TW), 2, 4), np.nan)              # window k, half h, (nu_s, nu_a, nu_1, nu_2)
    fex = np.full(n, np.nan)
    cyc = np.full(n, np.nan)                              # exchange cycles in the record (< 2: period censored)
    amp = np.full(n, np.nan)
    starts = []
    act0 = np.full((n, 2), np.nan)
    rec_end = T0 + NB * B * q
    for a in range(0, n, BATCH):
        idx = sel[a:a + BATCH]
        s = [np.ascontiguousarray(F[k][idx]) for k in ("t1", "p1", "t2", "p2")]
        s = list(advance_kernel(*s, K, float(eps), T0, True))            # state at T0
        start = list(s)
        # exchange record from T0
        E1, E2, *_ = exchange_p3(*start, K, float(eps), q, NB, B, X1, X2, True)
        ok = lost[idx] > rec_end
        x = (E1 - E2) / (E1 + E2)
        xc = x - x.mean(axis=1, keepdims=True)
        f = main_frequency(xc[ok].astype(np.complex128))
        fex[a:a + BATCH][ok] = np.abs(f) / B                              # cycles per sample of M^q
        cyc[a:a + BATCH][ok] = np.abs(f) * NB
        amp[a:a + BATCH][ok] = np.sqrt(2) * xc[ok].std(axis=1)
        act0[a:a + BATCH] = np.stack([E1[:, 0], E2[:, 0]], axis=1)
        # frequency windows at TW
        t_now = T0
        for k, Tk in enumerate(TW):
            if Tk > t_now:
                s = list(advance_kernel(*s, K, float(eps), Tk - t_now, True))
                t_now = Tk
            if a == 0:
                starts.append(t_now)                      # actual start (later than TW[k] if a window overran it)
            Z1, Z2, *s = strobe_p3(*s, K, float(eps), q, 2 * NW, X1, X2, True)
            t_now += 2 * NW * q
            okw = lost[idx] > t_now
            if not okw.any():
                continue
            for h in range(2):
                d1 = Z1[okw, h * NW:(h + 1) * NW]
                d2 = Z2[okw, h * NW:(h + 1) * NW]
                out = [main_frequency(0.5 * (d1 + d2)), main_frequency(0.5 * (d1 - d2)), main_frequency(d1),
                       main_frequency(d2)]
                blk = nu[a:a + BATCH]
                for c in range(4):
                    v = blk[:, k, h, c]
                    v[okw] = out[c]
                    blk[:, k, h, c] = v
                nu[a:a + BATCH] = blk
    os.makedirs(NPZ, exist_ok=True)
    np.savez_compressed(os.path.join(NPZ, f"{label.replace(' ', '_').replace('=', '')}__{eps:g}.npz"), sel=sel,
                        lost=lost, esc=F["esc"], nu=nu, fex=fex, cycles=cyc, amp=amp, act0=act0, B=B, q=q,
                        window_starts=np.array(starts))
    # summaries
    T_b = q / f_b
    T_ex = np.where(cyc >= 2, q / fex, np.nan)            # censored (< 2 cycles in the record) -> NaN
    loc = np.maximum(_circ(nu[:, :, 0, 0], nu[:, :, 1, 0]), _circ(nu[:, :, 0, 1], nu[:, :, 1, 1]))       # (n, k)
    lng = np.maximum(_circ(nu[:, :, 0, 0], nu[:, [0], 0, 0]), _circ(nu[:, :, 0, 1], nu[:, [0], 0, 1]))   # vs 1e3
    fates = dict(lost_1e4=(lost[sel] <= 1e4), lost_1e6=(lost[sel] > 1e4) & (lost[sel] <= 1e6),
                 lost_1e7=(lost[sel] > 1e6) & (lost[sel] <= T_END), survive=lost[sel] > T_END)
    dnu12 = _circ(nu[:, 0, 0, 2], nu[:, 0, 0, 3])          # |nu_1 - nu_2| in the first window (T = 1e3)
    locked = dnu12 < 1e-6                                  # phase-locked in the 1:1 resonance
    unl_ok = np.isfinite(T_ex) & ~locked & np.isfinite(dnu12)
    summ = {}
    for name, m in fates.items():
        v = np.isfinite(T_ex) & m
        d = {}
        for sub, mm in (("locked", v & locked), ("unlocked", v & ~locked & np.isfinite(dnu12))):
            d[sub] = dict(n=int(mm.sum()),
                          T_ex_over_T_b_quartiles=np.percentile(T_ex[mm] / T_b, [25, 50, 75]).tolist() if mm.any() else None,
                          amp_median=float(np.median(amp[mm])) if mm.any() else None)
        summ[name] = dict(n=int(m.sum()), n_exchange=int(v.sum()),
                          n_censored=int((m & np.isfinite(fex) & (cyc < 2)).sum()),
                          T_ex_over_T_b_quartiles=np.percentile(T_ex[v] / T_b, [25, 50, 75]).tolist() if v.any() else None,
                          amp_median=float(np.median(amp[v])) if v.any() else None, **d)
    drift = {}
    for k, Tk in enumerate(starts):
        v = np.isfinite(loc[:, k])
        drift[str(Tk)] = dict(n=int(v.sum()),
                              local_quartiles=np.nanpercentile(loc[v, k], [25, 50, 75]).tolist() if v.any() else None,
                              frac_local_below_1e6=float((loc[v, k] < 1e-6).mean()) if v.any() else None,
                              long_quartiles=np.nanpercentile(lng[v, k], [25, 50, 75]).tolist() if v.any() and k else None,
                              frac_long_above_1e4=float((lng[v, k] > 1e-4).mean()) if v.any() and k else None)
    row = dict(label=label, eps=eps, K=K, q=q, N=N_F, n_inside_T0=int(n), nu_s_central=ns_c, nu_a_central=na_c,
               f_b=f_b, T_b=T_b, B=B, record_steps=NB * B * q, window_starts=starts, fates=summ, drift=drift,
               n_lost_by_1e7=int((lost[sel] <= T_END).sum()),
               unlocked_T_ex_times_dnu=np.percentile(T_ex[unl_ok] * dnu12[unl_ok] / q, [5, 50, 95]).tolist() if unl_ok.any() else None,
               seconds=time.time() - t_start)
    return row


def check():
    """(1) advance_kernel / strobe_p3 / exchange_p3 follow the orbits of survive_kernel bit for bit: the state after
    T steps equals survive_kernel's final state for the orbits inside at T (accelerator n = 4, eps = 0.01, T = 1e5),
    and the three kernels give the same state after the same number of steps; (2) main_frequency on strobe_p3 (fast)
    agrees with kernels4d.strobe_kernel (exact) for orbits inside to 1e5 (regular orbits: round-off only); (3) the
    exchange estimator recovers a known frequency from a test signal with the block structure used here."""
    from phase3_leak import islet_setup, initial
    from kernels_p3 import survive_kernel, advance_kernel, strobe_p3, exchange_p3
    from kernels4d import strobe_kernel, main_frequency
    res = {}
    i, isl, K, C, w, O, src = islet_setup("accelerator n=4")
    t1, p1, t2, p2 = initial(C, w, 2000)
    T = 100_000
    esc, asg, f1, g1, f2, g2 = survive_kernel(t1, p1, t2, p2, C, w, w, K, 0.01, 1, T, np.array([T], dtype=np.int64), O, O, False, True)
    ins = esc > T
    a = advance_kernel(t1[ins], p1[ins], t2[ins], p2[ins], K, 0.01, T, True)
    res["1a_advance_equals_survive"] = bool(all(np.array_equal(x, y[ins]) for x, y in zip(a, (f1, g1, f2, g2))))
    X1 = np.ascontiguousarray(C[0, 0:2])
    X2 = np.ascontiguousarray(C[0, 2:4])
    b = strobe_p3(t1[ins], p1[ins], t2[ins], p2[ins], K, 0.01, 1, 1000, X1, X2, True)[2:]
    c = exchange_p3(t1[ins], p1[ins], t2[ins], p2[ins], K, 0.01, 1, 50, 20, X1, X2, True)[2:]
    d = advance_kernel(t1[ins], p1[ins], t2[ins], p2[ins], K, 0.01, 1000, True)
    res["1b_strobe_exchange_advance_same"] = bool(all(np.array_equal(x, y) and np.array_equal(x, z) for x, y, z in zip(b, c, d)))
    s = advance_kernel(t1[ins], p1[ins], t2[ins], p2[ins], K, 0.01, 1000, True)
    Zf = strobe_p3(*s, K, 0.01, 1, NW, X1, X2, True)
    Ze = strobe_kernel(*s, K, 0.01, 1, NW, X1, X2, 1)
    df = np.maximum(_circ(main_frequency(Zf[0]), main_frequency(Ze[0])), _circ(main_frequency(Zf[1]), main_frequency(Ze[1])))
    res["2_strobe_fast_vs_exact"] = dict(n=int(ins.sum()), median=float(np.nanmedian(df)), q90=float(np.nanpercentile(df, 90)),
                                         frac_below_1e10=float(np.mean(df < 1e-10)))
    rng = np.random.default_rng(5)
    nb, B = NB, 64
    ftrue = rng.uniform(0.002, 0.2, 200) / B          # cycles per sample
    n = np.arange(nb * B)
    errs = []
    for ft in ftrue:
        sig = 0.3 * np.cos(2 * np.pi * ft * n + rng.uniform(0, 2 * np.pi)) + 0.05 * np.cos(2 * np.pi * 0.49 * n)
        xb = sig.reshape(nb, B).mean(axis=1)
        xb = xb - xb.mean()
        fe = abs(main_frequency(xb[None, :].astype(np.complex128))[0]) / B
        errs.append(abs(fe - ft) / ft)
    res["3_exchange_estimator_rel_err"] = dict(median=float(np.median(errs)), max=float(np.max(errs)))
    # (4) the exchange period from the |d|^2 proxy equals the one from the exact eps = 0 action (area enclosed by the
    # uncoupled invariant curve through the current point, resonance_analysis.curve_area) -- the |d|^2 signal could
    # contain harmonics of the fast rotation (near 1:4 for accelerator modes), the area cannot
    from resonance_analysis import curve_area
    sub = np.flatnonzero(ins)[:24]
    s = advance_kernel(t1[sub], p1[sub], t2[sub], p2[sub], K, 0.01, 1000, True)
    Bc, nbc, stride = 32, 512, 32
    E1, E2, *_ = exchange_p3(*s, K, 0.01, 1, nbc, Bc, X1, X2, True)
    xd = (E1 - E2) / (E1 + E2)
    fd = np.abs(main_frequency((xd - xd.mean(axis=1, keepdims=True)).astype(np.complex128))) / Bc
    Z1, Z2, *_ = strobe_p3(*s, K, 0.01, 1, nbc * Bc, X1, X2, True)
    A = []
    for Z, Xc in ((Z1, X1), (Z2, X2)):
        th = (Xc[0] + Z.real[:, ::stride]).ravel() % (2 * np.pi)
        pp = (Xc[1] + Z.imag[:, ::stride]).ravel() % (2 * np.pi)
        A.append(curve_area(th, pp, Xc, w[0], K, 1, n_it=512)[0].reshape(len(sub), -1))
    xa = (A[0] - A[1]) / (A[0] + A[1])
    fa = np.abs(main_frequency((xa - xa.mean(axis=1, keepdims=True)).astype(np.complex128))) / stride
    rel = np.abs(fd / fa - 1)
    res["4_exchange_d2_vs_area"] = dict(n=int(len(sub)), median_rel_diff=float(np.median(rel)),
                                        frac_within_1pct=float(np.mean(rel < 0.01)),
                                        periods_d2=(1 / fd).round(1).tolist(), periods_area=(1 / fa).round(1).tolist())
    ok = (res["1a_advance_equals_survive"] and res["1b_strobe_exchange_advance_same"]
          and res["4_exchange_d2_vs_area"]["frac_within_1pct"] >= 0.9
          and res["2_strobe_fast_vs_exact"]["median"] < 1e-10 and res["3_exchange_estimator_rel_err"]["max"] < 1e-3)
    res["PASS"] = bool(ok)
    json.dump(res, open(os.path.join(OUT, "p3_freq_check.json"), "w"), indent=1)
    print(json.dumps(res, indent=1))
    print("check:", "PASS" if ok else "FAIL")
    if not ok:
        sys.exit(1)


def run():
    done = set()
    if os.path.exists(RUN):
        done = {(json.loads(l)["label"], json.loads(l)["eps"]) for l in open(RUN)}
    for lab in ISLETS:
        for e in EPS:
            if (lab, e) in done:
                continue
            row = one(lab, e)
            with open(RUN, "a") as fo:
                fo.write(json.dumps(row) + "\n")
            f = row["fates"]
            print(f"{lab} eps {e:g}: T_b {row['T_b']:.0f}, B {row['B']}, inside at 1e3 {row['n_inside_T0']}, lost by 1e7 "
                  f"{row['n_lost_by_1e7']}; T_ex/T_b median: survive {f['survive']['T_ex_over_T_b_quartiles']}, "
                  f"lost 1e6-1e7 {f['lost_1e7']['T_ex_over_T_b_quartiles']} ({row['seconds']:.0f}s)", flush=True)


if __name__ == "__main__":
    {"check": check, "run": run}[sys.argv[1]]()
