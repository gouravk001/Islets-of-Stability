"""
Review item: what mechanism drives the slow leakage of the coupled (4D) islets? Uses only stored data
(leakage.json, leakage_small_eps.json) plus the central orbit's block rotation numbers.

    python leakage_mechanism.py timescale     # time of the coupling-induced loss against eps and the beat period
                                              # -> results/coupled_maps_4D/leakage_timescale.json, leakage_timescale.png

Quantities. For each islet and eps, with the same initial points as the eps = 0 control (same seed):
  Lambda(T) = S_eps(T) / S_0(T)       coupling-induced survival, unnormalized (counts from T = 10)
  ell(T) = 1 - Lambda(T)              coupling-induced loss
  T_half = first T at which ell reaches half of ell(1e6) (log-linear interpolation between checkpoints)
  beat period T_b = q / |nu_s - nu_a| of the central orbit at the run's K and eps (resonance_analysis.nu_of)
Hypotheses: exchange of action driven by the beating of the two nearly degenerate blocks predicts T_half ~ T_b ~
1/eps; slow (Nekhoroshev-type) Arnold diffusion predicts times growing faster than any power as eps -> 0.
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
OUT = R4D


def load_runs():
    runs = json.load(open(os.path.join(OUT, "leakage.json"))) + json.load(open(os.path.join(OUT, "leakage_small_eps.json")))
    runs = [r for r in runs if r.get("box_scale", 1.3) == 1.3 and r["T_max"] == 1000000 and r["N"] == 100000]
    by = {}
    for r in runs:
        by.setdefault(r["label"], {})[r["eps"]] = r
    return by


def curve(r):
    T = np.array(sorted(int(k) for k in r["counts"]), dtype=float)
    S = np.array([r["counts"][str(int(t))] for t in T], dtype=float)
    return T, S


def t_half(T, ell):
    end = ell[-1]
    if not np.isfinite(end) or end <= 0:
        return float("nan")
    j = np.nonzero(ell >= 0.5 * end)[0]
    if len(j) == 0:
        return float("nan")
    j = j[0]
    if j == 0:
        return float(T[0])
    # log-linear interpolation in T
    x0, x1 = np.log(T[j - 1]), np.log(T[j])
    y0, y1 = ell[j - 1], ell[j]
    x = x0 + (0.5 * end - y0) * (x1 - x0) / (y1 - y0) if y1 != y0 else x1
    return float(np.exp(x))


def beat_period(label, K, eps):
    from phase3_census import islets
    from islets4d import orbit_path, orbit_at, block_traces
    from resonance_analysis import nu_of
    isl = [s for s in islets() if s["family"] + " " + s["label"] == label][0]
    path = orbit_path(isl["member"], isl["q"])
    x = orbit_at(path, K, isl["q"])
    ts, ta = block_traces(x, K, isl["q"], eps)
    dnu = abs(float(nu_of(ts)) - float(nu_of(ta)))
    return isl["q"] / dnu if dnu > 0 else float("inf"), float(nu_of(ts)), float(nu_of(ta))


def timescale():
    by = load_runs()
    out = {}
    for label, d in sorted(by.items()):
        if 0.0 not in d:
            continue
        T0, S0 = curve(d[0.0])
        rows = []
        for eps in sorted(e for e in d if e > 0):
            T, S = curve(d[eps])
            assert np.array_equal(T, T0), "checkpoints differ"
            ell = 1 - S / S0
            th = t_half(T, ell)
            Tb, ns, na = beat_period(label, d[eps]["K"], eps)
            # paper's normalized loss 1 - L(1e6), L normalized at T = 1e3
            L6 = (S[-1] / np.interp(1e3, T, S)) / (S0[-1] / np.interp(1e3, T0, S0))
            rows.append(dict(eps=eps, K=d[eps]["K"], ell_1e3=float(np.interp(1e3, T, ell)),
                             ell_1e4=float(np.interp(1e4, T, ell)), ell_1e6=float(ell[-1]), T_half=th,
                             beat=Tb, T_half_over_beat=th / Tb, nu_s=ns, nu_a=na, paper_loss_1e6=float(1 - L6),
                             frac_loss_after_1e3=float((ell[-1] - np.interp(1e3, T, ell)) / ell[-1]) if ell[-1] > 0 else float("nan"),
                             T=T.tolist(), ell=ell.tolist()))
        small = [r for r in rows if r["eps"] <= 1e-3 + 1e-12 and np.isfinite(r["T_half"])]
        fit = None
        if len(small) >= 3:
            x, y = np.log10([r["eps"] for r in small]), np.log10([r["T_half"] for r in small])
            (b, a), cov = np.polyfit(x, y, 1, cov=True) if len(small) > 3 else (np.polyfit(x, y, 1), None)
            fit = dict(slope=float(b), se=float(np.sqrt(cov[0, 0])) if cov is not None else None, n=len(small))
        out[label] = dict(rows=rows, fit_T_half_vs_eps_small=fit)
        print(f"== {label}" + (f"   T_half ~ eps^{fit['slope']:.2f}" + (f" +- {fit['se']:.2f}" if fit['se'] else "")
                                + f" over eps <= 1e-3 ({fit['n']} values)" if fit else ""))
        for r in rows:
            print(f"   eps={r['eps']:<7g} loss at T=1e3 {r['ell_1e3']:.3f}, 1e4 {r['ell_1e4']:.3f}, 1e6 {r['ell_1e6']:.3f} "
                  f"(after 1e3: {100 * r['frac_loss_after_1e3']:.0f}%) | T_half {r['T_half']:9.0f} | beat {r['beat']:9.0f} "
                  f"-> T_half/beat {r['T_half_over_beat']:.2f}")
    json.dump(out, open(os.path.join(OUT, "leakage_timescale.json"), "w"), indent=1)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    labs = [l for l in out if any(r["eps"] < 1e-3 + 1e-12 for r in out[l]["rows"])]
    fig, axs = plt.subplots(2, len(labs), figsize=(3.6 * len(labs), 6.4))
    for j, lab in enumerate(labs):
        for r in out[lab]["rows"]:
            T, ell = np.array(r["T"]), np.array(r["ell"])
            axs[0, j].semilogx(T, ell, lw=1, label=f"eps={r['eps']:g}")
            if r["ell_1e6"] > 0:
                axs[1, j].semilogx(T / r["beat"], ell / r["ell_1e6"], lw=1, label=f"eps={r['eps']:g}")
        axs[0, j].set_title(lab, fontsize=8)
        axs[0, j].set_xlabel("T (steps)", fontsize=7)
        axs[0, j].set_ylabel("coupling-induced loss 1 - S_eps/S_0", fontsize=7)
        axs[1, j].set_xlabel("T / beat period", fontsize=7)
        axs[1, j].set_ylabel("loss / loss at 1e6", fontsize=7)
        axs[1, j].set_xlim(1e-3, 1e3)
        axs[0, j].legend(fontsize=5)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "leakage_timescale.png"), dpi=100)
    print("wrote leakage_timescale.json and leakage_timescale.png")


def collapse():
    """Scaling test on leakage_timescale.json: is the coupling-induced loss a single function of x = T / T_b
    (T_b = beat period ~ 1/eps), ell(T, eps) = F(x), for the small-eps runs (eps <= 3e-3, where the prompt loss
    before one beat period is small)? If so, the effective exponent of the paper, 1 - L ~ eps^alpha at fixed T, is
    the log-slope of F at x ~ T/T_b, and it must decrease with T wherever F flattens.
    Reports (a) the collapse quality: relative spread of ell between eps values at equal x; (b) alpha(T) measured
    directly at fixed T (unweighted log-log slope over eps = 1e-4 ... 3e-3, as in leakage_vs_T.py) next to the
    log-slope of the pooled F over the corresponding x range."""
    d = json.load(open(os.path.join(OUT, "leakage_timescale.json")))
    res = {}
    for label, v in d.items():
        rows = [r for r in v["rows"] if r["eps"] <= 3e-3 + 1e-12]
        if len(rows) < 4:
            continue
        xs = [np.array(r["T"]) / r["beat"] for r in rows]
        ls = [np.array(r["ell"]) for r in rows]
        grid = np.logspace(-1, 2.5, 15)
        spread = []
        for x in grid:
            vals = [np.interp(np.log(x), np.log(xx), ll) for xx, ll in zip(xs, ls) if xx[0] <= x <= xx[-1]]
            if len(vals) >= 3 and np.mean(vals) > 0.01:
                spread.append((x, len(vals), float(np.mean(vals)), float((max(vals) - min(vals)) / np.mean(vals))))
        # pooled F: average of the runs on the grid (where >= 2 runs)
        F = []
        for x in grid:
            vals = [np.interp(np.log(x), np.log(xx), ll) for xx, ll in zip(xs, ls) if xx[0] <= x <= xx[-1]]
            F.append(np.mean(vals) if len(vals) >= 2 else np.nan)
        F = np.array(F)
        alphas = []
        for Tf in (1e4, 3e4, 1e5, 3e5, 1e6):
            e = np.array([r["eps"] for r in rows])
            ell = np.array([np.interp(np.log(Tf), np.log(r["T"]), r["ell"]) for r in rows])
            ok = ell > 0
            a_dir = float(np.polyfit(np.log10(e[ok]), np.log10(ell[ok]), 1)[0]) if ok.sum() >= 3 else float("nan")
            xr = np.array([Tf / r["beat"] for r in rows])
            Fx = np.interp(np.log(xr), np.log(grid[np.isfinite(F)]), F[np.isfinite(F)])
            a_F = float(np.polyfit(np.log10(e), np.log10(Fx), 1)[0]) if np.all(Fx > 0) else float("nan")
            alphas.append(dict(T=Tf, alpha_direct=a_dir, alpha_from_F=a_F, x_range=[float(xr.min()), float(xr.max())]))
        res[label] = dict(spread=spread, alphas=alphas)
        print(f"== {label}: eps = {[r['eps'] for r in rows]}")
        print("   collapse: relative spread of the loss between eps values at equal T/T_b: " +
              ", ".join(f"x={x:.2g}: {s:.2f} (n={n}, mean {m:.3f})" for x, n, m, s in spread))
        print("   alpha(T): " + "; ".join(f"T={a['T']:.0e}: direct {a['alpha_direct']:.2f}, from F {a['alpha_from_F']:.2f}"
                                       for a in alphas))
    json.dump(res, open(os.path.join(OUT, "leakage_collapse.json"), "w"), indent=1)
    print("wrote leakage_collapse.json")


def _spread(rows, a, b, grid):
    """Mean relative spread (std/mean over eps) of eps^-a ell(T) at equal T eps^b, over the grid of T eps^b."""
    xs = [np.array(r["T"]) * r["eps"] ** b for r in rows]
    ys = [np.array(r["ell"]) / r["eps"] ** a for r in rows]
    s = []
    for x in grid:
        vals = [np.interp(np.log(x), np.log(xx), yy) for xx, yy in zip(xs, ys) if xx[0] <= x <= xx[-1]]
        if len(vals) >= 3 and np.mean(vals) > 0:
            s.append(np.std(vals) / np.mean(vals))
    return float(np.mean(s)) if len(s) >= 5 else float("inf"), len(s)


def collapse2():
    """Two-factor scaling ell(T, eps) = eps^a G(T eps^b), fitted by minimizing the spread of eps^-a ell at equal
    T eps^b (eps <= 3e-3; grid of T eps^b covering the overlap of the runs). Theory of the 1:1 exchange: a ~ 1/2
    (width of the resonance zone in action ~ sqrt(eps)), b ~ 1 (beat period ~ 1/eps). Also reports the spread at
    (a, b) = (0.5, 1) and at (0, 1). If the form holds, alpha(T) = a + d log G / d log x at x = T eps^b."""
    d = json.load(open(os.path.join(OUT, "leakage_timescale.json")))
    res = {}
    A = np.round(np.arange(0.0, 1.21, 0.05), 2)
    B = np.round(np.arange(0.4, 1.61, 0.05), 2)
    for label, v in d.items():
        rows = [r for r in v["rows"] if r["eps"] <= 3e-3 + 1e-12]
        if len(rows) < 4:
            continue
        best = None
        table = {}
        for b in B:
            lo = max(np.array(r["T"])[0] * r["eps"] ** b for r in rows)
            hi = min(np.array(r["T"])[-1] * r["eps"] ** b for r in rows)
            if hi <= lo:
                continue
            grid = np.logspace(np.log10(lo), np.log10(hi), 12)
            for a in A:
                s, n = _spread(rows, a, b, grid)
                table[(a, b)] = s
                if best is None or s < best[0]:
                    best = (s, a, b, n)
        s_half = table.get((0.5, 1.0), float("nan"))
        s_zero = table.get((0.0, 1.0), float("nan"))
        res[label] = dict(best_a=float(best[1]), best_b=float(best[2]), best_spread=best[0], spread_a05_b1=s_half,
                          spread_a0_b1=s_zero, n_grid=best[3])
        # a range within 10% of the best spread (rough uncertainty)
        near = [(a, b) for (a, b), s in table.items() if s <= 1.1 * best[0]]
        res[label]["a_range_10pct"] = [float(min(p[0] for p in near)), float(max(p[0] for p in near))]
        res[label]["b_range_10pct"] = [float(min(p[1] for p in near)), float(max(p[1] for p in near))]
        print(f"{label:22s}: best a = {best[1]:.2f}, b = {best[2]:.2f} (mean relative spread {best[0]:.3f}); "
              f"a in {res[label]['a_range_10pct']}, b in {res[label]['b_range_10pct']} within 10% of the best; "
              f"spread at (a,b)=(0.5,1): {s_half:.3f}, at (0,1): {s_zero:.3f}")
    json.dump(res, open(os.path.join(OUT, "leakage_collapse2.json"), "w"), indent=1)
    print("wrote leakage_collapse2.json")


def exchange_trace(label="accelerator n=4", eps_list=(0.0, 0.001, 0.01), N=40000, T=10000, W=64, seed=21):
    """Direct look at the exchange: for points regular at eps = 0 (both 2D projections survive T steps), follow the
    coupled orbit and record, for each subsystem, the scaled squared distance from the current orbit point,
    rho_j^2 = (dtheta_j / w_theta)^2 + (dp_j / w_p)^2, averaged over windows of W iterates of M^q (a proxy of the
    subsystem's action; rank-equivalent to the enclosed area, Spearman >= 0.997 in resonance_analysis.exchange).
    Exchange of action at fixed total predicts, for orbits that are eventually lost: anti-correlated window-to-window
    changes of the two subsystems, a sum that varies much less than the difference, and an oscillation of the
    difference at the beat period q / |nu_s - nu_a|."""
    from phase3_census import islets
    from islets4d import orbit_path, block_traces
    from resonance_analysis import _setup, survive_2d, nu_of
    from islets4d import _inside, wrap, TWO_PI
    cen = {r["family"] + " " + r["label"]: r for r in json.load(open(os.path.join(OUT, "census.json")))["islets"]}
    isl_all = islets()
    i = [j for j, s in enumerate(isl_all) if s["family"] + " " + s["label"] == label][0]
    # repository version: the K of the leakage runs, i.e. the census peak before the re-measurement (K_peak_v1, see
    # 06_4D_islets_windows_census/README.md); the stored trace was computed there
    K = cen[label].get("K_peak_v1", cen[label]["K_peak"])
    isl, path, (c, w, oth) = _setup(i, K)
    q = isl["q"]
    rng = np.random.default_rng(seed)
    u = rng.uniform(-1, 1, (N, 4))
    t1 = (c[0][0] + u[:, 0] * w[0][0]) % TWO_PI
    p1 = (c[0][1] + u[:, 1] * w[0][1]) % TWO_PI
    t2 = (c[0][0] + u[:, 2] * w[0][0]) % TWO_PI
    p2 = (c[0][1] + u[:, 3] * w[0][1]) % TWO_PI
    reg = survive_2d(t1, p1, c, w, K, q, T, oth) & survive_2d(t2, p2, c, w, K, q, T, oth)
    sel = np.nonzero(reg)[0]
    from islets4d import orbit_at
    x = orbit_at(path, K, q)
    out = dict(label=label, K=K, q=q, N=N, T=T, W=W, n_reg0=int(sel.size), eps={})
    print(f"== {label} at K = {K:.5f}: {sel.size} points regular at eps = 0")
    for eps in eps_list:
        ts, ta = block_traces(x, K, q, eps)
        Tb = q / abs(float(nu_of(ts)) - float(nu_of(ta))) if eps > 0 else float("inf")
        a1, b1, a2, b2 = t1[sel].copy(), p1[sel].copy(), t2[sel].copy(), p2[sel].copy()
        n = sel.size
        alive = np.ones(n, dtype=bool)
        esc = np.full(n, T + 1)
        nwin = T // (q * W)
        S1 = np.full((nwin, n), np.nan)
        S2 = np.full((nwin, n), np.nan)
        acc1 = np.zeros(n)
        acc2 = np.zeros(n)
        cnt = 0
        for s in range(1, T + 1):
            cp = eps * np.sin(a1 - a2)
            b1 = (b1 + K * np.sin(a1) + cp) % TWO_PI
            b2 = (b2 + K * np.sin(a2) - cp) % TWO_PI
            a1 = (a1 + b1) % TWO_PI
            a2 = (a2 + b2) % TWO_PI
            k = s % q
            ok = _inside(a1, b1, c[k], w[k]) & _inside(a2, b2, c[k], w[k])
            newly = alive & ~ok
            esc[newly] = s
            alive &= ok
            if k == 0:
                acc1 += (wrap(a1 - c[0][0]) / w[0][0]) ** 2 + (wrap(b1 - c[0][1]) / w[0][1]) ** 2
                acc2 += (wrap(a2 - c[0][0]) / w[0][0]) ** 2 + (wrap(b2 - c[0][1]) / w[0][1]) ** 2
                cnt += 1
                if cnt == W:
                    j = s // (q * W) - 1
                    if j < nwin:
                        S1[j, alive] = acc1[alive] / W
                        S2[j, alive] = acc2[alive] / W
                    acc1[:] = 0
                    acc2[:] = 0
                    cnt = 0
        lost = esc <= T
        # statistics over lost orbits with at least 6 complete windows before escape
        corr, ratio, per = [], [], []
        for m in np.nonzero(lost)[0]:
            s1, s2 = S1[:, m], S2[:, m]
            ok = np.isfinite(s1) & np.isfinite(s2)
            if ok.sum() < 6:
                continue
            s1, s2 = s1[ok], s2[ok]
            d1, d2 = np.diff(s1), np.diff(s2)
            if np.std(d1) > 0 and np.std(d2) > 0:
                corr.append(np.corrcoef(d1, d2)[0, 1])
            ratio.append(np.std(s1 + s2) / max(np.std(s1 - s2), 1e-12))
            diff = s1 - s2 - np.mean(s1 - s2)
            zc = np.nonzero(np.diff(np.sign(diff)) != 0)[0]
            if len(zc) >= 2:
                per.append(2 * np.mean(np.diff(zc)) * q * W)        # full period from half-period spacing
        # same statistics for surviving orbits (all windows)
        corr_s, ratio_s = [], []
        for m in np.nonzero(~lost)[0][:2000]:
            s1, s2 = S1[:, m], S2[:, m]
            d1, d2 = np.diff(s1), np.diff(s2)
            if np.std(d1) > 0 and np.std(d2) > 0:
                corr_s.append(np.corrcoef(d1, d2)[0, 1])
            ratio_s.append(np.std(s1 + s2) / max(np.std(s1 - s2), 1e-12))
        # dominant period of the exchange from the mean power spectrum of s1 - s2 over survivors (complete series)
        surv = np.nonzero(~lost)[0]
        spec_period = float("nan")
        if surv.size >= 20 and eps > 0:
            D = S1[:, surv] - S2[:, surv]
            D = D - D.mean(axis=0)
            P = np.mean(np.abs(np.fft.rfft(D * np.hanning(D.shape[0])[:, None], axis=0)) ** 2, axis=1)
            f = np.fft.rfftfreq(D.shape[0], d=q * W)          # cycles per map step
            jpk = 1 + int(np.argmax(P[1:]))
            spec_period = float(1 / f[jpk])
            out.setdefault("spectra", {})[str(eps)] = dict(freq=f.tolist(), power=P.tolist())
        line = dict(beat=Tb, n_lost=int(lost.sum()), n_analysed=len(ratio), spectral_period_survivors=spec_period,
                    median_corr_lost=float(np.median(corr)) if corr else float("nan"),
                    median_sum_over_diff_lost=float(np.median(ratio)) if ratio else float("nan"),
                    median_period_lost=float(np.median(per)) if per else float("nan"),
                    median_corr_surv=float(np.median(corr_s)) if corr_s else float("nan"),
                    median_sum_over_diff_surv=float(np.median(ratio_s)) if ratio_s else float("nan"))
        out["eps"][str(eps)] = line
        print(f"   eps={eps:<6}: lost {lost.sum()} of {n}; lost orbits ({len(ratio)} with >= 6 windows): median "
              f"corr(d s1, d s2) = {line['median_corr_lost']:+.2f}, median std(sum)/std(diff) = "
              f"{line['median_sum_over_diff_lost']:.2f}, median oscillation period of s1 - s2 = "
              f"{line['median_period_lost']:.0f} steps (beat period {Tb:.0f}) | survivors: corr "
              f"{line['median_corr_surv']:+.2f}, std(sum)/std(diff) {line['median_sum_over_diff_surv']:.2f}, "
              f"spectral period of s1 - s2 {spec_period:.0f} steps")
    return out


def exchange_traces():
    res = [exchange_trace("accelerator n=4"), exchange_trace("type II K_i=24.81")]
    json.dump(res, open(os.path.join(OUT, "leakage_exchange_trace.json"), "w"), indent=1)
    print("wrote leakage_exchange_trace.json")


if __name__ == "__main__":
    {"timescale": timescale, "collapse": collapse, "collapse2": collapse2,
     "exchange_traces": exchange_traces}[sys.argv[1] if len(sys.argv) > 1 else "timescale"]()
