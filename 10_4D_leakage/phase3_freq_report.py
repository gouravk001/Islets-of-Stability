"""
Report of the frequency analysis (phase3_freq.py; RESULTS_REGISTRY.md B8, items 2 and 3).

Per islet and eps, from p3_freq/<islet>__<eps>.npz (orbits inside at T = 1e3; fates up to 1e7):
  E1 exchange: own exchange period T_ex (main frequency of the relative action difference over ~200 central beat
     periods) in units of the central beat period T_b = q/|nu_s - nu_a|, separately for orbits phase-locked in the
     1:1 resonance (|nu_1 - nu_2| < 1e-6 in the first window) and unlocked ones; for unlocked orbits the check
     T_ex = q / |nu_1 - nu_2| (beating of the two subsystems); for locked orbits the dependence of T_ex on the total
     action (E1 + E2 at T = 1e3; the libration period should tend to T_b at small amplitude)
  E2 fate against frequency: share of locked orbits among the lost and the surviving ones; |nu_1 - nu_2|
  E3 drift: local drift (two consecutive 16384-sample windows, the regularity criterion of App. A) and long-time
     drift (window at T against the window at 1e3) for orbits that survive to 1e7 and for orbits lost later
     (in particular those lost between 1e6 and 1e7, the slow tail): is the slow tail made of orbits that were
     already chaotic at T = 1e3, or of regular orbits that drift?
  E4 loss time of the slow-tail orbits in units of their own exchange period
Figures: p3_freq_map.png (nu_1 against nu_2 at T = 1e3, by fate, with the resonance lines m_1 nu_1 + m_2 nu_2 = k of
order <= 5 that cross the plotted range), p3_freq_exchange.png, p3_freq_drift.png.

    python phase3_freq_report.py     # -> results/coupled_maps_4D/p3_freq_report.json and figures
"""
import os, sys  # noqa: E401  -- repository paths, see project_paths.py at the repository root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from project_paths import R2D, R4D  # noqa: E402,F401
import json
import os
import sys
from math import gcd

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
OUT = R4D
RUN = os.path.join(OUT, "p3_freq.jsonl")
NPZ = os.path.join(OUT, "p3_freq")
REPORT = os.path.join(OUT, "p3_freq_report.json")
T0, T_END = 1_000, 10_000_000


def _circ(a, b):
    d = np.abs(a - b) % 1.0
    return np.minimum(d, 1.0 - d)


def q3(x):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    return np.percentile(x, [25, 50, 75]).round(4).tolist() if x.size else None


def load():
    rows = [json.loads(l) for l in open(RUN)]
    out = []
    for r in rows:
        f = os.path.join(NPZ, f"{r['label'].replace(' ', '_').replace('=', '')}__{r['eps']:g}.npz")
        d = dict(np.load(f))
        out.append((r, d))
    return out


def orient(nu, nu_c):
    """Sign for display: main_frequency returns [-1/2, 1/2); the map shows s nu mod 1 on the branch below 1/2 where
    possible (s = -1 if the median of nu mod 1 exceeds 1/2). The resonance lines m1 nu1 + m2 nu2 = k map onto
    resonance lines under nu -> 1 - nu, so the choice does not change the picture."""
    v = nu[np.isfinite(nu)] % 1.0
    return -1 if v.size and np.median(v) > 0.5 else 1


def analyse(r, d):
    q = int(d["q"])
    lost = d["lost"][d["sel"]]
    nu = d["nu"]
    fex, cyc, amp, act0 = d["fex"], d["cycles"], d["amp"], d["act0"]
    T_b = r["T_b"]
    T_ex = np.where(cyc >= 2, q / fex, np.nan)
    nu1, nu2 = nu[:, 0, 0, 2], nu[:, 0, 0, 3]
    dnu = _circ(nu1, nu2)
    locked = dnu < 1e-6
    fate = np.select([lost <= 1e4, lost <= 1e6, lost <= T_END], ["lost_1e4", "lost_1e6", "lost_1e7"], "survive")
    rec_end = T0 + int(r["record_steps"])
    res = dict(label=r["label"], eps=r["eps"], q=q, T_b=T_b, B=r["B"], record_steps=r["record_steps"],
               n_inside_T0=int(lost.size), n_fate={f: int((fate == f).sum()) for f in ("lost_1e4", "lost_1e6", "lost_1e7", "survive")})
    # E1
    e1 = {}
    for name, m in (("survive", fate == "survive"), ("lost_after_record", (lost > rec_end) & (lost <= T_END))):
        e1[name] = dict(locked=dict(n=int((m & locked & np.isfinite(T_ex)).sum()), T_ex_over_T_b=q3(T_ex[m & locked] / T_b)),
                        unlocked=dict(n=int((m & ~locked & np.isfinite(T_ex)).sum()), T_ex_over_T_b=q3(T_ex[m & ~locked] / T_b)),
                        amp_locked=q3(amp[m & locked]), amp_unlocked=q3(amp[m & ~locked]))
    un = ~locked & np.isfinite(T_ex) & np.isfinite(dnu)
    e1["unlocked_T_ex_times_dnu_over_q"] = q3(T_ex[un] * dnu[un] / q)
    lk = locked & np.isfinite(T_ex) & (fate == "survive")
    if lk.sum() >= 10:
        from scipy.stats import spearmanr
        tot = act0[:, 0] + act0[:, 1]
        e1["locked_survivors_spearman_Tex_vs_total_action"] = float(spearmanr(T_ex[lk], tot[lk]).correlation)
        inner = lk & (tot <= np.percentile(tot[lk], 10))
        e1["locked_survivors_inner10pct_T_ex_over_T_b"] = q3(T_ex[inner] / T_b)
        e1["locked_survivors_max_T_ex_over_T_b"] = float(np.nanmax(T_ex[lk] / T_b))
    res["E1_exchange"] = e1
    # E2
    res["E2_fate_vs_locking"] = {f: dict(n=int((fate == f).sum()),
                                         frac_locked=float(locked[(fate == f) & np.isfinite(dnu)].mean()) if ((fate == f) & np.isfinite(dnu)).any() else None,
                                         dnu_quartiles=q3(dnu[fate == f]))
                                 for f in ("lost_1e6", "lost_1e7", "survive")}
    # E3: local drift in window k, long drift (window k vs window 0)
    loc = np.maximum(_circ(nu[:, :, 0, 0], nu[:, :, 1, 0]), _circ(nu[:, :, 0, 1], nu[:, :, 1, 1]))
    lng = np.maximum(_circ(nu[:, :, 0, 0], nu[:, [0], 0, 0]), _circ(nu[:, :, 0, 1], nu[:, [0], 0, 1]))
    starts = [int(x) for x in d["window_starts"]]
    e3 = {}
    for f in ("lost_1e6", "lost_1e7", "survive"):
        m = fate == f
        e3[f] = {}
        for k, Tk in enumerate(starts):
            v = m & np.isfinite(loc[:, k])
            if not v.any():
                continue
            e3[f][str(Tk)] = dict(n=int(v.sum()), local_median=float(np.median(loc[v, k])),
                                  frac_local_regular=float((loc[v, k] < 1e-6).mean()),
                                  long_median=float(np.nanmedian(lng[v, k])) if k and np.isfinite(lng[v, k]).any() else None,
                                  frac_long_gt_1e4=float((lng[v, k][np.isfinite(lng[v, k])] > 1e-4).mean())
                                  if k and np.isfinite(lng[v, k]).any() else None)
    res["E3_drift"] = e3
    # E4: slow tail in own exchange periods
    st = (lost > max(1e6, rec_end)) & (lost <= T_END) & np.isfinite(T_ex)
    res["E4_slow_tail_cycles"] = dict(n=int(st.sum()), loss_time_over_T_ex=q3((lost[st] - T0) / T_ex[st]),
                                      loss_time_over_T_b=q3((lost[st] - T0) / T_b))
    res["_arrays"] = dict(nu1=nu1, nu2=nu2, fate=fate, locked=locked, T_ex=T_ex, tot=act0[:, 0] + act0[:, 1], loc=loc, lng=lng)
    return res


def resonance_lines(ax, lo, hi, order=5):
    xs = np.linspace(lo, hi, 2)
    for m1 in range(0, order + 1):
        for m2 in range(-order, order + 1):
            if m1 == 0 and m2 <= 0 or abs(m1) + abs(m2) > order or (m1, m2) == (0, 0):
                continue
            for k in range(-order, order + 1):
                if gcd(gcd(m1, abs(m2)), abs(k)) != 1:
                    continue
                if m2 == 0:
                    x = k / m1
                    if lo < x < hi:
                        ax.axvline(x, color="0.6", lw=0.5, ls=":")
                    continue
                y = (k - m1 * xs) / m2
                if ((y > lo) & (y < hi)).any() or (np.sign(y[0] - lo) != np.sign(y[1] - lo)):
                    ax.plot(xs, y, color="0.6" if (m1, m2) != (1, -1) else "k", lw=0.5 if (m1, m2) != (1, -1) else 0.8,
                            ls=":" if (m1, m2) != (1, -1) else "--")


def figures(results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sel = [x for x in results if abs(x["eps"] - 0.01) < 1e-9]
    if sel:
        fig, axes = plt.subplots(1, len(sel), figsize=(5.2 * len(sel), 4.8), squeeze=False)
        style = dict(survive=("o", "tab:blue", "survives 10⁷"), lost_1e7=("^", "tab:red", "lost 10⁶–10⁷"),
                     lost_1e6=("s", "tab:orange", "lost 10⁴–10⁶"), lost_1e4=("x", "0.5", "lost before 10⁴"))
        for ax, x in zip(axes[0], sel):
            a = x["_arrays"]
            s = orient(np.concatenate([a["nu1"], a["nu2"]]), x["nu_c"])
            n1, n2 = (s * a["nu1"]) % 1.0, (s * a["nu2"]) % 1.0
            ok = np.isfinite(n1) & np.isfinite(n2)
            allv = np.concatenate([n1[ok], n2[ok]])
            med, iqr = np.median(allv), np.subtract(*np.percentile(allv, [75, 25]))
            core = allv[np.abs(allv - med) <= 8 * max(iqr, 1e-4)]       # drop the few orbits near zero amplitude
            lo, hi = np.percentile(core, [0.5, 99.5])
            pad = 0.05 * (hi - lo)
            for f, (mk, col, lab) in style.items():
                m = ok & (a["fate"] == f)
                ax.plot(n1[m], n2[m], mk, ms=2.5, color=col, alpha=0.7, label=f"{lab} ({m.sum()})", mfc="none" if mk in "s^" else None)
            resonance_lines(ax, lo - pad, hi + pad)
            ax.set_xlim(lo - pad, hi + pad)
            ax.set_ylim(lo - pad, hi + pad)
            ax.set_xlabel("ν₁ (rotation number of map 1, per M^q)")
            ax.set_ylabel("ν₂")
            ax.set_title(f"{x['label']}, ε = 0.01, window at T = 10³", fontsize=9)
            ax.legend(fontsize=6, loc="upper left")
        plt.tight_layout()
        plt.savefig(os.path.join(OUT, "p3_freq_map.png"), dpi=140)
        plt.close(fig)
    labs = sorted({x["label"] for x in results})
    fig, axes = plt.subplots(2, len(labs), figsize=(5 * len(labs), 8), squeeze=False)
    for j, lab in enumerate(labs):
        rr = sorted([x for x in results if x["label"] == lab], key=lambda x: x["eps"])
        for k, x in enumerate(rr):
            a = x["_arrays"]
            m = (a["fate"] == "survive") & np.isfinite(a["T_ex"])
            axes[0, j].plot(a["tot"][m & a["locked"]], a["T_ex"][m & a["locked"]] / x["T_b"], ".", ms=2,
                            label=f"ε = {x['eps']:g} locked")
            axes[0, j].plot(a["tot"][m & ~a["locked"]], a["T_ex"][m & ~a["locked"]] / x["T_b"], "x", ms=2,
                            label=f"ε = {x['eps']:g} unlocked")
        axes[0, j].set_yscale("log")
        axes[0, j].set_xlabel("total action proxy |d₁|² + |d₂|² at T = 10³")
        axes[0, j].set_ylabel("own exchange period / central beat period")
        axes[0, j].set_title(lab, fontsize=9)
        axes[0, j].grid(alpha=0.3, which="both")
        axes[0, j].legend(fontsize=5, ncol=2)
        x = next((y for y in rr if abs(y["eps"] - 0.01) < 1e-9), rr[-1])
        a = x["_arrays"]
        starts = list(x["E3_drift"]["survive"].keys())
        for f, mk in (("survive", "o-"), ("lost_1e7", "^--"), ("lost_1e6", "s:")):
            med = [np.nanmedian(a["loc"][(a["fate"] == f), k]) if ((a["fate"] == f) & np.isfinite(a["loc"][:, k])).any() else np.nan
                   for k in range(a["loc"].shape[1])]
            axes[1, j].semilogy(range(len(med)), med, mk, label=f)
        axes[1, j].set_xticks(range(len(starts)))
        axes[1, j].set_xticklabels(starts, fontsize=7)
        axes[1, j].set_xlabel("window start T")
        axes[1, j].set_ylabel("median local frequency drift")
        axes[1, j].set_title(f"{lab}, ε = {x['eps']:g}", fontsize=9)
        axes[1, j].grid(alpha=0.3, which="both")
        axes[1, j].legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "p3_freq_exchange_drift.png"), dpi=130)
    plt.close(fig)


def main():
    results = []
    for r, d in load():
        x = analyse(r, d)
        x["nu_c"] = r["nu_s_central"]
        results.append(x)
    figures(results)
    clean = [{k: v for k, v in x.items() if k != "_arrays"} for x in results]
    json.dump(clean, open(REPORT, "w"), indent=1)
    for x in clean:
        print(f"== {x['label']} eps {x['eps']:g}: T_b {x['T_b']:.0f}, fates {x['n_fate']}")
        print("   E1", json.dumps(x["E1_exchange"]))
        print("   E2", json.dumps(x["E2_fate_vs_locking"]))
        print("   E3", json.dumps(x["E3_drift"]))
        print("   E4", json.dumps(x["E4_slow_tail_cycles"]))


if __name__ == "__main__":
    main()
