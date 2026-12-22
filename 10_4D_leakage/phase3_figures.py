"""
Article figures for Sect. 6 from the Phase 3 results (RESULTS_REGISTRY.md B8); every series has its own marker and
line style besides its colour (black-and-white reading). Only stored results are read.

  p3_fig_leakage.png   top: L(T) to 1e8 (group A; group C to 1e9 for accelerator n = 4) for one copy of each
                       family at several eps; bottom: (a) L(1e6) of every copy against K_i at eps = 0.01 and 0.1
                       (group D), (b) alpha(T) per family (group D, all copies; groups B and A for T > 1e6),
                       (c) late loss per decade against eps (Nekhoroshev test): group A in the decade
                       [1e2, 1e3] T_b and from 1e7 to 1e8 steps, group C from 1e8 to 1e9
  p3_fig_freq.png      frequency analysis (phase3_freq.py): (a) nu_1 against nu_2 at T = 1e3 by fate
                       (accelerator n = 4, eps = 0.01), (b) own exchange period / central beat period against the
                       total action, (c) local frequency drift at T = 1e3 of surviving and later-lost orbits

    python phase3_figures.py
"""
import os, sys  # noqa: E401  -- repository paths, see project_paths.py at the repository root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from project_paths import R2D, R4D  # noqa: E402,F401
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
OUT = R4D
MARK = ["o", "s", "^", "D", "v", "P", "X", "*"]
LS = ["-", "--", "-.", ":", (0, (5, 1)), (0, (3, 1, 1, 1, 1, 1))]
FAM_STYLE = {"accelerator": dict(marker="o", ls="-", color="tab:red"),
             "type II": dict(marker="s", ls="--", color="tab:green", mfc="white"),
             "type I": dict(marker="^", ls="-.", color="tab:blue", mfc="white")}


def leakage_figure():
    from phase3_leak_report import load, ctrl, Lcurve, L_at, ki
    rows, by = load()
    rep = json.load(open(os.path.join(OUT, "p3_leak_report.json")))
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    # top row: long runs
    tops = [("accelerator n=4", "accelerator mode $n = 4$"), ("type II K_i=24.81", "type II, $K_i = 24.81$"),
            ("type I K_i=21.90", "type I, $K_i = 21.90$")]
    eps_show = [1e-4, 1e-3, 0.01, 0.1]
    # dotted lines are reserved for the runs to 1e9 (group C), so eps = 0.1 is drawn dash-dot-dot
    TOP_LS = ["-", "--", "-.", (0, (3, 1, 1, 1, 1, 1))]
    cmap = plt.get_cmap("viridis")
    for ax, (lab, title) in zip(axes[0], tops):
        any_ = False
        for k, e in enumerate(eps_show):
            for Tm, N, lw in ((100_000_000, 50_000, 1.3), (1_000_000_000, 10_000, 0.9)):
                r = by.get((lab, e, Tm, N))
                if r is None or ctrl(by, r) is None:
                    continue
                T, L = Lcurve(r, ctrl(by, r))
                ax.semilogx(T, L, color=cmap(k / (len(eps_show) - 1)), ls=TOP_LS[k] if Tm < 1e9 else ":", lw=lw,
                            marker=MARK[k], ms=3.5, markevery=max(1, len(T) // 7),
                            label=f"ε = {e:g}" + ("" if Tm < 1e9 else " (10⁹ steps, 10⁴ points)"))
                any_ = True
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("T (steps)")
        ax.set_ylabel("coupling-induced survival L(T)")
        ax.grid(alpha=0.3, which="both")
        if any_:
            lo, hi = ax.get_ylim()
            ax.set_ylim(lo - 0.3 * (hi - lo), hi)       # room for the legend below the curves
            ax.legend(fontsize=7, loc="lower left", ncol=2)
    # (a) copies
    ax = axes[1, 0]
    D = [r for r in rows if r["T_max"] == 1_000_000 and r["N"] == 100_000 and r["eps"] > 0]
    for fam, st in FAM_STYLE.items():
        for e, ls in ((0.01, "-"), (0.1, ":")):
            rr = sorted([r for r in D if r["family"] == fam and r["eps"] == e and ctrl(by, r)], key=lambda r: ki(r["label"]))
            if not rr:
                continue
            ax.plot([ki(r["label"]) for r in rr], [L_at(r, ctrl(by, r), 1e6) for r in rr], marker=st["marker"],
                    ls=ls, color=st["color"], mfc=st.get("mfc"), ms=4.5, lw=1, label=f"{fam}, ε = {e:g}")
    ax.set_xlabel("$K_i$ (copy)")
    ax.set_ylabel("$L(10^6)$")
    ax.set_title("(a) every copy of each family", fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, ncol=2)
    # (b) alpha(T)
    ax = axes[1, 1]
    for fam, st in FAM_STYLE.items():
        f = rep["R4"].get(fam, {})
        pts = [(float(T), v["alpha"], v["se"]) for T, v in f.get("all", {}).items() if v]
        if pts:
            T, a, s = map(np.array, zip(*sorted(pts)))
            ax.errorbar(T, a, yerr=s, marker=st["marker"], ls=st["ls"], color=st["color"], mfc=st.get("mfc"), ms=5,
                        capsize=2, lw=1, label=f"{fam}, all copies (T ≤ 10⁶)")
        for name, extra in (("B_copies", dict(alpha=0.6, ms=4)), ("A_copies", dict(alpha=0.9, ms=6))):
            g = f.get(name)
            if not g:
                continue
            pts = [(float(T), v["alpha"], v["se"]) for T, v in g.items() if isinstance(v, dict) and v and float(T) > 1e6]
            if pts:
                T, a, s = map(np.array, zip(*sorted(pts)))
                nc = len(g.get("labels", []))
                ax.errorbar(T, a, yerr=s, marker=st["marker"], ls="none", color=st["color"], mfc="white",
                            capsize=2, label=f"{fam}, {nc} cop{'y' if nc == 1 else 'ies'} to 10{'⁷' if name == 'B_copies' else '⁸'}",
                            **extra)
    ax.set_xscale("log")
    ax.set_xlabel("T (steps)")
    ax.set_ylabel(r"$\alpha(T)$ in $1 - L \propto \epsilon^{\alpha}$")
    ax.set_title(r"(b) effective exponent ($10^{-4} \leq \epsilon \leq 3\times10^{-3}$)", fontsize=10)
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=6)
    # (c) late loss per decade (Nekhoroshev test), group A: at fixed multiples of the beat period ([1e2, 1e3] T_b,
    # filled markers, solid) and at fixed T (1e7 -> 1e8, open markers, dashed); group C (1e8 -> 1e9) as stars.
    # Rates <= 0 cannot be shown on the logarithmic axis (one point: type II, eps = 0.3, [1e2, 1e3] T_b).
    ax = axes[1, 2]
    YMIN = 2e-3
    COPY = {"accelerator n=4|100000000": ("accel. $n = 4$", "o", "tab:red"),
            "accelerator n=12|100000000": ("accel. $n = 12$", "D", "darkred"),
            "type II K_i=24.81|100000000": ("type II $K_i = 24.81$", "s", "tab:green"),
            "type I K_i=21.90|100000000": ("type I $K_i = 21.90$", "^", "tab:blue")}
    R5 = rep.get("R5", {})
    for key, (name, mk, col) in COPY.items():
        d = R5.get(key)
        if not d:
            continue
        for iv, ls, filled, what in (("Tb1e2->Tb1e3", "-", True, r"$[10^2, 10^3]\,T_b$"),
                                     ("1e+07->1e+08", "--", False, r"$10^7 \to 10^8$")):
            pts = [(x["eps"], x[iv]["rate"], x[iv]["se"]) for x in d["rows"] if iv in x and x[iv]["rate"] > 0]
            if not pts:
                continue
            e, r_, s = map(np.array, zip(*pts))
            # lower error bars end at the bottom of the axis (YMIN) when the rate is within an error of 0
            ax.errorbar(e, r_, yerr=[np.minimum(s, r_ - 0.999 * YMIN), s], marker=mk, ls=ls, color=col,
                        mfc=col if filled else "white", ms=4, capsize=2, lw=0.9, label=f"{name}, {what}")
    c = R5.get("accelerator n=4|1000000000")
    if c:
        pts = [(x["eps"], x["1e+08->1e+09"]["rate"], x["1e+08->1e+09"]["se"]) for x in c["rows"] if "1e+08->1e+09" in x]
        if pts:
            e, r_, s = map(np.array, zip(*pts))
            ax.errorbar(e, r_, yerr=s, marker="*", ls="none", color="tab:red", ms=9, capsize=2,
                        label=r"accel. $n = 4$, $10^8 \to 10^9$")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"$\epsilon$")
    ax.set_ylabel(r"loss per decade, $1 - L(10T)/L(T)$")
    ax.set_title("(c) late loss per decade of $T$", fontsize=10)
    ax.grid(alpha=0.3, which="both")
    ax.set_ylim(YMIN, 2)
    ax.legend(fontsize=5.5, ncol=2, loc="upper left")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "p3_fig_leakage.png"), dpi=140)
    plt.close(fig)


def freq_figure():
    path = os.path.join(OUT, "p3_freq.jsonl")
    if not os.path.exists(path):
        return
    import phase3_freq_report as R
    results = []
    for r, d in R.load():
        x = R.analyse(r, d)
        x["nu_c"] = r["nu_s_central"]
        results.append(x)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    x = next((y for y in results if y["label"] == "accelerator n=4" and abs(y["eps"] - 0.01) < 1e-9), None)
    if x is not None:
        a = x["_arrays"]
        s = R.orient(np.concatenate([a["nu1"], a["nu2"]]), x["nu_c"])
        n1, n2 = (s * a["nu1"]) % 1.0, (s * a["nu2"]) % 1.0
        ok = np.isfinite(n1) & np.isfinite(n2)
        style = [("survive", "o", "tab:blue", None, "survives 10⁷"), ("lost_1e7", "^", "tab:red", "white", "lost 10⁶–10⁷"),
                 ("lost_1e6", "s", "tab:orange", "white", "lost 10⁴–10⁶")]
        for f, mk, col, mfc, lab in style:
            m = ok & (a["fate"] == f)
            axes[0].plot(n1[m], n2[m], mk, ms=2.8, color=col, mfc=mfc, alpha=0.8, label=f"{lab} ({m.sum()})")
        allv = np.concatenate([n1[ok], n2[ok]])
        med, iqr = np.median(allv), np.subtract(*np.percentile(allv, [75, 25]))
        core = allv[np.abs(allv - med) <= 8 * max(iqr, 1e-4)]       # drop the few orbits near zero amplitude
        lo, hi = np.percentile(core, [0.5, 99.5])
        pad = 0.05 * (hi - lo)
        R.resonance_lines(axes[0], lo - pad, hi + pad)
        axes[0].set_xlim(lo - pad, hi + pad)
        axes[0].set_ylim(lo - pad, hi + pad)
        axes[0].set_xlabel(r"$\nu_1$ (map 1)")
        axes[0].set_ylabel(r"$\nu_2$ (map 2)")
        axes[0].set_title(r"(a) rotation numbers at $T = 10^3$, accelerator mode $n = 4$, $\epsilon = 0.01$", fontsize=9)
        axes[0].legend(fontsize=7, loc="upper left")
    # unlocked orbits only at eps >= 0.01: at eps <= 3e-3 their weak exchange signal is not dominated by their beat,
    # so it defines no period (RESULTS_REGISTRY.md B8, frequency analysis E1)
    first_unlocked = True
    for k, y in enumerate(sorted([y for y in results if y["label"] == "accelerator n=4"], key=lambda y: y["eps"])):
        a = y["_arrays"]
        m = (a["fate"] == "survive") & np.isfinite(a["T_ex"])
        axes[1].plot(a["tot"][m & a["locked"]], a["T_ex"][m & a["locked"]] / y["T_b"], MARK[k], ms=2.5, mfc="none",
                     label=f"ε = {y['eps']:g}, locked")
        if y["eps"] >= 0.01 - 1e-12 and (m & ~a["locked"]).any():
            axes[1].plot(a["tot"][m & ~a["locked"]], a["T_ex"][m & ~a["locked"]] / y["T_b"], MARK[k], ms=2.5, color="0.6",
                         label="unlocked, ε ≥ 0.01 (grey)" if first_unlocked else None)
            first_unlocked = False
    axes[1].axhline(1, color="k", lw=0.7, ls="--")
    axes[1].set_yscale("log")
    axes[1].set_xlabel(r"total action proxy $|d_1|^2 + |d_2|^2$ at $T = 10^3$")
    axes[1].set_ylabel("own exchange period / central beat period")
    axes[1].set_title("(b) exchange period of surviving orbits, accelerator mode $n = 4$", fontsize=9)
    axes[1].grid(alpha=0.3, which="both")
    axes[1].legend(fontsize=6)
    for k, y in enumerate(sorted(results, key=lambda y: (y["label"], y["eps"]))):
        if abs(y["eps"] - 0.01) > 1e-9:
            continue
        a = y["_arrays"]
        for f, ls in (("survive", "-"), ("lost_1e7", "--")):
            v = (a["fate"] == f) & np.isfinite(a["loc"][:, 0])
            if v.sum() < 5:
                continue
            d = np.sort(np.maximum(a["loc"][v, 0], 1e-16))
            name = y["label"].replace("accelerator n=", "accelerator $n = ").replace("type II K_i=", "type II $K_i = ") \
                .replace("type I K_i=", "type I $K_i = ") + "$"
            axes[2].plot(d, np.arange(1, d.size + 1) / d.size, ls=ls, color=FAM_STYLE[
                "type I" if y["label"].startswith("type I ") else "type II" if y["label"].startswith("type II") else "accelerator"]["color"],
                label=f"{name}: {'survives 10⁷' if f == 'survive' else 'lost 10⁶–10⁷'} ({v.sum()})")
    axes[2].axvline(1e-6, color="k", lw=0.6, ls=":")
    axes[2].set_xscale("log")
    axes[2].set_xlabel("local frequency drift at T = 10³")
    axes[2].set_ylabel("cumulative fraction")
    axes[2].set_title(r"(c) regularity at $T = 10^3$ ($\epsilon = 0.01$)", fontsize=9)
    axes[2].grid(alpha=0.3, which="both")
    axes[2].legend(fontsize=6)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "p3_fig_freq.png"), dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    leakage_figure()
    freq_figure()
    print("written: p3_fig_leakage.png" + (", p3_fig_freq.png" if os.path.exists(os.path.join(OUT, "p3_freq.jsonl")) else ""))
