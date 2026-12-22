"""
Phase 4: Fig. 11 (leakage) with a simpler panel (c). The top row and panels (a), (b) are those of
phase3_figures.leakage_figure (same code and data); panel (c) shows, for each of the two windows of the late-loss
test, the median over the four copies followed to 1e8 and their range instead of eight separate lines.

    python p4_fig_leakage.py      # -> results/coupled_maps_4D/p4_fig_leakage.png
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
from phase3_figures import OUT, MARK, LS, FAM_STYLE  # noqa: E402,F401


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
    # (c) late loss per decade (Nekhoroshev test), group A, drawn as the median over the four copies (line) and their
    # range (band) for each window -- [1e2, 1e3] T_b (filled circles, solid) and 1e7 -> 1e8 (open squares, dashed) --
    # instead of one line per copy and window (p3_fig_leakage.png); group C (1e8 -> 1e9) as stars. Rates <= 0 cannot
    # be shown on the logarithmic axis and are left out of the median and range (one value: type II, eps = 0.3,
    # [1e2, 1e3] T_b).
    ax = axes[1, 2]
    YMIN = 2e-3
    KEYS = ("accelerator n=4|100000000", "accelerator n=12|100000000", "type II K_i=24.81|100000000",
            "type I K_i=21.90|100000000")
    R5 = rep.get("R5", {})
    for iv, ls, mk, mfc, col, what in (("Tb1e2->Tb1e3", "-", "o", "0.15", "0.15", r"$[10^2, 10^3]\,T_b$"),
                                       ("1e+07->1e+08", "--", "s", "white", "tab:blue", r"$T = 10^7 \to 10^8$")):
        per = {}
        for key in KEYS:
            d = R5.get(key)
            if not d:
                continue
            for x in d["rows"]:
                if iv in x and x[iv]["rate"] > 0:
                    per.setdefault(x["eps"], []).append(x[iv]["rate"])
        es = sorted(e for e in per if len(per[e]) >= 3)
        med = np.array([np.median(per[e]) for e in es])
        lo = np.array([min(per[e]) for e in es])
        hi = np.array([max(per[e]) for e in es])
        ax.fill_between(es, lo, hi, color=col, alpha=0.15, lw=0)
        ax.plot(es, med, ls=ls, marker=mk, color=col, mfc=mfc, ms=5, lw=1.3,
                label=f"{what}: median of 4 copies (band: range)")
    c = R5.get("accelerator n=4|1000000000")
    if c:
        pts = [(x["eps"], x["1e+08->1e+09"]["rate"], x["1e+08->1e+09"]["se"]) for x in c["rows"] if "1e+08->1e+09" in x]
        if pts:
            e, r_, s = map(np.array, zip(*pts))
            ax.errorbar(e, r_, yerr=s, marker="*", ls="none", color="tab:red", ms=10, capsize=2,
                        label=r"accel. $n = 4$, $T = 10^8 \to 10^9$")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"$\epsilon$")
    ax.set_ylabel(r"loss per decade, $1 - L(10T)/L(T)$")
    ax.set_title("(c) late loss per decade of $T$", fontsize=10)
    ax.grid(alpha=0.3, which="both")
    ax.set_ylim(YMIN, 1)
    ax.legend(fontsize=7, loc="upper left")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "p4_fig_leakage.png"), dpi=140)
    plt.close(fig)



if __name__ == "__main__":
    leakage_figure()
