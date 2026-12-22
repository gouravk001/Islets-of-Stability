"""
Phase 5 (presentation revision of 2026-12-21), item 4: Figs. 2, 4, 6 and 8 of the article redrawn at their printed
size, with all text at 8 pt, and saved as vector PDF.

Why: the earlier figures were drawn 10.5-16 in wide and shrunk to the text width (6.48 in, cas-sc \\textwidth =
468.33 pt), so their text printed at about 4-6 pt. Here every figure is drawn at exactly the text width (included
with width=\\textwidth, scale 1), with font sizes of 8 pt for every label, tick label, legend and title, and saved
without a tight bounding box so that the page width is the text width.

The data and the plotted quantities are those of the original scripts; the plotting code is copied from them and only
the layout, the titles, the axis labels and the legends change:
  fig2   article_figures_bw.power_laws_2d (Fig. 2): one family legend above the panels; per panel, the fitted slopes
  fig4   phase1_figures.main, first figure (Fig. 4): same layout as Fig. 2
  fig6   resonance_figure.main (Fig. 6): panels reordered to read (a) R along the window, (b) best-fit exponent p,
         (c)-(e) the three survival maps of the accelerator mode n = 8 at eps = 0.003, 0.03, 0.1
  fig8   p4_fig_leakage.leakage_figure (Fig. 8): top panels labelled (a)-(c) with one shared eps legend above them; bottom
         panels (d)-(f) (formerly (a)-(c)); one family legend for (d) and (e) below the figure; short legends in (d)-(f)
`verify` draws each original figure (savefig disabled, nothing written) and each new figure in memory and checks that
every data array plotted in a panel of the original (lines, error bars, bands, images) is plotted in the matching panel
of the new figure, value for value (legend-only proxy artists are ignored).

    python 12_figures/p5_figures.py            # -> results/coupled_maps_4D/p5_fig2_power_laws_2d.pdf, p5_fig4_..., p5_fig6_..., p5_fig8_...
    python 12_figures/p5_figures.py verify     # data of the new figures == data of the original figures

In this repository the article's versions of these four figures are drawn by p6_figures.py, which calls fig2, fig4,
fig6 and fig8 with W set to the two-column text width of the journal's layout (6.30 in); run alone, this script draws
them at the width of an earlier single-column layout (6.48 in).
"""
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from project_paths import R2D, R4D  # noqa: E402  -- puts every code folder on the import path
OUT = R4D
P1 = R2D
W = 468.3324 / 72.27                     # cas-sc \textwidth in inches (measured with tectonic, 2026-12-21)
FS = 8
RC = {"font.size": FS, "axes.titlesize": FS, "axes.labelsize": FS, "xtick.labelsize": FS, "ytick.labelsize": FS,
      "legend.fontsize": FS, "legend.title_fontsize": FS, "figure.titlesize": FS,
      "lines.linewidth": 0.9, "lines.markersize": 3.5, "axes.linewidth": 0.6, "grid.linewidth": 0.4,
      "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.minor.width": 0.4, "ytick.minor.width": 0.4,
      "xtick.major.size": 3, "ytick.major.size": 3, "xtick.minor.size": 1.8, "ytick.minor.size": 1.8,
      "legend.handlelength": 1.8, "legend.borderpad": 0.3, "legend.labelspacing": 0.2, "legend.handletextpad": 0.4,
      "legend.columnspacing": 0.9, "legend.borderaxespad": 0.3, "legend.framealpha": 0.9,
      "pdf.fonttype": 42, "ps.fonttype": 42, "axes.titlepad": 3}
plt.rcParams.update(RC)


def _save(fig, name, save):
    if save:
        p = os.path.join(OUT, name)
        fig.savefig(p)
        print("wrote", p)
        plt.close(fig)
    return fig


def _slopes_legend(ax, handles, labels, loc="upper right", room=0.7):
    if loc == "lower left":                 # make room below the data (log axis: lower the bottom by `room` decades)
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo / 10 ** room, hi)
    ax.legend(handles, [l.replace("-", "\u2212") for l in labels], title="fitted slope", loc=loc)


# ---------------------------------------------------------------- Fig. 2 (article_figures_bw.power_laws_2d)
def fig2(save=True):
    from article_figures_bw import MARK, LS
    isl = json.load(open(os.path.join(P1, "islets_final.json")))
    fits = json.load(open(os.path.join(P1, "fits.json")))
    fig, axes = plt.subplots(1, 3, figsize=(W, 2.75), layout="constrained")
    hs = [[] for _ in axes]
    fam_h = []
    for j, fam in enumerate(fits):
        rs = [r for r in isl if r.get("family") == fam and r["maxA"] > 0]
        Ki = np.array([r["Ki"] for r in rs])
        for a, (ax, key) in enumerate(zip(axes, ("dK_1pct", "maxA", "V"))):
            Y = np.array([r[key] for r in rs])
            f = fits[fam][key]
            line, = ax.loglog(Ki, Y, MARK[j], ms=3.5, mfc="white" if j % 2 else None)
            xs = np.linspace(Ki.min(), Ki.max(), 50)
            ax.loglog(xs, 10 ** f["intercept"] * xs ** f["slope"], linestyle=LS[j], lw=0.9, color=line.get_color())
            hs[a].append((Line2D([], [], marker=MARK[j], ls=LS[j], lw=0.9, ms=3.5, color=line.get_color(),
                                 mfc="white" if j % 2 else line.get_color()), f"{f['slope']:.3f}"))
        fam_h.append(hs[0][-1][0])
    for a, (ax, key, theory) in enumerate(zip(axes, (r"length $\Delta K$", r"peak area $\max A$", r"volume $V$"),
                                              (-1, -2, -3))):
        ax.set_xlabel(r"$K_i$")
        ax.set_title(f"({'abc'[a]}) {key} (expected ${theory}$)")
        ax.grid(alpha=0.3, which="both")
        _slopes_legend(ax, *zip(*hs[a]), loc="lower left" if a == 0 else "upper right", room=1.0)
    fig.legend(fam_h, list(fits), loc="outside upper center", ncol=4, frameon=False)
    return _save(fig, "p5_fig2_power_laws_2d.pdf", save)


# ---------------------------------------------------------------- Fig. 4 (phase1_figures.main, first figure)
def fig4(save=True):
    from phase1_figures import FAMS, COL, MK, LSF
    R = json.load(open(os.path.join(OUT, "p1_final.json")))
    fits = json.load(open(os.path.join(OUT, "fits.json")))
    cen = {(c["family"], c["label"]): c for c in json.load(open(os.path.join(OUT, "census.json")))["islets"] if c.get("window")}
    fig, axes = plt.subplots(1, 3, figsize=(W, 2.75), layout="constrained")
    hs = [[] for _ in axes]
    for fam in FAMS:
        d = R["sync"][fam]
        Ki = np.array(d["Ki"])
        dK = np.array([cen[(fam, lab)]["dK"] for lab in d["labels"]])
        series = (("dK", dK, fits[fam]["dK"]["slope"]), ("maxV", np.array(d["tenx"]), d["maxV4"]["value"]),
                  ("V5", np.array(d["V5_values"]), d["V5"]["value"]))
        for a, (ax, (key, y, s)) in enumerate(zip(axes, series)):
            c = np.polyfit(np.log10(Ki), np.log10(y), 1)
            ax.loglog(Ki, y, MK[fam], color=COL[fam], ms=3.5)
            xs = np.linspace(Ki.min(), Ki.max(), 50)
            ax.loglog(xs, 10 ** np.polyval(c, np.log10(xs)), linestyle=LSF[fam], lw=0.9, color=COL[fam])
            hs[a].append((Line2D([], [], marker=MK[fam], ls=LSF[fam], lw=0.9, ms=3.5, color=COL[fam]), f"{s:.3f}"))
    for a, (ax, t, th) in enumerate(zip(axes, (r"4D length $\Delta K$", r"$\max V_4$", r"$\int V_4\,dK$"),
                                        (-1, -4, -5))):
        ax.set_title(f"({'abc'[a]}) {t} (expected ${th}$)")
        ax.set_xlabel(r"$K_i$")
        ax.grid(alpha=0.3, which="both")
        _slopes_legend(ax, *zip(*hs[a]), loc="lower left" if a == 0 else "upper right")
    fig.legend([h for h, _ in hs[0]], ["accelerator modes", "type II", "type I"], loc="outside upper center", ncol=3,
               frameon=False)
    return _save(fig, "p5_fig4_power_laws_4d.pdf", save)


# ---------------------------------------------------------------- Fig. 6 (resonance_figure.main)
def fig6(save=True):
    R = OUT
    rows = [json.loads(l) for l in open(os.path.join(R, "resonance_ratio.jsonl"))]
    cen = {(r["family"], r["label"]): r for r in json.load(open(os.path.join(R, "census.json")))["islets"]}
    rot = {(r["family"], r["label"]): r for r in json.load(open(os.path.join(R, "resonance_rotation.json")))["islets"]}
    ex = json.load(open(os.path.join(R, "resonance_exchange.json")))
    shape = json.load(open(os.path.join(R, "resonance_exchange_shape.json")))

    fig = plt.figure(figsize=(W, 4.45), layout="constrained")
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.12])
    # (a) R along the window
    ax = fig.add_subplot(gs[0, :2])
    marks = {"n=2": ("o", "0.0"), "n=4": ("s", "0.35"), "n=8": ("^", "0.55"), "n=12": ("D", "0.75")}
    for lab, (m, col) in marks.items():
        rr = sorted([r for r in rows if r["family"] == "accelerator" and r["label"] == lab and r["ok"]], key=lambda r: r["K"])
        Ki = cen[("accelerator", lab)]["Ki"]
        X = np.array([(r["K"] - Ki) * Ki for r in rr])
        Rv = np.array([r["V_0.01"] / r["qa2"] for r in rr])
        E = np.array([r["err_0.01"] / r["qa2"] for r in rr])
        ax.errorbar(X, Rv, yerr=E, fmt=m + "-", color=col, mfc="white" if m != "o" else col, ms=3, lw=0.8,
                    capsize=0, label=lab.replace("=", " = "))
    rr = rot[("accelerator", "n=8")]
    for key, name in (("4,0,1", "1:4"), ("3,0,1", "1:3")):
        for x in rr["crossings"].get(key, []):
            ax.axvline(x, color="0.3", ls="--", lw=0.7)
            ax.text(x + 0.05, 1.25, name, ha="left", va="center")
    ax.set_xlabel(r"$(K - K_i)K_i$")
    ax.set_ylabel(r"$R = V_4(\epsilon)\,/\,V_4(0)$")
    ax.set_ylim(0, 1.35)
    ax.set_title(r"(a) accelerator modes, $\epsilon = 0.01$")
    ax.legend(ncol=2, loc="lower right")
    # (b) best-fit exponent p
    ax = fig.add_subplot(gs[0, 2])
    eps = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3]
    sty = {"accelerator|n=2": ("o", "0.0"), "accelerator|n=8": ("^", "0.45"), "type II|K_i=24.81": ("s", "0.0"),
           "type II|K_i=50.11": ("D", "0.45"), "type I|K_i=21.90": ("v", "0.25")}
    short = {"accelerator|n=2": "acc. $n = 2$", "accelerator|n=8": "acc. $n = 8$", "type II|K_i=24.81": "II, 24.81",
             "type II|K_i=50.11": "II, 50.11", "type I|K_i=21.90": "I, 21.90"}
    for key, (m, col) in sty.items():
        p = [shape[key][str(e)]["p_best"] for e in eps]
        ax.semilogx(eps, p, m + "-", color=col, mfc="white", ms=3.5, lw=0.8, label=short[key])
    ax.axhline(1, color="0.5", lw=0.6, ls=":")
    ax.set_xlabel(r"$\epsilon$")
    ax.set_ylabel(r"best-fit exponent $p$")
    ax.set_ylim(0.6, 9.4)
    ax.set_yticks([1, 2, 3, 4, 5, 6])
    ax.set_title("(b) shape of the surviving region")
    ax.legend(loc="upper right", ncol=2, handlelength=1.2, columnspacing=0.6)
    # (c)-(e) survival maps
    r8 = [r for r in ex["islets"] if r["family"] == "accelerator" and r["label"] == "n=8"][0]
    A1, A2 = np.array(r8["A1"]), np.array(r8["A2"])
    allA = np.sort(np.concatenate([A1, A2]))
    u1 = np.searchsorted(allA, A1, side="right") / allA.size
    u2 = np.searchsorted(allA, A2, side="right") / allA.size
    H, _, _ = np.histogram2d(u1, u2, bins=20, range=[[0, 1], [0, 1]])
    axs = []
    for j, e in enumerate((0.003, 0.03, 0.1)):
        ax = fig.add_subplot(gs[1, j])
        axs.append(ax)
        s = np.array(r8["esc"][str(e)]) > r8["T"]
        Hs, _, _ = np.histogram2d(u1[s], u2[s], bins=20, range=[[0, 1], [0, 1]])
        im = ax.imshow((Hs / np.maximum(H, 1)).T, origin="lower", extent=[0, 1, 0, 1], vmin=0, vmax=1, cmap="gray",
                       interpolation="nearest")
        ax.plot([0, 1], [1, 0], color="0.6", ls="--", lw=0.7)
        ax.set_title(fr"({'cde'[j]}) $\epsilon = {e}$")
        ax.set_xlabel(r"action fraction $u_1$")
        ax.set_xticks([0, 0.5, 1])
        ax.set_yticks([0, 0.5, 1])
        ax.set_xticklabels(["0", "0.5", "1"])
        ax.set_yticklabels(["0", "0.5", "1"])
        if j == 0:
            ax.set_ylabel(r"action fraction $u_2$")
        else:
            ax.tick_params(labelleft=False)
    cb = fig.colorbar(im, ax=axs, fraction=0.04, pad=0.02, aspect=15, shrink=0.82)
    cb.set_label("fraction surviving $T = 10^4$")
    return _save(fig, "p5_fig6_resonance_exchange.pdf", save)


# ---------------------------------------------------------------- Fig. 8 (p4_fig_leakage.leakage_figure)
def fig8(save=True):
    from phase3_figures import MARK, FAM_STYLE
    from phase3_leak_report import load, ctrl, Lcurve, L_at, ki
    rows, by = load()
    rep = json.load(open(os.path.join(OUT, "p3_leak_report.json")))
    fig, axes = plt.subplots(2, 3, figsize=(W, 5.6), layout="constrained")
    tops = [("accelerator n=4", "(a) accelerator mode $n = 4$"), ("type II K_i=24.81", "(b) type II, $K_i = 24.81$"),
            ("type I K_i=21.90", "(c) type I, $K_i = 21.90$")]
    eps_show = [1e-4, 1e-3, 0.01, 0.1]
    TOP_LS = ["-", "--", "-.", (0, (3, 1, 1, 1, 1, 1))]
    cmap = plt.get_cmap("viridis")
    for c_, (ax, (lab, title)) in enumerate(zip(axes[0], tops)):
        for k, e in enumerate(eps_show):
            for Tm, N, lw in ((100_000_000, 50_000, 1.1), (1_000_000_000, 10_000, 0.8)):
                r = by.get((lab, e, Tm, N))
                if r is None or ctrl(by, r) is None:
                    continue
                T, L = Lcurve(r, ctrl(by, r))
                ax.semilogx(T, L, color=cmap(k / (len(eps_show) - 1)), ls=TOP_LS[k] if Tm < 1e9 else ":", lw=lw,
                            marker=MARK[k], ms=3, markevery=max(1, len(T) // 7))
        ax.set_title(title)
        ax.set_xlabel("$T$ (steps)")
        if c_ == 0:
            ax.set_ylabel("coupling-induced survival $L(T)$")
        ax.grid(alpha=0.3, which="both")
    eps_h = [Line2D([], [], color=cmap(k / (len(eps_show) - 1)), ls=TOP_LS[k], marker=MARK[k], ms=3, lw=1.1)
             for k in range(len(eps_show))]
    eps_h.append(Line2D([], [], color="0.35", ls=":", lw=0.8))
    fig.legend(eps_h, [f"$\\epsilon = {e:g}$" for e in eps_show] + [r"dotted: $10^9$ steps, $10^4$ points"],
               loc="outside upper center", ncol=5, frameon=False)
    # (d) copies
    ax = axes[1, 0]
    D = [r for r in rows if r["T_max"] == 1_000_000 and r["N"] == 100_000 and r["eps"] > 0]
    for fam, st in FAM_STYLE.items():
        for e, ls in ((0.01, "-"), (0.1, ":")):
            rr = sorted([r for r in D if r["family"] == fam and r["eps"] == e and ctrl(by, r)], key=lambda r: ki(r["label"]))
            if not rr:
                continue
            ax.plot([ki(r["label"]) for r in rr], [L_at(r, ctrl(by, r), 1e6) for r in rr], marker=st["marker"],
                    ls=ls, color=st["color"], mfc=st.get("mfc"), ms=3.5, lw=0.9)
    ax.set_xlabel("$K_i$ (copy)")
    ax.set_ylabel("$L(10^6)$")
    ax.set_ylim(0.48, 0.87)
    ax.set_title("(d) every copy of each family")
    ax.grid(alpha=0.3)
    ax.legend([Line2D([], [], color="0.2", ls="-", lw=0.9), Line2D([], [], color="0.2", ls=":", lw=0.9)],
              [r"$\epsilon = 0.01$", r"$\epsilon = 0.1$"], loc="upper center", ncol=2)
    # (e) alpha(T)
    ax = axes[1, 1]
    for fam, st in FAM_STYLE.items():
        f = rep["R4"].get(fam, {})
        pts = [(float(T), v["alpha"], v["se"]) for T, v in f.get("all", {}).items() if v]
        if pts:
            T, a, s = map(np.array, zip(*sorted(pts)))
            ax.errorbar(T, a, yerr=s, marker=st["marker"], ls=st["ls"], color=st["color"], mfc=st.get("mfc"), ms=3.5,
                        capsize=1.5, lw=0.9)
        for name, extra in (("B_copies", dict(alpha=0.6, ms=3)), ("A_copies", dict(alpha=0.9, ms=4.5))):
            g = f.get(name)
            if not g:
                continue
            pts = [(float(T), v["alpha"], v["se"]) for T, v in g.items() if isinstance(v, dict) and v and float(T) > 1e6]
            if pts:
                T, a, s = map(np.array, zip(*sorted(pts)))
                ax.errorbar(T, a, yerr=s, marker=st["marker"], ls="none", color=st["color"], mfc="white",
                            capsize=1.5, **extra)
    ax.set_xscale("log")
    ax.set_xlabel("$T$ (steps)")
    ax.set_ylabel(r"$\alpha(T)$")
    ax.set_title(r"(e) effective exponent $\alpha$")
    ax.grid(alpha=0.3, which="both")
    ax.legend([Line2D([], [], color="0.2", marker="o", ms=3.5, lw=0.9),
               Line2D([], [], color="0.2", marker="o", mfc="white", ms=3, ls="none", alpha=0.6),
               Line2D([], [], color="0.2", marker="o", mfc="white", ms=4.5, ls="none")],
              [r"all copies, $T \leq 10^6$", r"copies to $10^7$", r"copies to $10^8$"], loc="upper right")
    # (f) late loss per decade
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
        ax.plot(es, med, ls=ls, marker=mk, color=col, mfc=mfc, ms=3.5, lw=1.1, label=what)
    c = R5.get("accelerator n=4|1000000000")
    if c:
        pts = [(x["eps"], x["1e+08->1e+09"]["rate"], x["1e+08->1e+09"]["se"]) for x in c["rows"] if "1e+08->1e+09" in x]
        if pts:
            e, r_, s = map(np.array, zip(*pts))
            ax.errorbar(e, r_, yerr=s, marker="*", ls="none", color="tab:red", ms=7, capsize=1.5,
                        label=r"$n = 4$, $T = 10^8 \to 10^9$")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"$\epsilon$")
    ax.set_ylabel(r"$1 - L(10T)/L(T)$")
    ax.set_title("(f) late loss per decade of $T$")
    ax.grid(alpha=0.3, which="both")
    ax.set_ylim(YMIN, 3)
    ax.legend(loc="upper left")
    fam_h = [Line2D([], [], marker=st["marker"], ls=st["ls"], color=st["color"], mfc=st.get("mfc", st["color"]),
                    ms=3.5, lw=0.9) for st in FAM_STYLE.values()]
    fig.legend(fam_h, ["(d), (e): accelerator modes", "type II", "type I"], loc="outside lower center", ncol=3,
               frameon=False)
    return _save(fig, "p5_fig8_leakage.pdf", save)


# ---------------------------------------------------------------- verification against the original scripts
def _capture(fn):
    """Run an original figure function with savefig disabled; return the figures it created."""
    import matplotlib.figure
    real = matplotlib.figure.Figure.savefig
    real_plt = plt.savefig
    got = []
    matplotlib.figure.Figure.savefig = lambda self, *a, **k: got.append(self)
    plt.savefig = lambda *a, **k: got.append(plt.gcf())
    try:
        with plt.rc_context():
            fn()
    finally:
        matplotlib.figure.Figure.savefig = real
        plt.savefig = real_plt
    return got


def _arrays(ax):
    """Every data array drawn in an axes: line data, error-bar segments, filled bands, images (legend proxies, which
    hold no data, and reference lines are dropped)."""
    out = []
    for ln in ax.get_lines():
        x, y = (np.asarray(v, dtype=float) for v in ln.get_data())
        if x.size > 2 or (x.size and not (np.all(x == x[0]) or np.all(y == y[0]))):
            out.append(("line", np.round(np.column_stack([x, y]), 12)))
    for c in ax.collections:
        if hasattr(c, "get_segments"):
            segs = c.get_segments()
            if segs:
                out.append(("segs", np.round(np.concatenate([np.asarray(s) for s in segs]), 12)))
        else:
            ps = c.get_paths()
            if ps:
                out.append(("poly", np.round(np.concatenate([p.vertices for p in ps]), 12)))
    for im in ax.get_images():
        out.append(("image", np.round(np.asarray(im.get_array(), dtype=float), 12)))
    return out


def _same(old_axes, new_axes, what):
    ok = True
    for i, (ao, an) in enumerate(zip(old_axes, new_axes)):
        A, B = _arrays(ao), _arrays(an)
        unmatched = [k for k, a in A if not any(k == kb and a.shape == b.shape and np.array_equal(a, b) for kb, b in B)]
        extra = [k for k, b in B if not any(k == ka and a.shape == b.shape and np.array_equal(a, b) for ka, a in A)]
        flag = not unmatched and not extra
        ok &= flag
        print(f"  {what} panel {i}: {len(A)} arrays in the original, {len(B)} in the new figure -> "
              f"{'all identical' if flag else f'MISMATCH (missing {unmatched}, extra {extra})'}")
    return ok


def verify():
    import article_figures_bw
    import phase1_figures
    import resonance_figure
    import p4_fig_leakage
    ok = True
    o = _capture(article_figures_bw.power_laws_2d)[0]
    ok &= _same(o.axes, fig2(save=False).axes[:3], "Fig. 2")
    o = _capture(phase1_figures.main)[0]
    ok &= _same(o.axes, fig4(save=False).axes[:3], "Fig. 4")
    o = _capture(resonance_figure.main)[0]
    n = fig6(save=False)
    # original order: (a) R, (c) p, (b) three maps, colorbar; new order: (a) R, (b) p, (c)-(e) maps, colorbar
    ok &= _same(o.axes[:5], n.axes[:5], "Fig. 6")
    o = _capture(p4_fig_leakage.leakage_figure)[0]
    ok &= _same(o.axes, fig8(save=False).axes, "Fig. 8")
    print("ALL DATA IDENTICAL" if ok else "DIFFERENCES FOUND")
    return ok


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "verify":
        sys.exit(0 if verify() else 1)
    for f in (fig2, fig4, fig6, fig8):
        f()
