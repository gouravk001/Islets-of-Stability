"""
Phase 6 (2026-12-22): every figure of the article and the SI redrawn for the Springer Nature two-column layout of
Nonlinear Dynamics (sn-jnl [iicol]), plus the graphical abstract that the journal requires.

Why: the journal's artwork guidelines ask for figures 84 mm (one column) or 174 mm (full width) wide and at most
234 mm high, lettering in Helvetica or Arial of 8-12 pt at that final size, lines of at least 0.3 pt, at least 600 dpi
for combination art (images with lettering), panel letters (a), (b), ... and no titles inside the illustrations, and a
graphical abstract with aspect ratio 1:2 that stays legible at 100% on screen. Figs. 1-8 are therefore drawn at the
final sizes, 174 mm (Fig. 5: 84 mm), with all text in Liberation Sans (metrically identical to Arial) at 9 pt
(mathtext scripts at 70%) and images resampled at 600 dpi; the template prints them slightly smaller, at its column
width of 216.24 pt (Fig. 5, scale 0.905) and text width of 455.24 pt (scale 0.920), so the text is >= 8.1 pt there.
Panel headings keep the letter and at most a short identifier (K = 12.0, eps = 0.003, the copy shown); the
descriptive headings of the earlier versions are now axis labels or in the captions. The SI figures (article class,
A4, 2.2 cm margins, 472.32 pt wide; the SI is published as received) are drawn at that width with the same lettering.
All widths measured with tectonic, 2026-12-22. In detail:
  Figs. 2, 4, 6, 8   p5_figures.fig2/4/6/8 drawn 174 mm wide (their own layout, heights scaled by 174/160), then
                     relabelled: panel headings cut to the letter (+ identifier), the quantities of Figs. 2 and 4 as
                     y labels (their expected slopes are in the captions); Fig. 6, grey in p5_figures, is recoloured
                     (version z5): the islet families in the colours and line styles of Figs. 5 and 8, the survival
                     maps on a one-hue scale (details at F6_ACC below);
  Figs. 1, 3, 5, 7,  the figure made by the original script, captured in memory (savefig disabled, every file the
  S1-S6              script opens for writing redirected to a temporary folder, rc defaults as when it was written
                     except the font family),
                     then restyled: new size, 9-pt text, thinner lines and smaller markers, panel letters instead of
                     titles, legends rearranged or shortened; Figs. S2 and S4 lose their per-copy legends (15 entries)
                     and are shaded by K_i instead (darker: larger K_i, as Fig. S3), Figs. S2 and S6 are rearranged in
                     two rows. The plotted artists are those of the original script, so the data cannot change.
  graphical abstract two panels re-plotted from the data arrays of Fig. 5 and Fig. 8(a), copied from the captured
                     original figures.
`verify` captures every original figure again and checks that each data array it plots (lines, error bars, bands,
images, bars) is plotted in the matching panel of the new figure, value for value; for Figs. 2, 4, 6 and 8 it also
checks that the relabelling (and the recolouring of Fig. 6) here leaves the arrays of the p5_figures panels unchanged.
`audit` checks the page size of every figure, the smallest font size written into each PDF (PDF Tf operators), the
fonts embedded in it, the resolution of its images (pdfimages, if installed), the distance of its ink from the page
edge (rendered with pdftoppm, if installed; nothing may come closer than 1 pt) and the thinnest stroked line of the
figure.

    python 12_figures/p6_figures.py          # -> results/coupled_maps_4D/p6_*.pdf (+ p6_graphical_abstract.png)
    python 12_figures/p6_figures.py verify   # data of the new figures == data of the original figures
    python 12_figures/p6_figures.py audit    # sizes, font sizes, fonts, image resolution, line widths
"""
import builtins
import contextlib
import importlib.util
import io
import os
import re
import sys
import tempfile
import zlib

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.colors  # noqa: E402
import matplotlib.figure  # noqa: E402
import matplotlib.ticker  # noqa: E402
from matplotlib.gridspec import GridSpec  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from matplotlib.text import Text  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from project_paths import ROOT, R4D  # noqa: E402  -- puts every code folder on the import path
import p5_figures as P5  # noqa: E402  (sets the rc parameters of the redrawn figures; font and sizes changed below)

OUT = R4D
PT, MM = 72.27, 1 / 25.4
W_COL, W_FULL = 84 * MM, 174 * MM          # final print widths of a large-sized Springer journal (Nonlinear Dynamics)
W_SI = 472.31595 / PT                       # SI text width (article class, A4, 2.2 cm margins)
SC = W_FULL / (455.24408 / PT)              # 174 mm / 160 mm (earlier width): heights of the full-width figures
FS = 9
DPI = 600                                   # resolution of the images inside the figures (combination art)
FONT = "Liberation Sans"                    # metrically identical to Arial
FONT_RC = {"font.family": "sans-serif", "font.sans-serif": [FONT, "Arial", "Helvetica", "DejaVu Sans"],
           "mathtext.fontset": "custom", "mathtext.rm": FONT, "mathtext.it": FONT + ":italic",
           "mathtext.bf": FONT + ":bold", "mathtext.sf": FONT, "mathtext.cal": FONT + ":italic",
           "mathtext.fallback": "stixsans"}
plt.rcParams.update(FONT_RC)
plt.rcParams.update({k: FS for k in ("font.size", "axes.titlesize", "axes.labelsize", "xtick.labelsize",
                                     "ytick.labelsize", "legend.fontsize", "legend.title_fontsize",
                                     "figure.titlesize")})
def _src(*p):
    return os.path.join(ROOT, *p)
REDIRECTED = []


# ---------------------------------------------------------------- capture of the original figures
@contextlib.contextmanager
def _guard(workdir):
    """Run in the script's folder; every file opened for writing goes to a temporary folder instead."""
    scratch = tempfile.mkdtemp(prefix="p6_redirect_")
    real_open = builtins.open

    def gopen(file, mode="r", *a, **k):
        if isinstance(file, (str, bytes, os.PathLike)) and any(c in mode for c in "wax+"):
            p = os.path.abspath(os.fsdecode(file))
            if not p.startswith(scratch + os.sep):
                REDIRECTED.append(p)
                file = os.path.join(scratch, os.path.basename(p))
        return real_open(file, mode, *a, **k)

    cwd = os.getcwd()
    builtins.open = gopen
    io.open = gopen
    os.chdir(workdir)
    sys.path.insert(0, workdir)
    try:
        yield
    finally:
        builtins.open = real_open
        io.open = real_open
        os.chdir(cwd)
        sys.path.remove(workdir)


def capture(path, func, *args):
    """Figures saved by `func` of the script at `path`, created with matplotlib's default rc parameters (font: FONT_RC)."""
    figs = []
    real, real_plt = matplotlib.figure.Figure.savefig, plt.savefig
    with _guard(os.path.dirname(path)), plt.rc_context():
        matplotlib.rcdefaults()
        plt.rcParams.update(FONT_RC)    # only the font family (all text, mathtext too); sizes are set by restyle
        name = "orig_" + os.path.splitext(os.path.basename(path))[0]
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        matplotlib.figure.Figure.savefig = lambda self, *a, **k: figs.append(self)
        plt.savefig = lambda *a, **k: figs.append(plt.gcf())
        try:
            getattr(mod, func)(*args)
        finally:
            matplotlib.figure.Figure.savefig, plt.savefig = real, real_plt
    return figs


ORIG = {   # figure -> (script, function, index of the figure among those it saves)
    "fig1": (_src("04_2D_exact_results_symmetry", "p4_fig_phase_space.py"), "main", 0),
    "fig3": (_src("04_2D_exact_results_symmetry", "p4_fig_type2_accel.py"), "main", 0),
    "fig5": (_src("12_figures", "article_figures_bw.py"), "coupling", 0),
    "fig7": (_src("09_4D_unequal_kicks_K1_K2", "unequal_k_figure.py"), "unequal_k_figure", 0),
    "figS1": (_src("01_2D_islets_census", "make_figures.py"), "census_timeline", 0),
    "figS2": (_src("01_2D_islets_census", "islet_census.py"), "report", 1),
    "figS3": (_src("05_2D_satellite_families", "p4_fig_families.py"), "main", 0),
    "figS4": (_src("07_4D_converged_hypervolumes", "phase1_figures.py"), "main", 1),
    "figS5": (_src("07_4D_converged_hypervolumes", "phase1_figures.py"), "main", 2),
    "figS6": (_src("10_4D_leakage", "phase3_figures.py"), "freq_figure", 0),
    "fig8": (_src("10_4D_leakage", "p4_fig_leakage.py"), "leakage_figure", 0),
}
_CACHE = {}


def original(key):
    path, func, i = ORIG[key]
    if (path, func) not in _CACHE:
        _CACHE[(path, func)] = capture(path, func)
    return _CACHE[(path, func)][i]


# ---------------------------------------------------------------- restyling
def _scale_artists(ax, s):
    """Thinner lines and smaller markers for a figure shrunk by the factor s (line widths stay >= 0.5 pt)."""
    for ln in ax.get_lines():
        ln.set_linewidth(min(max(ln.get_linewidth() * s, 0.5), 1.2))
        if ln.get_marker() not in (None, "None", "", " "):
            ln.set_markersize(min(max(ln.get_markersize() * s * 1.15, 2.0), 4.5))
            ln.set_markeredgewidth(max(ln.get_markeredgewidth() * s, 0.5))
    for c in ax.collections:
        lw = np.atleast_1d(c.get_linewidth())
        if lw.size and np.any(lw > 0):
            c.set_linewidth(np.clip(lw * s, 0.4, 1.2))
        if hasattr(c, "get_sizes") and len(c.get_sizes()):
            c.set_sizes(np.clip(np.asarray(c.get_sizes()) * s * s, 3.0, 20.0))


def _legend(ax, labels=None, **kw):
    """Rebuild the legend of `ax` at FS from its own handles (labels optionally replaced)."""
    lg = ax.get_legend()
    if lg is None:
        return None
    hs = list(lg.legend_handles)
    ls = [t.get_text() for t in lg.get_texts()] if labels is None else labels
    title = lg.get_title().get_text()
    for h in hs:
        if isinstance(h, Line2D):
            h.set_linewidth(min(max(h.get_linewidth(), 0.5), 1.2))
            if h.get_marker() not in (None, "None", "", " "):
                h.set_markersize(min(max(h.get_markersize(), 2.5), 4.5))
    lg.remove()
    kw.setdefault("loc", "best")
    return ax.legend(hs, ls, title=title or None, fontsize=FS, title_fontsize=FS, **kw)


def restyle(fig, w, h, letters=None, layout=True):
    w0, _ = fig.get_size_inches()
    s = w / w0
    fig.set_size_inches(w, h)
    if getattr(fig, "_suptitle", None) is not None:
        fig._suptitle.remove()
        fig._suptitle = None
    for k, ax in enumerate(fig.axes):
        for loc in ("left", "center", "right"):
            ax.set_title("", loc=loc)
        ax.tick_params(which="major", labelsize=FS, width=0.6, length=3)
        ax.tick_params(which="minor", labelsize=FS, width=0.4, length=1.8)
        ax.xaxis.label.set_fontsize(FS)
        ax.yaxis.label.set_fontsize(FS)
        ax.xaxis.get_offset_text().set_fontsize(FS)
        ax.yaxis.get_offset_text().set_fontsize(FS)
        for sp in ax.spines.values():
            sp.set_linewidth(0.6)
        for t in ax.texts:
            t.set_fontsize(FS)
        _scale_artists(ax, s)
        for gl in ax.get_xgridlines() + ax.get_ygridlines():
            gl.set_linewidth(0.4)
        ax.tick_params(which="both", grid_linewidth=0.4)
        if ax.get_legend() is not None:
            _legend(ax, loc=ax.get_legend()._loc)
        if letters is not None and k < len(letters) and letters[k]:
            ax.set_title(letters[k], loc="left", fontsize=FS, pad=3)
    for lg in fig.legends:
        for t in lg.get_texts():
            t.set_fontsize(FS)
    if layout:
        fig.set_layout_engine("constrained", h_pad=0.03, w_pad=0.03, hspace=0.04, wspace=0.03)
    return fig


def _shade_by_order(ax, cmap="viridis_r"):
    """Colour the data lines of a panel by their order (the copies, sorted by K_i): darker = larger K_i."""
    lines = [ln for ln in ax.get_lines() if np.asarray(ln.get_xdata()).size > 2]
    cm = plt.get_cmap(cmap)
    for k, ln in enumerate(lines):
        ln.set_color(cm(0.15 + 0.8 * k / max(1, len(lines) - 1)))


def _relayout(fig, spec):
    """Move the axes to the cells of a new grid: spec = list of (row slice, col slice) per axes, grid shape first."""
    shape, cells = spec[0], spec[1:]
    gs = GridSpec(*shape, figure=fig)
    for ax, (r, c) in zip(fig.axes, cells):
        ax.set_subplotspec(gs[r, c])


# ---------------------------------------------------------------- the figures
def _save(fig, name, save):
    if save:
        p = os.path.join(OUT, name)
        fig.savefig(p, dpi=DPI)          # dpi: resolution of the images in the figure (vector parts are unaffected)
        print("wrote", p)
    return fig


def _relabel(fig, h, letters, ylabels=None):
    """Figs. 2, 4, 6, 8 (drawn by p5_figures): height h; panel heading k replaced by letters[k] (None: the heading is
    an identifier and is kept), all left-aligned as in the other figures; ylabels[k], where given, becomes the y label
    of panel k (the quantity was named in the heading)."""
    fig.set_size_inches(W_FULL, h)
    for k, ax in enumerate(fig.axes[:len(letters)]):
        old = ax.get_title(loc="center") or ax.get_title(loc="left")
        for loc in ("left", "center", "right"):
            ax.set_title("", loc=loc)
        ax.set_title(old if letters[k] is None else letters[k], loc="left", fontsize=FS, pad=3)
        if ylabels and ylabels[k]:
            ax.set_ylabel(ylabels[k], fontsize=FS)
    return fig


def fig1(save=True):
    fig = original("fig1")
    for lg in list(fig.legends):     # one legend below both panels, rebuilt at FS
        hs, ls = list(lg.legend_handles), [t.get_text() for t in lg.get_texts()]
        lg.remove()
    ls = [l.replace("scanned in Ref. [4]: ", "") for l in ls]
    restyle(fig, W_FULL, 3.55 * SC, ["(a) $K = 12.0$", "(b) $K = 12.75$"])
    for h in hs:
        if isinstance(h, Line2D):
            h.set_linewidth(0.8)
            h.set_markersize(4.5)
            h.set_markeredgewidth(0.5)    # the white edge of 1.2 pt hid most of the small legend triangle
        elif hasattr(h, "set_sizes"):
            h.set_sizes([16.0])
    fig.legend(hs, ls, loc="outside lower center", ncol=3, fontsize=FS, frameon=False)
    # the layout places the labels above the fixed-aspect panels about 1 pt beyond the top edge; keep 1.5% free there
    fig.get_layout_engine().set(rect=(0, 0, 1, 0.985))
    return _save(fig, "p6_fig1_phase_space.pdf", save)


def fig2(save=True):
    P5.W = W_FULL
    fig = _relabel(P5.fig2(save=False), 2.75 * SC, ["(a)", "(b)", "(c)"],
                   [r"length $\Delta K$", r"peak area $\max(A)$", r"volume $V$"])
    return _save(fig, "p6_fig2_power_laws_2d.pdf", save)


def fig3(save=True):
    fig = original("fig3")
    a, b = fig.axes
    restyle(fig, W_FULL, 2.55 * SC, ["(a)", "(b)"])
    ra, rt, rd = [t for t in (a.get_legend(), b.get_legend())][1].get_texts()
    kib = [re.search(r"K_i = ([\d.]+)", t.get_text()).group(1) for t in (ra, rt, rd)]
    kia = [re.search(r"K_i = ([\d.]+)", t.get_text()).group(1) for t in a.get_legend().get_texts()[1:]]
    _legend(a, [r"accelerator mode, $2 - K_{\mathrm{eff}}$", f"type II, $K_i = {kia[0]}$",
                f"type II, $K_i = {kia[1]}$"], loc="upper right")
    _legend(b, [f"accelerator mode $n = 7$ ($K_i = {kib[0]}$)", f"type II ($K_i = {kib[1]}$)",
                f"period-doubled, $n = 7$ ($K_i = {kib[2]}$)"], loc="upper right")
    b.set_xlabel(r"$X = (K - K_i)\,K_i$", fontsize=FS)
    b.set_ylim(top=19)                # room for the legend above the data
    return _save(fig, "p6_fig3_type2_accel.pdf", save)


def fig4(save=True):
    P5.W = W_FULL
    fig = _relabel(P5.fig4(save=False), 2.75 * SC, ["(a)", "(b)", "(c)"],
                   [r"4D window $\Delta K$", r"peak hypervolume $\max V_4$", r"5D volume $V_5$"])
    return _save(fig, "p6_fig4_power_laws_4d.pdf", save)


def fig5(save=True):
    fig = original("fig5")
    ax = fig.axes[0]
    for t in list(ax.texts):          # the note "destroyed for eps >= 2" is in the caption (dotted line)
        t.remove()
    restyle(fig, W_COL, 2.15 * W_COL / (216.24094 / PT))     # height scaled as the width (84 mm / 76 mm)
    _legend(ax, ["accelerator modes", "type II islets"], loc="upper center", bbox_to_anchor=(0.47, 1.0))
    ax.set_ylabel(r"$V_4(\epsilon)/V_4(0)$ at fixed $K$", fontsize=FS)
    return _save(fig, "p6_fig5_coupling.pdf", save)


# Fig. 6 in colour (version z5, 2026-12-22, at the authors' request; p5_figures.fig6 draws it in grey). The islet
# families keep the colours and line styles of Figs. 5 and 8 (phase3_figures.FAM_STYLE: accelerator modes tab:red,
# solid; type II tab:green, dashed; type I tab:blue, dash-dot), and the members of a family are shades of its colour
# (same OKLCH hue and chroma, other lightness; darker: larger n or K_i, as the copies in Figs. S2-S4): n = 8 is
# tab:red, the type II islet K_i = 24.81 tab:green, and n = 2 and 8 have the same colours in (a) and (b). The survival
# maps (c)-(e) use one hue from light to dark (Purples, cut at 0.75 so that the large regions where all points
# survive are not near-black; darker: more points survive), a hue that no line of the figure uses, and u1 + u2 = 1 is
# dashed in orange, like the reference lines of Fig. 1. Checked with an OKLab palette validator (colour vision
# deficiency simulated after Machado et al. 2009): the shades of (a) form an ordered ramp (monotone lightness, steps
# >= 0.06, the lightest 2.6:1 on white); every pair of colours in (b) is >= 15 apart for normal vision; red and green
# are close for red-green colour blindness, as in Figs. 5 and 8, so every islet keeps its own marker and every family
# its line style, which also keeps the figure readable in grey. Data, markers and layout are those of p5_figures.fig6.
F6_ACC = {"n = 2": "#ff776b", "n = 4": "#f34841", "n = 8": "#d62728", "n = 12": "#ab0010"}
F6_ISLETS = {"acc. $n = 2$": (F6_ACC["n = 2"], "-"), "acc. $n = 8$": (F6_ACC["n = 8"], "-"),
             "II, 24.81": ("#2ca02c", "--"), "II, 50.11": ("#016806", "--"), "I, 21.90": ("#1f77b4", "-.")}
F6_MAP = matplotlib.colors.LinearSegmentedColormap.from_list("Purples_0_0.75",
                                                              plt.get_cmap("Purples")(np.linspace(0, 0.75, 256)))
F6_DIAG = "tab:orange"


def _colour_fig6(fig):
    a, b, *maps = fig.axes[:5]
    seen = []
    for c in a.containers:                                   # (a): the error-bar plots of the four copies
        col = F6_ACC[c.get_label()]
        line, caps, bars = c.lines
        filled = not matplotlib.colors.same_color(line.get_markerfacecolor(), "white")    # n = 2: filled markers
        line.set_color(col)
        line.set_markeredgecolor(col)
        if filled:
            line.set_markerfacecolor(col)
        for x in (*caps, *bars):
            x.set_color(col)
        seen.append(c.get_label())
    for ln in b.get_lines():                                 # (b): the five islets; the line p = 1 stays grey
        if ln.get_label() in F6_ISLETS:
            col, ls = F6_ISLETS[ln.get_label()]
            ln.set_color(col)
            ln.set_markeredgecolor(col)
            ln.set_linestyle(ls)
            seen.append(ln.get_label())
    assert sorted(seen) == sorted([*F6_ACC, *F6_ISLETS]), seen
    for ax in (a, b):                                        # legends redrawn, same settings, recoloured artists
        lg = ax.get_legend()
        hs, labels = ax.get_legend_handles_labels()
        labels = [re.sub(r"^n = (\d+)$", r"$n = \1$", s) for s in labels]     # (a): n in math italic, as in (b)
        ax.legend(hs, labels, loc=lg._loc, ncols=lg._ncols, handlelength=lg.handlelength,
                  columnspacing=lg.columnspacing)
    for ax in maps:                                          # (c)-(e); the colour bar follows the image of (e)
        for im in ax.get_images():
            im.set_cmap(F6_MAP)
        for ln in ax.get_lines():                            # u1 + u2 = 1
            ln.set_color(F6_DIAG)
    return fig


def fig6(save=True):
    P5.W = W_FULL
    fig = _relabel(P5.fig6(save=False), 4.45 * SC, ["(a)", "(b)", None, None, None])   # (c)-(e): their epsilon
    return _save(_colour_fig6(fig), "p6_fig6_resonance_exchange.pdf", save)


def fig7(save=True):
    fig = original("fig7")
    a, b = fig.axes
    restyle(fig, W_FULL, 2.6 * SC, ["(a)", "(b)"])
    old = [t.get_text() for t in a.get_legend().get_texts()]
    new = [re.sub(r"\$n_1\$ = (\d+)", r"$n_1 = \1$",                       # math symbols as in the other figures
                  re.sub(r"ε = ([\d.]+)", r"$\\epsilon = \1$", l.replace(" (median)", ""))) for l in old]
    _legend(a, new, loc="upper right", ncol=3, columnspacing=0.8,
            handlelength=1.6)
    a.set_ylim(-0.03, 1.0)
    a.set_xticks([1, 2, 3, 4, 6, 8])
    a.set_xticklabels(["1", "2", "3", "4", "6", "8"])
    a.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    _legend(b, loc="upper right")
    return _save(fig, "p6_fig7_unequal_k.pdf", save)


def fig8(save=True):
    P5.W = W_FULL
    fig = _relabel(P5.fig8(save=False), 5.6 * SC, [None, None, None, "(d)", "(e)", "(f)"])   # (a)-(c): the copy
    return _save(fig, "p6_fig8_leakage.pdf", save)


def figS1(save=True):
    fig = original("figS1")
    restyle(fig, W_SI, 1.95)
    for t in fig.axes[0].get_yticklabels():
        t.set_fontsize(FS)
    return _save(fig, "p6_figS1_census_timeline.pdf", save)


def figS2(save=True):
    fig = original("figS2")
    names = ["(a) type I", "(b) type II", "(c) accelerator modes", "(d) period-doubled accelerator modes"]
    for ax in fig.axes:
        if ax.get_legend() is not None:
            ax.get_legend().remove()
        _shade_by_order(ax)
    _relayout(fig, [(2, 2), (0, 0), (0, 1), (1, 0), (1, 1)])
    restyle(fig, W_SI, 4.2, names)
    return _save(fig, "p6_figS2_area_rescaled_2d.pdf", save)


def figS3(save=True):
    fig = original("figS3")
    restyle(fig, W_SI, 2.3, ["(a)", "(b)", "(c)"])
    return _save(fig, "p6_figS3_satellites.pdf", save)


def figS4(save=True):
    fig = original("figS4")
    for ax in fig.axes:
        if ax.get_legend() is not None:
            ax.get_legend().remove()
        _shade_by_order(ax)
    restyle(fig, W_SI, 2.3, ["(a) accelerator modes", "(b) type II", "(c) type I"])
    return _save(fig, "p6_figS4_v4_rescaled.pdf", save)


def figS5(save=True):
    fig = original("figS5")
    a, b = fig.axes
    restyle(fig, W_SI, 3.1, ["(a)", "(b)"])
    lg = a.get_legend()
    hs, ls = list(lg.legend_handles), [t.get_text().replace(" -", " \u2212") for t in lg.get_texts()]
    lg.remove()
    fig.legend(hs, ls, loc="outside lower center", ncol=3, fontsize=FS, frameon=False)
    _legend(b, loc="lower right")      # below the data (at "center right" it hid the type II points above K_i = 60)
    b.set_ylabel(r"off-diagonal share of $V_4$", fontsize=FS)
    return _save(fig, "p6_figS5_full_islets.pdf", save)


def figS6(save=True):
    fig = original("figS6")
    _relayout(fig, [(2, 2), (0, 0), (0, 1), (1, slice(None))])
    restyle(fig, W_SI, 5.6, ["(a)", "(b)", "(c)"])
    a, b, c = fig.axes
    _legend(a, loc="upper left")
    b.set_ylim(top=1e5)
    _legend(b, loc="upper right")
    b.set_ylabel("exchange period / beat period", fontsize=FS)
    b.set_xticks([0, 0.002, 0.004, 0.006, 0.008])
    b.set_xticklabels(["0", "0.002", "0.004", "0.006", "0.008"])
    lg = c.get_legend()                # legend of (c) below the figure (beside it, it would narrow (b) as well)
    hs, ls = list(lg.legend_handles), [t.get_text() for t in lg.get_texts()]
    lg.remove()
    fig.legend(hs, ls, loc="outside lower center", ncol=2, fontsize=FS, frameon=False)
    return _save(fig, "p6_figS6_leakage_frequency.pdf", save)


# ---------------------------------------------------------------- graphical abstract (1:2)
def graphical_abstract(save=True):
    """Two findings, drawn from the data arrays of the original Figs. 5 and 8(a): (left) every copy of an islet family
    keeps the same fraction of its synchronized hypervolume under coupling (accelerator modes n = 1-8 and all type II
    copies, at their census peaks); (right) the coupling-induced survival L(T) of the accelerator mode n = 4, followed
    to 1e9 steps with 1e4 points at eps = 1e-3 and 1e-2, keeps decreasing slowly. Aspect ratio 1:2 as the journal
    asks; large text so that it stays legible when shown small."""
    f5, f8 = original("fig5"), original("fig8")
    src = [ln for ln in f5.axes[0].get_lines() if np.asarray(ln.get_xdata()).size > 2]
    acc = [ln for ln in src if ln.get_marker() == "o"]
    t2 = [ln for ln in src if ln.get_marker() == "s"]
    assert len(acc) + len(t2) == len(src)
    long_runs = [ln for ln in f8.axes[0].get_lines() if "10\u2079" in ln.get_label() or "10^9" in ln.get_label()]
    assert len(long_runs) == 2, [ln.get_label() for ln in f8.axes[0].get_lines()]
    ga = 11
    with plt.rc_context({"font.size": ga, "axes.labelsize": ga, "xtick.labelsize": ga - 1, "ytick.labelsize": ga - 1,
                         "legend.fontsize": ga - 1, "axes.titlesize": ga, "axes.linewidth": 0.8,
                         "xtick.major.width": 0.8, "ytick.major.width": 0.8}):
        fig, (a, b) = plt.subplots(1, 2, figsize=(6.4, 3.2), layout="constrained")
        for ln in acc:
            a.plot(*ln.get_data(), "o-", ms=3.5, lw=1.3, color="#c0392b", alpha=0.85)
        for ln in t2:
            a.plot(*ln.get_data(), "s--", ms=3.5, lw=1.3, color="#1e7d32", mfc="white", alpha=0.85)
        a.plot([], [], "o-", color="#c0392b", label=f"accelerator modes ({len(acc)})")
        a.plot([], [], "s--", color="#1e7d32", mfc="white", label=f"type II islets ({len(t2)})")
        a.set_xlabel(r"coupling $\epsilon$")
        a.set_ylabel(r"$V_4(\epsilon)\,/\,V_4(0)$")
        a.set_title("Copies of a family lose\nnearly the same fraction", loc="left")
        a.legend(loc="upper right", frameon=False, handlelength=1.8)
        a.grid(alpha=0.3)
        for ln, col, ls in zip(sorted(long_runs, key=lambda l: l.get_label()), ("#1f4e79", "#2e9e6a"), ("-", "--")):
            eps = re.search(r"= ([\d.]+)", ln.get_label()).group(1)      # line style as well as colour (accessibility)
            b.semilogx(*ln.get_data(), ls, lw=1.6, color=col,
                       label=r"$\epsilon = 10^{%d}$" % round(np.log10(float(eps))))
        b.set_xlabel(r"time $T$ (steps)")
        b.set_ylabel(r"survival $L(T)$")
        b.set_title("Slow leakage, no sign of\nsaturation up to $10^9$ steps", loc="left")
        b.legend(loc="upper right", frameon=False, title=r"accelerator mode $n = 4$", title_fontsize=ga - 1)
        b.grid(alpha=0.3, which="major")
    if save:
        _save(fig, "p6_graphical_abstract.pdf", True)
        p = os.path.join(OUT, "p6_graphical_abstract.png")
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=250, facecolor="white")      # 1600 x 800 pixels (1:2)
        from PIL import Image
        Image.open(buf).convert("RGB").save(p)      # RGB, 8 bits per channel (the journal's colour format), no alpha
        print("wrote", p)
    return fig


ALL = [fig1, fig2, fig3, fig4, fig5, fig6, fig7, fig8, figS1, figS2, figS3, figS4, figS5, figS6]
WIDTH = {"fig5": W_COL, "figS1": W_SI, "figS2": W_SI, "figS3": W_SI, "figS4": W_SI, "figS5": W_SI, "figS6": W_SI}


# ---------------------------------------------------------------- checks
def _arrays(ax):
    out = P5._arrays(ax)
    for p in ax.patches:                          # bars (Fig. S1)
        if isinstance(p, Rectangle):
            out.append(("rect", np.round(np.array([p.get_x(), p.get_y(), p.get_width(), p.get_height()]), 12)))
    return out


def verify():
    ok = True
    pairs = {"fig1": fig1, "fig3": fig3, "fig5": fig5, "fig7": fig7, "figS1": figS1, "figS2": figS2, "figS3": figS3,
             "figS4": figS4, "figS5": figS5, "figS6": figS6}
    for key, fn in pairs.items():
        new = fn(save=False)
        _CACHE.clear()                            # a fresh capture of the original for the comparison
        old = original(key)
        for i, (ao, an) in enumerate(zip(old.axes, new.axes)):
            A, B = _arrays(ao), _arrays(an)
            miss = [k for k, x in A if not any(k == kb and x.shape == y.shape and np.array_equal(x, y) for kb, y in B)]
            extra = [k for k, y in B if not any(k == ka and x.shape == y.shape and np.array_equal(x, y) for ka, x in A)]
            flag = bool(A) and not miss and not extra
            ok &= flag
            print(f"  {key} panel {i}: {len(A)} arrays in the original, {len(B)} in the new figure -> "
                  f"{'all identical' if flag else f'MISMATCH (missing {miss}, extra {extra})'}")
        if len(old.axes) != len(new.axes):
            ok = False
            print(f"  {key}: {len(old.axes)} axes in the original, {len(new.axes)} in the new figure")
        _CACHE.clear()
    print("Figs. 2, 4, 6, 8: p5_figures.verify (same plotting functions, only the page width differs)")
    ok &= P5.verify()
    print("Figs. 2, 4, 6, 8: the panels after the relabelling here == the panels drawn by p5_figures")
    for key, p5fn, p6fn in (("fig2", P5.fig2, fig2), ("fig4", P5.fig4, fig4), ("fig6", P5.fig6, fig6),
                            ("fig8", P5.fig8, fig8)):
        P5.W = W_FULL
        a5, a6 = p5fn(save=False).axes, p6fn(save=False).axes
        same = len(a5) == len(a6) and all(
            len(A) == len(B) and all(ka == kb and x.shape == y.shape and np.array_equal(x, y)
                                     for (ka, x), (kb, y) in zip(A, B))
            for A, B in ((_arrays(u), _arrays(v)) for u, v in zip(a5, a6)))
        ok &= same
        print(f"  {key}: {len(a6)} axes -> {'all arrays identical' if same else 'MISMATCH'}")
        plt.close("all")
    print("ALL DATA IDENTICAL" if ok else "DIFFERENCES FOUND")
    if REDIRECTED:
        print(f"({len(REDIRECTED)} writes of the original scripts were redirected to a temporary folder: "
              f"{sorted(set(os.path.basename(p) for p in REDIRECTED))})")
    return ok


def _pdf_fontsizes(path):
    data = open(path, "rb").read()
    sizes = []
    for m in re.finditer(rb"stream\r?\n(.*?)\r?\nendstream", data, re.S):
        raw = m.group(1)
        try:
            raw = zlib.decompress(raw)
        except zlib.error:
            pass
        sizes += [float(x) for x in re.findall(rb"/F\d+\s+([\d.]+)\s+Tf", raw)]
    return sizes


def audit():
    ok = True
    for fn in ALL + [graphical_abstract]:
        key = fn.__name__
        fig = fn(save=False)
        name = {f.__name__: n for f, n in []}.get(key)
        fig.canvas.draw()
        w, h = fig.get_size_inches()
        texts = [t for t in fig.findobj(Text) if t.get_visible() and t.get_text().strip()]
        small = sorted({round(t.get_fontsize(), 2) for t in texts if t.get_fontsize() < FS - 1e-9})
        lws = [ln.get_linewidth() for ln in fig.findobj(Line2D) if ln.get_visible() and ln.get_linestyle() != "None"
               and ln.get_linewidth() > 0]
        target = WIDTH.get(key, W_FULL) if key != "graphical_abstract" else 6.4
        flag = abs(w - target) < 1e-9 and not small and (min(lws) if lws else 1) >= 0.3
        if key == "graphical_abstract":
            flag = abs(w / h - 2) < 1e-9 and not small and (min(lws) if lws else 1) >= 0.3
        ok &= flag
        print(f"  {key:20s} {w:.4f} x {h:.3f} in = {w * 25.4:.1f} x {h * 25.4:.1f} mm (target width {target:.4f} in); "
              f"text sizes below {FS} pt: {small or 'none'}; thinnest line {min(lws):.2f} pt -> "
              f"{'ok' if flag else 'CHECK'}")
        plt.close(fig)
        _CACHE.clear()
    for f in sorted(os.listdir(OUT)):
        if f.startswith("p6_") and f.endswith(".pdf"):
            path = os.path.join(OUT, f)
            s = _pdf_fontsizes(path)
            sub = sorted({round(x, 2) for x in s if x < FS - 1e-9})
            fonts = sorted({re.sub(rb"^[A-Z]{6}\+", b"", m).decode()
                            for m in re.findall(rb"/BaseFont\s*/([^\s/<>\[\]()]+)", open(path, "rb").read())})
            fonts_ok = bool(fonts) and all(x.startswith("LiberationSans") for x in fonts)
            ppi = _pdf_image_ppi(path)
            ppi_ok = ppi is None or all(p >= DPI - 1 for p in ppi)
            gap = _pdf_ink_gap(path)
            gap_ok = gap is None or gap >= 1.0
            ok &= fonts_ok and ppi_ok and gap_ok
            print(f"  {f:40s} font sizes in the PDF: min {min(s):.2f} pt, max {max(s):.2f} pt; below {FS} pt: "
                  f"{sub or 'none'} ({0.7 * FS:.1f} pt = mathtext scripts at 70%); fonts {fonts}"
                  f"{'' if fonts_ok else ' CHECK'}; images: "
                  f"{'pdfimages not found' if ppi is None else (f'{len(ppi) // 2}, min {min(ppi)} ppi' if ppi else 'none')}"
                  f"{'' if ppi_ok else ' CHECK'}; ink to the edge: "
                  f"{'pdftoppm not found' if gap is None else f'>= {gap:.2f} pt'}{'' if gap_ok else ' CHECK'}")
    print("AUDIT OK" if ok else "AUDIT: CHECK THE LINES ABOVE")
    return ok


def _pdf_ink_gap(path, dpi=300):
    """Smallest distance (pt) between the ink (grey level < 200) of the saved PDF, rendered by poppler's pdftoppm, and
    the edge of the page; 0 = something is clipped. None if pdftoppm is not installed."""
    import shutil
    import subprocess
    from PIL import Image
    if shutil.which("pdftoppm") is None:
        return None
    png = subprocess.run(["pdftoppm", "-r", str(dpi), "-gray", "-singlefile", "-png", path], capture_output=True,
                         check=True).stdout
    ink = np.asarray(Image.open(io.BytesIO(png)).convert("L")) < 200
    rows, cols = np.nonzero(ink.any(axis=1))[0], np.nonzero(ink.any(axis=0))[0]
    h, w = ink.shape
    return min(rows.min(), h - 1 - rows.max(), cols.min(), w - 1 - cols.max()) * 72 / dpi


def _pdf_image_ppi(path):
    """x and y resolution (ppi) of every image in the PDF, from `pdfimages -list` (None if it is not installed)."""
    import shutil
    import subprocess
    if shutil.which("pdfimages") is None:
        return None
    rows = subprocess.run(["pdfimages", "-list", path], capture_output=True, text=True, check=True).stdout.splitlines()
    out = []
    for r in rows[2:]:
        c = r.split()
        if len(c) >= 14 and c[2] in ("image", "smask"):
            out += [int(c[12]), int(c[13])]
    return out


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "verify":
        sys.exit(0 if verify() else 1)
    if len(sys.argv) > 1 and sys.argv[1] == "audit":
        sys.exit(0 if audit() else 1)
    only = sys.argv[1:]
    for f in ALL + [graphical_abstract]:
        if not only or f.__name__ in only:
            f()
            plt.close("all")
            _CACHE.clear()
