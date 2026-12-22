"""
Phase 4: Fig. 1 of the article redrawn with all symmetry lines of the standard map on the torus (make_figures.py drew
only the two lines scanned by Nieto et al., p = 2 theta and p = 2 theta - 2 pi, the fixed set of I_b).
The other fixed sets (p4_symmetry.py): theta = 0, pi (I_a); p = 0 (S I_b); 2 p = -K sin theta (mod 2 pi) (S I_a),
with S(theta, p) = (-theta, -p). Same data as before: leak test with 1e3 iterations on a 900 x 900 grid, chains
detected by the census routines. The momentum is drawn on [-pi, pi) (the leak test is periodic in p), so that the
line p = 0 and the accelerator modes on it lie inside the frame.

    python p4_fig_phase_space.py     # -> results/standard_map_2D/p4_phase_space.png
"""
import os, sys  # noqa: E401  -- repository paths, see project_paths.py at the repository root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from project_paths import R2D, R4D  # noqa: E402,F401
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

from fast_quadtree import TWO_PI, classify_leak, stable_area, island_chains, step

OUT = R2D


def _curve(ax, th, p, **kw):
    """plot a curve on the torus (p drawn on [-pi, pi)), breaking it where it wraps"""
    p = np.mod(p + np.pi, TWO_PI) - np.pi
    jumps = np.nonzero(np.abs(np.diff(p)) > np.pi)[0]
    start = 0
    first = True
    for j in list(jumps) + [len(p) - 1]:
        ax.plot(th[start:j + 1], p[start:j + 1], **(kw if first else {k: v for k, v in kw.items() if k != "label"}))
        first = False
        start = j + 1


def panel(ax, K, n=900):
    g = (np.arange(n) + 0.5) / n * TWO_PI
    TH, P = np.meshgrid(g, g - np.pi)
    isl = classify_leak(TH, P, K, 1000)
    ax.imshow(isl, origin="lower", extent=[0, TWO_PI, -np.pi, np.pi], cmap=ListedColormap(["#e3e9f2", "#1b2a41"]),
              interpolation="nearest")
    th = np.linspace(0, TWO_PI, 4000)
    _curve(ax, th[th <= np.pi], 2 * th[th <= np.pi], ls="--", color="tab:orange", lw=1.7,
           label=r"scanned in Ref. [4]: $p = 2\theta$ (mod $2\pi$)")
    _curve(ax, th[th > np.pi], 2 * th[th > np.pi] - TWO_PI, ls="--", color="tab:orange", lw=1.7)
    kw = dict(ls=":", color="0.35", lw=1.2)
    for t0 in (0.0, np.pi, TWO_PI):
        ax.plot([t0, t0], [-np.pi, np.pi], **kw)
    ax.plot([0, TWO_PI], [0, 0], **kw)
    for k in (0, 1):
        _curve(ax, th, -K * np.sin(th) / 2 + k * np.pi, **kw, label=(r"other symmetry lines: $\theta = 0, \pi$; $p = 0$; "
                                                                    r"$2p = -K\sin\theta$") if k == 0 else None)
    _, pts, _ = stable_area(K, 9, 11, 1000, return_points=True)
    styles = {1: ("o", "tab:red", "period 1 (accelerator modes)"), 2: ("s", "tab:green", "period 2"),
              4: ("^", "tab:purple", "period 4")}
    seen = set()
    for c in island_chains(K, pts, n=512):
        if not c["period"] or c["orbit"] is None or c["period"] not in styles:
            continue
        x = np.array(c["orbit"])
        orb = []
        for _ in range(c["period"]):
            orb.append(np.array([x[0] % TWO_PI, (x[1] + np.pi) % TWO_PI - np.pi]))
            x = np.array(step(*x, K))
        orb = np.array(orb)
        m, col, lab = styles[c["period"]]
        ax.plot(orb[:, 0], orb[:, 1], m, color=col, ms=9, mec="white", mew=1.2, label=lab if c["period"] not in seen else None)
        seen.add(c["period"])
    ax.set_xlim(0, TWO_PI)
    ax.set_ylim(-np.pi, np.pi)
    ax.set_xlabel(r"$\theta$")
    ax.set_ylabel(r"$p$")
    ax.set_title(f"K = {K}", fontsize=11)


def main():
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 6.6))
    for ax, K in zip(axes, (12.0, 12.75)):
        panel(ax, K)
    # one legend for both panels, below them, so that no island is hidden
    handles, labels = {}, {}
    for ax in axes:
        for h, l in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(l, h)
    fig.legend(list(handles.values()), list(handles.keys()), loc="lower center", ncol=3, fontsize=9, frameon=False, bbox_to_anchor=(0.5, 0.0))
    plt.tight_layout(rect=(0, 0.1, 1, 1))
    plt.savefig(os.path.join(OUT, "p4_phase_space.png"), dpi=150)
    print("wrote results/standard_map_2D/p4_phase_space.png")


if __name__ == "__main__":
    main()
