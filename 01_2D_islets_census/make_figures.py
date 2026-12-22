"""Figures for the Phase 1 slides: symmetry-free detection vs the paper's symmetry lines, and the islet census."""
import os, sys  # noqa: E401  -- repository paths, see project_paths.py at the repository root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from project_paths import R2D, R4D  # noqa: E402,F401
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

from fast_quadtree import TWO_PI, classify_leak, stable_area, island_chains, step

OUT = R2D
MIN_W = 0.25          # windows narrower than this (in K) are drawn with this width so that they stay visible


def phase_space_figure(Ks=(12.0, 12.75), n=900):
    fig, axes = plt.subplots(1, len(Ks), figsize=(6.0 * len(Ks), 5.8))
    for ax, K in zip(axes, Ks):
        _phase_panel(ax, K, n)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "phase_space_symmetry_free.png"), dpi=150)


def _phase_panel(ax, K, n):
    g = (np.arange(n) + 0.5) / n * TWO_PI
    TH, P = np.meshgrid(g, g)
    isl = classify_leak(TH, P, K, 1000)
    ax.imshow(isl, origin="lower", extent=[0, TWO_PI, 0, TWO_PI], cmap=ListedColormap(["#d8e2ef", "#1b2a41"]),
              interpolation="nearest")
    th = np.linspace(0, TWO_PI, 400)
    ax.plot(th[th <= np.pi], 2 * th[th <= np.pi], "--", color="tab:orange", lw=1.6, label=r"lines scanned by Nieto et al. (2024): $p=2\theta$, $p=2\theta-2\pi$")
    ax.plot(th[th > np.pi], 2 * th[th > np.pi] - TWO_PI, "--", color="tab:orange", lw=1.6)
    _, pts, _ = stable_area(K, 9, 11, 1000, return_points=True)
    styles = {1: ("o", "tab:red", "period 1 (accelerator mode)"), 2: ("s", "tab:green", "period 2"),
              4: ("^", "tab:purple", "period 4")}
    seen = set()
    for c in island_chains(K, pts, n=512):
        if not c["period"] or c["orbit"] is None or c["period"] not in styles:
            continue
        x = np.array(c["orbit"])
        orb = []
        for _ in range(c["period"]):
            orb.append(x % TWO_PI)
            x = np.array(step(*x, K))
        orb = np.array(orb)
        m, col, lab = styles[c["period"]]
        ax.plot(orb[:, 0], orb[:, 1], m, color=col, ms=9, mec="white", mew=1.2,
                label=lab if c["period"] not in seen else None)
        seen.add(c["period"])
    ax.set_xlim(0, TWO_PI)
    ax.set_ylim(0, TWO_PI)
    ax.set_xlabel(r"$\theta$")
    ax.set_ylabel(r"$p$")
    ax.set_title(f"K = {K}: islands found without symmetry lines (dark)", fontsize=11)
    ax.legend(loc="upper left", fontsize=8, framealpha=0.95)


def census_timeline():
    islets = json.load(open(os.path.join(OUT, "islets_final.json")))
    fams = [("type I (period 4)", "tab:purple"), ("type II (period 2)", "tab:green"),
            ("accelerator (period 1)", "tab:red"), ("accelerator doubled (period 2)", "tab:orange")]
    fig, ax = plt.subplots(figsize=(11, 3.4))
    for y, (fam, col) in enumerate(fams):
        for r in islets:
            if r.get("family") == fam:
                ax.barh(y, max(r["dK_1pct"], MIN_W), left=r["Ki"], height=0.6, color=col)
    others = [r for r in islets if not r.get("family")]
    for r in others:
        ax.barh(len(fams), max(r["dK"], MIN_W), left=r["Ki"], height=0.6, color="0.6")
    ax.set_yticks(range(len(fams) + 1))
    ax.set_yticklabels([f for f, _ in fams] + [f"other islets ({len(others)})"], fontsize=9)
    ax.set_xlabel("K")
    ax.set_xlim(6, 100)
    ax.grid(axis="x", alpha=0.3)
    ax.set_title("Islets of the symmetry-free census (K \u2264 50; types I and II continued to K \u2248 97)")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "census_timeline.png"), dpi=150)


if __name__ == "__main__":
    import sys
    if "phase" in sys.argv:
        phase_space_figure()
    if "timeline" in sys.argv:
        census_timeline()
