"""
Phase 4: figure "type II islets as accelerator modes of S o M" (data: islets_final.json; traces computed here along
the continued type II central orbit, as in p4_exact_ends.py).
 (a) tr D(S o M) = -(2 + K cos theta0) along the type II central orbit against X = (K - K_i) K_i for the first and the
     last copy below K = 100, with the accelerator trace 2 - K_eff at K_eff = sqrt(2 X) (the same rescaled position);
 (b) rescaled area K_i^2 A against X for accelerator mode n = 7 (X = (K - 2 pi n) 2 pi n) and type II K_i = 43.80, and
     the period-doubled accelerator mode n = 7 on the accelerator axes (it continues the type II curve beyond X = 8).

    python p4_fig_type2_accel.py     # -> results/standard_map_2D/p4_type2_accel.png
"""
import os, sys  # noqa: E401  -- repository paths, see project_paths.py at the repository root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from project_paths import R2D, R4D  # noqa: E402,F401
import json
import math
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from fast_quadtree import find_periodic_orbit, continue_orbit

OUT = R2D


def traces(r, Xs):
    Ki = r["Ki"]
    m = min(r["members"], key=lambda m: m["K"])
    h = min(1e-3, 0.02 / Ki)
    x, K0 = np.array(m["x"]), m["K"]
    out = []
    for X in Xs:
        K = Ki + X / Ki
        path = continue_orbit(x, K0, 2, (np.sign(K - K0) or 1.0) * h, K)
        if not path:
            out.append(np.nan)
            continue
        res = find_periodic_orbit(*path[-1][1], K, 2)
        if res is None:
            out.append(np.nan)
            continue
        x, K0 = res[0], K
        out.append(-(2 + K * math.cos(x[0])))
    return np.array(out)


def main():
    fin = json.load(open(os.path.join(OUT, "islets_final.json")))
    t2 = sorted([r for r in fin if r.get("family") == "type II (period 2)"], key=lambda r: r["Ki"])
    acc = sorted([r for r in fin if r.get("family") == "accelerator (period 1)"], key=lambda r: r["Ki"])
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))
    Xs = np.linspace(0.02, 7.98, 200)
    ax = axes[0]
    ax.plot(Xs, 2 - np.sqrt(2 * Xs), "-", color="tab:red", lw=2.4, alpha=0.6,
            label=r"accelerator mode: $\mathrm{tr}\,DM = 2 - K_{\mathrm{eff}}$, $K_{\mathrm{eff}} = \sqrt{2X}$")
    for r, ls, mk in ((t2[0], "--", "o"), (t2[-1], ":", "s")):
        tr = traces(r, Xs)
        ax.plot(Xs, tr, ls, color="k", lw=1.2, label=fr"type II, $K_i = {r['Ki']:.2f}$: $\mathrm{{tr}}\,D(S\circ M)$")
    ax.axhline(0, color="0.6", lw=0.7)
    ax.set_xlabel(r"$X = (K - K_i)\,K_i$")
    ax.set_ylabel("trace at the fixed point")
    ax.set_title(r"(a) type II orbit as a fixed point of $S\circ M$", fontsize=10)
    ax.set_xlim(0, 8)
    ax.set_ylim(-2.05, 2.05)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7.5, loc="upper right")
    ax = axes[1]
    ra = acc[6]
    rt = min(t2, key=lambda r: abs(r["Ki"] - ra["Ki"]))
    for r, ls, col, lab in ((ra, "-", "tab:red", fr"accelerator mode $n = 7$ ($K_i = {ra['Ki']:.2f}$)"),
                            (rt, "--", "k", fr"type II ($K_i = {rt['Ki']:.2f}$)")):
        c = np.array(r["A_curve"])
        ax.plot((c[:, 0] - r["Ki"]) * r["Ki"], c[:, 1] * r["Ki"] ** 2, ls, color=col, lw=1.4 if col == "k" else 2.2,
                alpha=1.0 if col == "k" else 0.6, label=lab)
    # the period-doubled accelerator mode n = 7, on the same axes (X = (K - 2 pi n) 2 pi n, area times (2 pi n)^2)
    dbl = sorted([r for r in fin if r.get("family") == "accelerator doubled (period 2)"], key=lambda r: r["Ki"])
    rd = min(dbl, key=lambda r: abs(r["Ki"] - ra["Kf"]))
    c = np.array(rd["A_curve"])
    ax.plot((c[:, 0] - ra["Ki"]) * ra["Ki"], c[:, 1] * ra["Ki"] ** 2, "-", color="tab:blue", lw=2.2, alpha=0.6,
            label=fr"period-doubled accelerator mode $n = 7$ ($K_i = {rd['Ki']:.2f}$)")
    ax.set_xlabel(r"$X = (K - K_i)\,K_i$  (accelerator modes: $K_i = 2\pi n$)")
    ax.set_ylabel(r"$K_i^2\,A$")
    ax.set_title("(b) rescaled islet area", fontsize=10)
    ax.set_xlim(0, 10.2)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="center right")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "p4_type2_accel.png"), dpi=200)
    print("wrote results/standard_map_2D/p4_type2_accel.png")


if __name__ == "__main__":
    main()
