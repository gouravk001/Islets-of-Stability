"""
Article figures redrawn so that they can be read in black and white (review: "check that all figures are readable
in black and white"): every series gets its own marker and line style besides its colour. The data and the panels
are those of the original figures; the computations are copied from the scripts that made them, and nothing here
writes a data file (those scripts also rewrite fits.json, ... and must not be rerun only for a figure).

  bw_power_laws_2d.png   (Figure 2) islet_census.py report (power_laws.png): Delta K (1%-area), max A, V against K_i;
                         data results/standard_map_2D/islets_final.json, fits.json
  bw_coupling.png        (Figure 5) phase3_census.report (coupling.png): V4(eps)/V4(0) at the census peak K;
                         data results/coupled_maps_4D/coupling.json

    python 12_figures/article_figures_bw.py      # -> results/coupled_maps_4D/bw_power_laws_2d.png, bw_coupling.png

(Repository version: the two leakage panels this script also drew, bw_leakage.png and bw_leakage_onset.png, are not
in the paper -- Figure 8 is drawn by 10_4D_leakage/p4_fig_leakage.py -- and were removed together with their inputs.)
"""
import os, sys  # noqa: E401  -- repository paths, see project_paths.py at the repository root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from project_paths import R2D, R4D  # noqa: E402,F401
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = R4D
P1 = R2D
MARK = ["o", "s", "^", "D", "v", "P", "X", "*", "h"]
LS = ["-", "--", "-.", ":", (0, (5, 1)), (0, (3, 1, 1, 1, 1, 1))]


def power_laws_2d():
    isl = json.load(open(os.path.join(P1, "islets_final.json")))
    fits = json.load(open(os.path.join(P1, "fits.json")))
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))
    for j, fam in enumerate(fits):
        rs = [r for r in isl if r.get("family") == fam and r["maxA"] > 0]
        Ki = np.array([r["Ki"] for r in rs])
        for ax, key in zip(axes, ("dK_1pct", "maxA", "V")):
            Y = np.array([r[key] for r in rs])
            f = fits[fam][key]
            line, = ax.loglog(Ki, Y, MARK[j], ms=5, mfc="white" if j % 2 else None, label=f"{fam}: {f['slope']:.3f}")
            xs = np.linspace(Ki.min(), Ki.max(), 50)
            ax.loglog(xs, 10 ** f["intercept"] * xs ** f["slope"], linestyle=LS[j], lw=1, color=line.get_color())
    for ax, key, theory in zip(axes, (r"length $\Delta K$", r"max area max$(A)$", r"volume $V$"), (-1, -2, -3)):
        ax.set_xlabel(r"$K_i$ (K at which the islet is born)")
        ax.set_title(f"{key}  —  expected slope {theory}")
        ax.grid(alpha=0.3, which="both")
        ax.legend(fontsize=8, title="fitted slope", title_fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "bw_power_laws_2d.png"), dpi=140)
    plt.close(fig)


def coupling():
    cp = json.load(open(os.path.join(OUT, "coupling.json")))
    labels = {int(k): v for k, v in cp["labels"].items()}
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    for i in sorted({v["i"] for v in cp["volumes"]}):
        vv = sorted([v for v in cp["volumes"] if v["i"] == i], key=lambda v: v["eps"])
        v0 = vv[0]["V"]
        eps = [v["eps"] for v in vv]
        ratio = [v["V"] / v0 if v0 else 0 for v in vv]
        acc = labels[i].startswith("accel")
        ax.plot(eps, ratio, "o-" if acc else "s--", ms=3.5, lw=1, mfc=None if acc else "white",
                color="tab:red" if acc else "tab:green", alpha=0.8)
    ax.plot([], [], "o-", color="tab:red", label="accelerator modes n = 1–8")
    ax.plot([], [], "s--", mfc="white", color="tab:green", label="type II islets")
    ax.axvline(2.0, color="k", ls=":", lw=1)
    ax.text(2.03, 0.9, "accelerator 4D islet\ndestroyed for ε ≥ 2 (exact)", fontsize=8)
    ax.set_xlabel(r"coupling $\epsilon$")
    ax.set_ylabel(r"$V_4(\epsilon)\,/\,V_4(0)$ at fixed K")
    ax.set_title("Strong coupling: every copy loses the same fraction")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "bw_coupling.png"), dpi=140)
    plt.close(fig)



if __name__ == "__main__":
    power_laws_2d()
    coupling()
    print("written: bw_power_laws_2d.png (Figure 2), bw_coupling.png (Figure 5)")
