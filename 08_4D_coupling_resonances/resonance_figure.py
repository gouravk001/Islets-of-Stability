"""
Paper figure for the resonance / exchange analysis (reads stored results only):
  (a) R = V4(eps)/V4(0) along the window, accelerator modes n = 2, 4, 8, 12, eps = 0.01, with the central orbit's
      1:4 and 1:3 resonance crossings (resonance_ratio.jsonl, resonance_rotation.json);
  (b) survival probability in the plane of the two subsystem actions, accelerator n = 8 at three couplings
      (resonance_exchange.json);
  (c) best-fit exponent p of the survival boundary against eps for the five islets (resonance_exchange_shape.json).
Grey-scale and marker shapes only, so the figure reads in black and white.

    python 08_4D_coupling_resonances/resonance_figure.py      # -> results/coupled_maps_4D/fig_resonance_exchange.png (Figure 6)
"""
import os, sys  # noqa: E401  -- repository paths, see project_paths.py at the repository root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from project_paths import R2D, R4D  # noqa: E402,F401
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
R = R4D
FIG = os.path.join(R4D, "fig_resonance_exchange.png")  # copied to figures/Figure_6.png by 12_figures/collect_figures.py


def main():
    rows = [json.loads(l) for l in open(os.path.join(R, "resonance_ratio.jsonl"))]
    cen = {(r["family"], r["label"]): r for r in json.load(open(os.path.join(R, "census.json")))["islets"]}
    rot = {(r["family"], r["label"]): r for r in json.load(open(os.path.join(R, "resonance_rotation.json")))["islets"]}
    ex = json.load(open(os.path.join(R, "resonance_exchange.json")))
    shape = json.load(open(os.path.join(R, "resonance_exchange_shape.json")))

    fig = plt.figure(figsize=(12, 7.2))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.05], hspace=0.42, wspace=0.32)
    # (a)
    ax = fig.add_subplot(gs[0, :2])
    marks = {"n=2": ("o", "0.0"), "n=4": ("s", "0.35"), "n=8": ("^", "0.55"), "n=12": ("D", "0.75")}
    for lab, (m, col) in marks.items():
        rr = sorted([r for r in rows if r["family"] == "accelerator" and r["label"] == lab and r["ok"]], key=lambda r: r["K"])
        Ki = cen[("accelerator", lab)]["Ki"]
        X = np.array([(r["K"] - Ki) * Ki for r in rr])
        Rv = np.array([r["V_0.01"] / r["qa2"] for r in rr])
        E = np.array([r["err_0.01"] / r["qa2"] for r in rr])
        ax.errorbar(X, Rv, yerr=E, fmt=m + "-", color=col, mfc="white" if m != "o" else col, ms=4, lw=0.8,
                    capsize=0, label=lab)
    rr = rot[("accelerator", "n=8")]
    for key, name in (("4,0,1", "1:4"), ("3,0,1", "1:3")):
        for x in rr["crossings"].get(key, []):
            ax.axvline(x, color="0.3", ls="--", lw=0.8)
            ax.text(x + 0.05, 1.27, name, ha="left", fontsize=9)
    ax.set_xlabel(r"$(K - K_i)K_i$")
    ax.set_ylabel(r"$V_4(\epsilon)\,/\,V_4(0)$")
    ax.set_ylim(0, 1.35)
    ax.set_title(r"(a) accelerator modes, $\epsilon = 0.01$: hypervolume kept along the window", fontsize=10)
    ax.legend(fontsize=8, ncol=4, loc="lower left")
    # (c)
    ax = fig.add_subplot(gs[0, 2])
    eps = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3]
    sty = {"accelerator|n=2": ("o", "0.0"), "accelerator|n=8": ("^", "0.45"), "type II|K_i=24.81": ("s", "0.0"),
           "type II|K_i=50.11": ("D", "0.45"), "type I|K_i=21.90": ("v", "0.25")}
    for key, (m, col) in sty.items():
        p = [shape[key][str(e)]["p_best"] for e in eps]
        ax.semilogx(eps, p, m + "-", color=col, mfc="white", ms=5, lw=0.8, label=key.replace("|", " "))
    ax.axhline(1, color="0.5", lw=0.6, ls=":")
    ax.set_xlabel(r"$\epsilon$")
    ax.set_ylabel("best-fit exponent $p$ of the boundary")
    ax.set_title("(c) shape of the surviving region", fontsize=10)
    ax.legend(fontsize=6.5, loc="upper right")
    # (b)
    r8 = [r for r in ex["islets"] if r["family"] == "accelerator" and r["label"] == "n=8"][0]
    A1, A2 = np.array(r8["A1"]), np.array(r8["A2"])
    allA = np.sort(np.concatenate([A1, A2]))
    u1 = np.searchsorted(allA, A1, side="right") / allA.size
    u2 = np.searchsorted(allA, A2, side="right") / allA.size
    H, _, _ = np.histogram2d(u1, u2, bins=20, range=[[0, 1], [0, 1]])
    for j, e in enumerate((0.003, 0.03, 0.1)):
        ax = fig.add_subplot(gs[1, j])
        s = np.array(r8["esc"][str(e)]) > r8["T"]
        Hs, _, _ = np.histogram2d(u1[s], u2[s], bins=20, range=[[0, 1], [0, 1]])
        im = ax.imshow((Hs / np.maximum(H, 1)).T, origin="lower", extent=[0, 1, 0, 1], vmin=0, vmax=1, cmap="gray")
        ax.plot([0, 1], [1, 0], color="0.6", ls="--", lw=0.8)
        ax.set_title(fr"(b) accelerator $n = 8$, $\epsilon = {e}$", fontsize=10)
        ax.set_xlabel(r"action fraction $u_1$")
        if j == 0:
            ax.set_ylabel(r"action fraction $u_2$")
        if j == 2:
            cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            cb.set_label("fraction surviving $T = 10^4$", fontsize=8)
    fig.savefig(FIG, dpi=150, bbox_inches="tight")
    print("wrote", FIG)


if __name__ == "__main__":
    main()
