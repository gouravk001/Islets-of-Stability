"""Figure 7 of the article (Sect. 5.4, unequal kicks K1 != K2), drawn from results/coupled_maps_4D/unequal_k.json
(written by unequal_k.py):
  (a) retained fraction V4(eps)/V4(0) against the mode ratio K2/K1 ~ n2/n1, for eps = 0.01, 0.1, 0.3, with the median
      over the pairs that share a ratio;
  (b) the uncoupled check V4 = A1 A2 at eps = 0 against K1 K2.

    python 09_4D_unequal_kicks_K1_K2/unequal_k_figure.py     # -> results/coupled_maps_4D/fig_unequal_k.png
                                                             #    (copied to figures/Figure_7.png by collect_figures.py)

Repository version: the function was part of docs/article/collect_figures.py in the project; the drawing code is
unchanged, only the output goes to the result folder.
"""
import os, sys  # noqa: E401  -- repository paths, see project_paths.py at the repository root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from project_paths import R2D, R4D  # noqa: E402,F401
import json

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def unequal_k_figure():
    path = os.path.join(R4D, "unequal_k.json")
    if not os.path.exists(path):
        return
    res = json.load(open(path))
    base = {(r["n1"], r["n2"]): r for r in res if r["eps"] == 0}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    marks = {1: "o", 2: "s", 3: "^", 4: "D", 6: "v", 8: "P"}
    for e, col, ls in zip((0.01, 0.1, 0.3), ("tab:blue", "tab:orange", "tab:red"), ("-", "--", ":")):
        groups = {}
        for r in res:
            if r["eps"] != e or not base.get((r["n1"], r["n2"])) or r["V"] <= 0:
                continue
            ratio, R = r["n2"] / r["n1"], r["V"] / base[(r["n1"], r["n2"])]["V"]
            axes[0].semilogx(ratio, R, marks[r["n1"]], color=col, ms=5, mfc="none" if r["n1"] == 1 else col)
            groups.setdefault(round(ratio, 9), []).append(R)
        # median over the pairs with the same mode ratio, one line style per coupling (readable in black and white)
        xs = sorted(groups)
        axes[0].semilogx(xs, [np.median(groups[x]) for x in xs], ls, color=col, lw=1, label=f"ε = {e} (median)")
    for n1, m in marks.items():
        axes[0].plot([], [], m, color="0.4", mfc="none" if n1 == 1 else "0.4", label=f"$n_1$ = {n1}")
    axes[0].set_xlabel(r"$K_2/K_1 \approx n_2/n_1$")
    axes[0].set_ylabel(r"retained fraction $V_4(\epsilon)/V_4(0)$")
    axes[0].set_title("Coupling effect depends only on the ratio of the modes")
    axes[0].grid(alpha=0.3, which="both")
    axes[0].legend(fontsize=7, ncol=2)
    rows = sorted(base.values(), key=lambda r: r["K1"] * r["K2"])
    axes[1].loglog([r["K1"] * r["K2"] for r in rows], [r["V"] for r in rows], "ko", ms=4, label=r"$\epsilon = 0$: $V_4$")
    axes[1].loglog([r["K1"] * r["K2"] for r in rows], [r["A1A2"] for r in rows], "r+", ms=8, label=r"$A_1A_2$ (2D)")
    axes[1].set_xlabel(r"$K_1K_2$")
    axes[1].set_ylabel(r"$V_4$")
    axes[1].set_title(r"Uncoupled check: $V_4 = A_1 A_2$")
    axes[1].grid(alpha=0.3, which="both")
    axes[1].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(R4D, "fig_unequal_k.png"), dpi=200)


if __name__ == "__main__":
    unequal_k_figure()
    print("wrote results/coupled_maps_4D/fig_unequal_k.png")
