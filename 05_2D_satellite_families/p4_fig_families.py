"""
Phase 4: SI figure of the three satellite families (p4_families_measured.json): rescaled area K_i^2 A against the
family's rescaled position -- K_eff^2 = K^2 - (2 pi n)^2 for the 1:3 and 1:4 satellites of accelerator mode n,
X = (K - K_i^II) K_i^II for the period-4 satellites of type II copy K_i^II -- for every copy (darker = larger K_i).
Samples at which the satellite island is still part of its parent's island count as zero (p4_families.py).

    python p4_fig_families.py     # -> results/standard_map_2D/p4_fig_families.png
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

import p4_families as F

OUT = R2D


def main():
    meas = json.load(open(os.path.join(OUT, "p4_families_measured.json")))
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
    xl = {"acc13": r"$K_{\mathrm{eff}}^2 = K^2 - (2\pi n)^2$", "acc14": r"$K_{\mathrm{eff}}^2 = K^2 - (2\pi n)^2$",
          "t2s4": r"$X = (K - K_i^{\mathrm{II}})\,K_i^{\mathrm{II}}$"}
    for ax, fam in zip(axes, ("acc13", "acc14", "t2s4")):
        rows = sorted([r for r in meas if r["family"] == fam], key=lambda r: r["Ki"])
        cmap = plt.get_cmap("viridis_r")
        for k, r in enumerate(rows):
            c = np.array(r["A_curve"])
            s = np.array([F.s_of_K(fam, r["parent_copy"], K) for K in c[:, 0]])
            ax.plot(s, c[:, 1] * r["Ki"] ** 2, color=cmap(0.15 + 0.8 * k / max(1, len(rows) - 1)), lw=0.9,
                    label=f"$K_i = {r['Ki']:.1f}$" if k in (0, len(rows) // 2, len(rows) - 1) else None)
        ax.set_title(F.FAM[fam]["label"], fontsize=10)
        ax.set_xlabel(xl[fam])
        ax.set_ylabel(r"$K_i^2\,A$")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "p4_fig_families.png"), dpi=180)
    print("wrote results/standard_map_2D/p4_fig_families.png")


if __name__ == "__main__":
    main()
