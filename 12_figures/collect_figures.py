"""Copies the article's figures into figures/ under the journal's file names: Figure_1.pdf ... Figure_8.pdf (article),
Figure_S1.pdf ... Figure_S6.pdf (Supplementary Information) and Graphical_abstract.pdf/.png.

The figures are drawn first by p6_figures.py, which writes them into results/coupled_maps_4D/ (table below); this
script only copies them. If poppler's `pdftoppm` is installed it also writes a 300-dpi PNG of every figure
(Figure_N.png); the graphical abstract's PNG (1600 x 800 px) is written by p6_figures.py itself.

    python 12_figures/p6_figures.py          # draw the figures
    python 12_figures/collect_figures.py     # results/coupled_maps_4D/p6_*.pdf -> figures/
"""
import os, sys  # noqa: E401  -- repository paths, see project_paths.py at the repository root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from project_paths import R4D, FIGURES  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402

# journal file name: file written by p6_figures.py into results/coupled_maps_4D/
FIGS = {
    "Figure_1.pdf": "p6_fig1_phase_space.pdf",
    "Figure_2.pdf": "p6_fig2_power_laws_2d.pdf",
    "Figure_3.pdf": "p6_fig3_type2_accel.pdf",
    "Figure_4.pdf": "p6_fig4_power_laws_4d.pdf",
    "Figure_5.pdf": "p6_fig5_coupling.pdf",
    "Figure_6.pdf": "p6_fig6_resonance_exchange.pdf",
    "Figure_7.pdf": "p6_fig7_unequal_k.pdf",
    "Figure_8.pdf": "p6_fig8_leakage.pdf",
    "Figure_S1.pdf": "p6_figS1_census_timeline.pdf",
    "Figure_S2.pdf": "p6_figS2_area_rescaled_2d.pdf",
    "Figure_S3.pdf": "p6_figS3_satellites.pdf",
    "Figure_S4.pdf": "p6_figS4_v4_rescaled.pdf",
    "Figure_S5.pdf": "p6_figS5_full_islets.pdf",
    "Figure_S6.pdf": "p6_figS6_leakage_frequency.pdf",
    "Graphical_abstract.pdf": "p6_graphical_abstract.pdf",
    "Graphical_abstract.png": "p6_graphical_abstract.png",
}
DPI = 300


def main():
    os.makedirs(FIGURES, exist_ok=True)
    have_pdftoppm = shutil.which("pdftoppm") is not None
    for dst, name in FIGS.items():
        path = os.path.join(R4D, name)
        if not os.path.exists(path):
            print(f"{dst:24s} missing {path} -- run 12_figures/p6_figures.py first")
            continue
        out = os.path.join(FIGURES, dst)
        shutil.copy(path, out)
        print(f"{dst:24s} <- {path}")
        if dst.startswith("Figure_") and have_pdftoppm:
            subprocess.run(["pdftoppm", "-r", str(DPI), "-singlefile", "-png", out, out[:-4]], check=True)
            print(f"{dst[:-4] + '.png':24s} <- {dst} at {DPI} dpi")
    if not have_pdftoppm:
        print("pdftoppm not found: the PNG files in figures/ were not updated")


if __name__ == "__main__":
    main()
