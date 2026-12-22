# 12 — Figures of the article and the Supplementary Information

The files in `figures/` are the figures as printed in the article (Figure_1 … Figure_8), in the Supplementary
Information (Figure_S1 … Figure_S6) and the graphical abstract, as vector PDF (the files used in the article) and as
PNG at 300 dpi (rasterized from the PDF). They are drawn by `p6_figures.py` at the final sizes of the journal's
artwork guidelines (Nonlinear Dynamics, a large-sized Springer journal): 174 mm (6.85 in) for figures spanning both
columns and 84 mm (3.31 in) for Fig. 5 (one column); the SI figures are 6.54 in wide, the text width of the SI. The
article template (Springer Nature `sn-jnl`, option `iicol`) prints Figs. 1–8 slightly smaller, at its own text and
column widths (scale 0.920 and 0.905). All text is 9 pt in Liberation Sans (metrically identical to Arial); sub- and
superscripts inside formulas are 6.3 pt. The images inside Figs. 1 and 6 are at 600 dpi.

How the figures are drawn:

* **Figs. 2, 4, 6, 8**: `p5_figures.py` (the plotting code of the original scripts, laid out for print), called by
  `p6_figures.py` with the page width set to 174 mm; `p6_figures.py` then cuts the panel headings to the panel letter
  (keeping short identifiers such as ε = 0.003) and names the quantities of Figs. 2 and 4 on their y axes. Fig. 6,
  drawn in grey by `p5_figures.py`, is then recoloured: the islet families in the colours and line styles of Figs. 5
  and 8 (accelerator modes red, solid; type II green, dashed; type I blue, dash-dot), the members of a family in
  lighter or darker shades of its colour (darker: larger n or K_i), and the survival maps (c)–(e) on a one-hue scale
  from light to dark (darker: more points survive). Every islet keeps its own marker, so the figure can also be read
  in black and white.
* **The other ten figures**: `p6_figures.py` runs the original script of the figure (table) in memory, with saving
  disabled and every file the script opens for writing redirected to a temporary folder, so no result file is
  touched. It then changes only the appearance: size, font, line widths, marker sizes, panel letters (a), (b), …
  instead of panel titles, and legends. The plotted data are those of the original script.
* **Graphical abstract** (6.4 × 3.2 in; PNG 1600 × 800 px): two panels re-plotted from the data arrays of Fig. 5 and
  Fig. 8(a), taken from the figures drawn by the original scripts.

| Figure | Content | Original script (function) | Written by `p6_figures.py` to `results/coupled_maps_4D/` |
|---|---|---|---|
| 1 | islands found by the census at K = 12.0 and 12.75, with the symmetry lines | `04_2D_exact_results_symmetry/p4_fig_phase_space.py` (`main`) | `p6_fig1_phase_space.pdf` |
| 2 | 2D power laws (ΔK, max A, V against K_i) | `12_figures/article_figures_bw.py` (`power_laws_2d`), via `p5_figures.py` | `p6_fig2_power_laws_2d.pdf` |
| 3 | type II islets as accelerator modes of S∘M | `04_2D_exact_results_symmetry/p4_fig_type2_accel.py` (`main`) | `p6_fig3_type2_accel.pdf` |
| 4 | 4D power laws | `07_4D_converged_hypervolumes/phase1_figures.py` (`main`, first figure), via `p5_figures.py` | `p6_fig4_power_laws_4d.pdf` |
| 5 | synchronized hypervolume relative to ε = 0, at the census peak | `12_figures/article_figures_bw.py` (`coupling`) | `p6_fig5_coupling.pdf` |
| 6 | resonances and exchange of action: (a) R, (b) best-fit p, (c)–(e) survival maps | `08_4D_coupling_resonances/resonance_figure.py` (`main`), via `p5_figures.py` | `p6_fig6_resonance_exchange.pdf` |
| 7 | unequal kicks | `09_4D_unequal_kicks_K1_K2/unequal_k_figure.py` (`unequal_k_figure`) | `p6_fig7_unequal_k.pdf` |
| 8 | leakage: (a)–(c) L(T), (d) L(10^6) against K_i, (e) α(T), (f) late loss per decade | `10_4D_leakage/p4_fig_leakage.py` (`leakage_figure`), via `p5_figures.py` | `p6_fig8_leakage.pdf` |
| S1 | parameter ranges of the census islets | `01_2D_islets_census/make_figures.py` (`census_timeline`) | `p6_figS1_census_timeline.pdf` |
| S2 | rescaled 2D area curves | `01_2D_islets_census/islet_census.py` (`report`, second figure) | `p6_figS2_area_rescaled_2d.pdf` |
| S3 | satellite families | `05_2D_satellite_families/p4_fig_families.py` (`main`) | `p6_figS3_satellites.pdf` |
| S4 | rescaled synchronized V4 curves | `07_4D_converged_hypervolumes/phase1_figures.py` (`main`, second figure) | `p6_figS4_v4_rescaled.pdf` |
| S5 | full islets | `07_4D_converged_hypervolumes/phase1_figures.py` (`main`, third figure) | `p6_figS5_full_islets.pdf` |
| S6 | frequency analysis of the leaking orbits | `10_4D_leakage/phase3_figures.py` (`freq_figure`) | `p6_figS6_leakage_frequency.pdf` |
| GA | graphical abstract | data of Figs. 5 and 8(a) | `p6_graphical_abstract.pdf`, `p6_graphical_abstract.png` |

Run directly, each original script still writes its earlier version of the figure (PNG, in the layout of earlier
drafts) into the result folders; those files are not used in the article.

## Scripts

| Script | What it does |
|---|---|
| `p6_figures.py` | all 14 figures and the graphical abstract at their final size for the journal (see above). `verify` draws every original figure again and checks that each data array it plots (lines, error bars, bands, images, bars) is plotted in the matching panel of the new figure, value for value; `audit` checks the page size of every figure, the font sizes and fonts written into each PDF, the resolution of its images, the thinnest line and that no ink reaches the edge of the figure. |
| `p5_figures.py` | the plotting code of Figs. 2, 4, 6 and 8 laid out for print (Fig. 6 panels reordered to (a)–(e), Fig. 8 panels labelled (a)–(f)); used by `p6_figures.py`. Run alone it draws them at the width of an earlier single-column layout (6.48 in); its `verify` checks their data against the original figures. |
| `article_figures_bw.py` | original scripts of Figs. 2 and 5, drawn so that they can be read in black and white (every series has its own marker and line style). It repeats the plotting code of `islet_census.py report` and `phase3_census.py report` and writes no data file. |
| `collect_figures.py` | copies the files written by `p6_figures.py` into `figures/` under the journal's file names and, if poppler's `pdftoppm` is installed, writes a 300-dpi PNG of every figure. |

```
python 12_figures/p6_figures.py            # -> results/coupled_maps_4D/p6_*.pdf, p6_graphical_abstract.png
python 12_figures/p6_figures.py verify     # same data as the figures drawn by the original scripts
python 12_figures/p6_figures.py audit      # sizes, font sizes, fonts, image resolution, line widths
python 12_figures/collect_figures.py       # results/coupled_maps_4D/p6_* -> figures/
```

## Checks

* `p6_figures.py verify`, run in this repository: every data array of all 14 figures equals that of the figure drawn
  by its original script (ALL DATA IDENTICAL). The original scripts' attempts to write files were redirected; no file
  of `results/` changed.
* `p6_figures.py audit`: every figure has exactly its final width; apart from sub- and superscripts in formulas
  (6.3 pt; 7.0–7.7 pt in the graphical abstract, whose other text is 10–11 pt) no text is smaller than 9 pt; the only
  font is Liberation Sans; the images are at 600 ppi; the thinnest line is 0.40 pt; no ink comes closer than 1 pt to
  the edge of a figure.
* The PDF files in `figures/` are the article's figure files. The PDF files drawn by `p6_figures.py` in this repository
  are identical to them byte for byte apart from the creation date written into each file.
* `collect_figures.py`, run after `p6_figures.py`, reproduces every file in `figures/` (the PDF files apart from their
  creation date, the PNG files byte for byte).

`article_figures_bw.py` also drew two leakage panels that are not in the article (Fig. 8 is drawn from
`10_4D_leakage/p4_fig_leakage.py`). In this repository they were removed, together with their inputs.
