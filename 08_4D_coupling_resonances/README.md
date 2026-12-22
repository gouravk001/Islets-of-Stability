# 08 — 4D islets: dependence on coupling, resonances and exchange of action

Article: Sect. 5.3 (dependence on coupling; Fig. 5 data from folder 06, Fig. 6), Proposition on the two monodromy
blocks; SI Sect. S4.

The synchronized orbit of period q has two 2×2 monodromy blocks, a symmetric one (the 2D standard map) and an
antisymmetric one (a_t → a_t + 2ε). Where a block is elliptic its rotation number is ν = arccos(tr/2)/(2π). These
scripts follow ν_s and ν_a along every 4D window, locate the low-order resonances m_s ν_s + m_a ν_a = k, measure the
fraction of the hypervolume the coupling keeps along the window, and analyse the shape of the surviving region in
the plane of the two subsystem actions (exchange of action between the subsystems).

## Scripts

| Script / subcommand | What it does | Writes (in `results/coupled_maps_4D/`) |
|---|---|---|
| `resonance_analysis.py rotation` | rotation numbers of both blocks along every 4D window (41 islets, ε = 0.01 and 0.1), resonance crossings up to order 6 | `resonance_rotation.json` |
| `resonance_analysis.py check_rotation` | independent checks: accelerator traces against the closed form, eigenphases of the full 4×4 monodromy matrix against the block rotation numbers (prints PASS/FAIL) | (printed) |
| `resonance_analysis.py ratio` | R = V4(ε)/V4(0) along the windows | `resonance_ratio.jsonl` |
| `resonance_analysis.py exchange` / `exchange_report` | survival in the plane of the two subsystem actions for five islets at several ε | `resonance_exchange.json`, `resonance_exchange_summary.json` |
| `resonance_analysis.py exchange_shape` | shape of the survival boundary: logistic fit in the p-norm of the two actions (p = 1: complete exchange of action) | `resonance_exchange_shape.json` |
| `p5_resonance_dips.py` | SI Table S3 and the reliability statements of Sect. 5.3: R, its error and V4(0)/max V4(0) at the two samples on each side of every 1:4 and 1:3 crossing, the type II minimum near 1:2, the median of R between the features, the weight of samples with small V4(0) in the 5D volume (reads stored files only) | `p5_resonance_dips.json` |
| `resonance_figure.py` | original Fig. 6: (a) R along the window with the 1:4 and 1:3 crossings, (b) survival in the action plane, (c) best-fit p against ε; the article's Fig. 6 is the same data redrawn by `12_figures/p6_figures.py` (through `p5_figures.py`) | `fig_resonance_exchange.png` |
| `phase3_sumres.py freq` / `ratio` / `report` / `twist` | type II islets: does the loss feature near the peak follow the sum resonance ν_s + ν_a = 1 when ε changes? Unfolded frequencies, R(X; ε), dip positions against three predictions, rotation number against amplitude at ε = 0 | `p3_sumres_freq.json`, `p3_sumres_ratio.jsonl`, `p3_sumres_report.json`, `p3_sumres_twist.json` |

```
python 08_4D_coupling_resonances/resonance_analysis.py rotation
python 08_4D_coupling_resonances/resonance_analysis.py check_rotation
python 08_4D_coupling_resonances/resonance_analysis.py ratio             # expensive (process pool)
python 08_4D_coupling_resonances/resonance_analysis.py exchange          # expensive (process pool)
python 08_4D_coupling_resonances/resonance_analysis.py exchange_report
python 08_4D_coupling_resonances/resonance_analysis.py exchange_shape
python 08_4D_coupling_resonances/resonance_figure.py
python 08_4D_coupling_resonances/p5_resonance_dips.py
python 08_4D_coupling_resonances/phase3_sumres.py freq
python 08_4D_coupling_resonances/phase3_sumres.py ratio                  # expensive
python 08_4D_coupling_resonances/phase3_sumres.py report
python 08_4D_coupling_resonances/phase3_sumres.py twist
```

The peak hypervolume against ε (0 … 2.5) and the windows at large ε (`coupling.json`) come from
`06_4D_islets_windows_census/phase3_census.py coupling`; Fig. 5 is drawn by `12_figures/article_figures_bw.py`.
`resonance_analysis.py` has further subcommands (`reproduce`, `check_gaps`, `exchange_validate`, `ratio_report`,
`exchange_tests`) whose outputs the article does not use; they are not included.

**Peak K.** `rotation` and `exchange` were run (27 Nov) before the census curves were re-measured (28 Nov, folder 06);
for the islets whose peak then moved, they read the earlier peak `K_peak_v1` of `census.json` (comment at those
lines; see `06_4D_islets_windows_census/README.md`). With this, `rotation` reproduces the stored
`resonance_rotation.json` (apart from the run times), and the K of every `exchange` task equals the K stored in
`resonance_exchange.json`. `phase3_sumres.py freq` was run after the re-measurement and uses `K_peak`.
