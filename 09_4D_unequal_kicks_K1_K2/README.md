# 09 — 4D islets with unequal kick strengths K₁ ≠ K₂

Article: Sect. 5.4 (unequal kick strengths, Fig. 7, Eq. for V4(K₁, K₂; ε)).

    p₁' = p₁ + K₁ sin θ₁ + ε sin(θ₁ − θ₂),   p₂' = p₂ + K₂ sin θ₂ − ε sin(θ₁ − θ₂)

With K₁ ≠ K₂ the diagonal is no longer invariant, so every 4D islet is a coupled pair of 2D islands. Subsystem 1
sits in accelerator mode n₁ and subsystem 2 in mode n₂ (n₁ ≤ n₂, nᵢ ∈ {1, 2, 3, 4, 6, 8}: 21 pairs), each 25% of the
way through its stability window. The full islet (both mirror chains in each subsystem) is measured at
ε = 0, 0.01, 0.1, 0.3 with the leak test of the article (N = 10⁵, T = 10⁴). The coupled period-1 orbits are found by
Newton continuation in ε (tolerance 10⁻¹²).

## Scripts

| Script / subcommand | What it does | Writes (in `results/coupled_maps_4D/`) |
|---|---|---|
| `unequal_k.py run` | V4 of the 21 pairs at the four couplings; at ε = 0 also the product A₁A₂ of the 2D areas (500 × 500 grid per chain box) | `unequal_k.json` |
| `unequal_k_homogeneity.py` | degree of homogeneity: at each ε, slope of ln V4 against ln K₁ within every group of fixed ratio n₂/n₁ with at least two pairs | `unequal_k_homogeneity.json` (compares with the stored file; `--write` overwrites it) |
| `unequal_k_figure.py` | Fig. 7: (a) retained fraction V4(ε)/V4(0) against K₂/K₁, (b) V4 = A₁A₂ at ε = 0 | `fig_unequal_k.png` |

```
python 09_4D_unequal_kicks_K1_K2/unequal_k.py run              # expensive (process pool)
python 09_4D_unequal_kicks_K1_K2/unequal_k_homogeneity.py
python 09_4D_unequal_kicks_K1_K2/unequal_k_figure.py
```

## Notes

* `unequal_k_figure.py` is new in this repository: in the project the same function was part of the figure
  collection script. The drawing code is unchanged; only the input and output paths differ. Its output is
  pixel-identical to the figure of the project from which the article was built; the article's Fig. 7 is this figure
  restyled for print by `12_figures/p6_figures.py` (same data).
* `unequal_k.py report` writes `unequal_k_report.json` (free fits of V4 ∝ K₁ᵃ K₂ᵇ and ranges of the retained
  fraction). The article does not quote it, so the file is not included; the subcommand regenerates it from
  `unequal_k.json`.
* The ratios R quoted in Sect. 5.4 are read directly from `unequal_k.json` (V4 at ε divided by V4 at ε = 0 for the
  same pair).
