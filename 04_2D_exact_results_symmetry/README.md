# 04 — 2D exact results and symmetry

Article: Sect. 3 (exact results: Propositions on the window ends and on type II islets as accelerator modes of
S∘M), Sect. 4 (symmetry of the census islets: Table 1 columns "off the lines" and "only on S-lines", Proposition on
the symmetry lines), Fig. 1, Fig. 3.

## Scripts

| Script | What it does | Writes (in `results/standard_map_2D/`) |
|---|---|---|
| `p4_exact_ends.py` | checks the algebra of the exact window ends numerically: type I central chain ends on the period-4 orbit through (π/2, 0) at K = (2m+1)π; type II islets end at K = √((2πn)² + 4); tr D(S∘M) along the type II central orbit against the accelerator trace at K_eff = √(2X); rescaled areas K_i²A | `p4_exact_ends.json` |
| `p4_exact_ends_pivot.py` | run after `p4_exact_ends.py`: the type II central orbit continued to K = 2πn − 10⁻⁷ lies at (π/2, π) or (3π/2, π); adds the key "type II central orbit at 2 pi n" | `p4_exact_ends.json` (updated) |
| `p4_symmetry.py` | tests every orbit point of every census islet (and of the type I/II copies to K = 100 and K = 500) against the fixed lines of all four reversing involutions I_a, I_b, S∘I_a, S∘I_b | `p4_symmetry.json` |
| `p4_fig_phase_space.py` | Fig. 1: islands found by the census at K = 12.0 and 12.75 with all symmetry lines | `p4_phase_space.png` |
| `p4_fig_type2_accel.py` | Fig. 3: type II islets as accelerator modes of S∘M (traces and rescaled areas) | `p4_type2_accel.png` |

```
python 04_2D_exact_results_symmetry/p4_exact_ends.py
python 04_2D_exact_results_symmetry/p4_exact_ends_pivot.py
python 04_2D_exact_results_symmetry/p4_symmetry.py
python 04_2D_exact_results_symmetry/p4_fig_phase_space.py
python 04_2D_exact_results_symmetry/p4_fig_type2_accel.py
```

Inputs: `islets_final.json` (folder 01) and `islets_ext500.json` (folder 03). All five scripts are light (seconds to
about a minute).

Note on `p4_symmetry.json`: the stored file was computed before the type I side branches were completed (folder 02),
i.e. on `v2_backup/islets_final.json`, and running the script on that file reproduces it byte for byte. On the
current `islets_final.json` the added side-branch chains change only internal details of individual type I islets
(number of chains, K_f, residuals); every value the article takes from this file is the same (the counts of Table 1,
the 48 islets off the scanned lines, the numbers on each family of lines, and the residual bounds).
