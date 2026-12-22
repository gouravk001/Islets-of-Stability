# 02 — 2D type I islets: side branches and area tails

Article: Sect. 4 (type I exponents, Table 2), Proposition 5 and the paragraph after it; SI Sect. S1 (type I tails)
and Sect. S6 (development of the method: completion of the side branches, values before and after).

Beyond the end of its central window, X = (K − K_i)K_i > 2, a type I islet continues in side branches. The census
found them only where it detected them directly, so the chain sets of the type I copies were incomplete. These
scripts check this, search every stable period-4 orbit near the islet directly, re-measure the area tail with the
complete chain sets and install the result in the census files (31 copies: the 15 of the article with K_i ≤ 97 and
the 16 measured copies beyond K = 100 from folder 03).

## Scripts (in the order they were run)

| Script | What it does | Writes (in `results/standard_map_2D/`) |
|---|---|---|
| `p4_type1_branches_check.py` | windows of the census type I copies with and without the bridging of `extend_copies.py`; finds the copies without side branches (three in the census) | `p4_type1_branches_check.json` |
| `p4_type1_branches_measure.py` | completes the chains by bridging and re-measures the area tail of those copies | `p4_type1_branches_measured.json` |
| `p4_type1_tails_complete.py` | closes the chain sets under the symmetries S, I_a and S∘I_a and re-measures the 19 tail samples of every copy | `p4_type1_tails_complete.json` |
| `p4_type1_tail_search.py search` | direct search for every stable period-4 orbit near the islet at eight X from 2.01 to 2.3 (801 × 801 grid, leak test, Newton's method) and membership test | `p4_type1_tail_search.json` |
| `p4_type1_tail_search.py measure` | areas of the 19 tail samples with the final chain sets (two control samples must reproduce the stored values exactly) | `p4_type1_tail_search_measured.json` |
| `p4_type1_tail_search.py beyond_dense` | search and areas beyond the grid (X = 2.3 to 6.25) for six copies: largest A and V beyond X = 2.3 | `p4_type1_tail_beyond_dense.json` |
| `p4_type1_branches_install.py` | installs the completed chain sets and tails into the census files (backups first) | `islets_measured.json`, `islets_ext500_measured.json`; backups in `v2_backup/` |

After the installation the census report and everything that depends on it were re-run:
`01_2D_islets_census/islet_census.py report`, `01_2D_islets_census/make_figures.py timeline`,
`03_2D_types_I_II_up_to_K500/extend_to_500.py areas_report`, `11_error_budget_tables/systematics_budget.py`,
`11_error_budget_tables/p4_corrections.py`, `12_figures/article_figures_bw.py` and `12_figures/collect_figures.py`.

## Inputs: the census before the completion

All steps up to the installation were run on the census as it was before the completion. The installation copied
those files into `results/standard_map_2D/v2_backup/` before changing them, and they are included:
`islets_final.json`, `islets_measured.json`, `islets_ext500_measured.json` and `fits.json`.
In this repository the scripts read them from there (variable `CENSUS0`, and the backups in
`p4_type1_branches_install.py`), so that each step reproduces its stored output; the original scripts read the
current files, which at the time were the same files.

`p4_type1_tail_search.py` uses the leak kernel of `05_2D_satellite_families/p4_families.py` and the area routine of
`01_2D_islets_census/islet_census.py`. `search`, `measure` and `beyond_dense` are the expensive steps (Numba leak kernel, process
pool); the subcommand `beyond` (a first, coarser version of `beyond_dense`) is not used for the article and its
output is not included.
