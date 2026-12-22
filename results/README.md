# results — the result files of the article

All files are JSON or JSON Lines (one JSON object per line), except the NumPy archives (`.npz`) in
`coupled_maps_4D/p3_freq/` and `coupled_maps_4D/p3_leak_orbits/`. They are the files the article's numbers, tables
and figures were taken from. The scripts that write them are listed in the README of each numbered folder. The
figure scripts write their PNG files into these two folders as well; the article figures are in `../figures/`.

## standard_map_2D/ — the standard map (folders 01–05)

| Files | Written by |
|---|---|
| `detect.json`, `islets.json`, `islets_measured.json`, `islets_final.json`, `fits.json` | 01 (`islet_census.py`, `extend_copies.py`, `install_type1_common_grid.py`); 02 (`p4_type1_branches_install.py` updates `islets_measured.json`) |
| `p4_identification_check.json`, `p4_identification_partner.json`, `p4_quadtree_bench.json` | 01 |
| `p4_type1_*.json` | 02 (type I side branches and tails) |
| `islets_ext500.json`, `islets_ext500_area_points.jsonl`, `islets_ext500_measured.json`, `ext500_windows_report.json`, `ext500_areas_report.json` | 03 (`extend_to_500.py`) |
| `p4_exact_ends.json`, `p4_symmetry.json` | 04 |
| `p4_families_*.json`, `p4_families_points.jsonl` | 05 |
| `v1_backup/`, `v2_backup/` | earlier states of the census (see below) |

## coupled_maps_4D/ — the coupled standard maps (folders 06–11)

| Files | Written by |
|---|---|
| `census.json`, `census_v2.json`, `census_v2_points.jsonl`, `checks.json`, `coupling.json`, `tdep.json`, `fits.json`, `type1_central.json` | 06 (`phase3_census.py`, `remeasure_census.py`, `tdep_update.py`; `type1_central.json`: `common/islets4d.py`) |
| `full_chains.json`, `full_classes.json`, `full_report.json`, `independent_area_check.json` | 06 (`phase3_full.py`, `independent_area_check.py`) |
| `p1_*.json`, `p1_*.jsonl` | 07 (`phase1_*.py`; `p1_final.json`: every 4D value of the article) |
| `resonance_*.json`, `resonance_ratio.jsonl`, `p3_sumres_*`, `p5_resonance_dips.json` | 08 |
| `unequal_k.json`, `unequal_k_homogeneity.json` | 09 |
| `leakage*.json`, `p3_leak*`, `p3_copies.json`, `p3_tail_origin.json`, `p3_collapse_check.json`, `p3_freq*` | 10 |
| `systematics_v2_*`, `systematics_budget.json`, `p4_corrections.json` | 11 |
| `p6_fig*.pdf`, `p6_graphical_abstract.pdf`, `p6_graphical_abstract.png` | 12 (`p6_figures.py`; the 14 figures of the article and the SI and the graphical abstract, copied to `figures/` by `collect_figures.py`) |
| `v1_backup/`, `v2_backup/` | earlier states (see below) |

`p3_leak_orbits/` holds the escape step of every orbit of the leakage runs (490 files, 72 MB). `p3_freq/` holds the
orbits of the frequency analysis (12 files).

## Earlier states kept for reproduction

Some stored results were computed before a later correction of the census. The files they were computed from are
kept, and the scripts concerned read them (each such line has a comment):

| File | State | Read by / quoted in |
|---|---|---|
| `standard_map_2D/v1_backup/islets_final.json`, `fits.json` | 2D census of 5 Nov, before the type I curves were moved to a common grid | `11/systematics_v2.py`, `06/independent_area_check.py`; SI S6 (x) |
| `standard_map_2D/v2_backup/islets_final.json`, `islets_measured.json`, `islets_ext500_measured.json`, `fits.json` | 2D census of 28 Nov, on the common grid, before the type I side branches were completed | folder 02 scripts; `04/p4_symmetry.py` (stored result); SI S6 (xix) |
| `coupled_maps_4D/v1_backup/census_v1_stored.json` | 4D census before the re-measurement of 28 Nov | `06/remeasure_census.py` |
| `coupled_maps_4D/v2_backup/p4_corrections.json` | fits with the 1/K_i² term before the type I side branches were completed | SI S6 (xix) |

The peak value of the census before the re-measurement is also kept in `census.json` (`K_peak_v1`); the runs made
at that peak are listed in `06_4D_islets_windows_census/README.md`.

## Metadata inside the files

Some files record the script that wrote them in a field such as `"script": "Phase1/…"`. These are the paths in the
original project (`Phase1/` = folders 01–05, `Phase3/` = folders 06–11) and were left unchanged, so that the
files are exactly the stored ones.
