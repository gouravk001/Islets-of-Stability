# 01 — 2D islets: symmetry-free census of the standard map

Article: Sect. 2.2 (symmetry-free islet search), Sect. 4 (census and scaling laws), Table 1, Table 2 (with folders
02, 03 and 11), Fig. S1, Fig. S2; SI Sect. S1 (census procedures and checks).

The census scans the whole torus for every K in [7, 50] (step 0.01), finds the stable periodic orbits inside the
regular regions, follows each one in K to get its stability window [K_i, K_f] (an *islet*), groups the orbits into
islets and families, measures the islet area A(K) across the window with the leak test, and fits the power laws of
the window length, the maximum area and the volume against K_i.

## Scripts

| Script | What it does | Writes (in `results/standard_map_2D/`) |
|---|---|---|
| `islet_census.py detect` | adaptive quadtree scan of the torus at every K in [7, 50]; leak classifier of Nieto et al. | `detect.json` |
| `islet_census.py group` | follows every detected orbit in K, stability windows, grouping into islets and families | `islets.json` |
| `extend_copies.py` | continues the type I and type II families beyond K = 50 to K ≈ 97 (copies recur with spacing ≈ 2π) | appends to `islets.json` |
| `islet_census.py measure` | area A(K) across every islet window (leak test, 10^4 iterations, 400² grid) | `islets_measured.json` |
| `install_type1_common_grid.py` | puts the type I area curves measured on the common grid X = (K − K_i)K_i = j/60 (folder 03, `extend_to_500.py measure`) into `islets_measured.json` | `islets_measured.json` |
| `islet_census.py report` | max A, V, window lengths, power-law fits; Fig. S2 | `islets_final.json`, `fits.json`, `area_curves_rescaled.png` (Fig. S2), `power_laws.png` |
| `make_figures.py timeline` | parameter ranges of all census islets | `census_timeline.png` (Fig. S1) |
| `p4_identification_check.py` | checks the identification step (minimal period of every detection; SI S1, S6) | `p4_identification_check.json` |
| `p4_identification_partner.py` | the unstable partner orbit of the islet the census missed (SI) | `p4_identification_partner.json` |
| `p4_quadtree_bench.py` | leak-test cost of the census quadtree against a recursive quadtree (SI S1); timings depend on the machine | `p4_quadtree_bench.json` |

Shared code: `common/fast_quadtree.py` (map, leak classifier, periodic orbits, continuation, stability windows,
areas) and `common/quadtree_map.py` (recursive quadtree, used only by the benchmark).

## Main steps

```
python 01_2D_islets_census/islet_census.py detect           # expensive (process pool over K)
python 01_2D_islets_census/islet_census.py group
python 01_2D_islets_census/extend_copies.py
python 01_2D_islets_census/islet_census.py measure          # expensive (process pool over islets)
python 01_2D_islets_census/islet_census.py report
```

Later changes went into `islets_measured.json` and were followed by `islet_census.py report` again: the type I curves
on the common grid (`03_2D_types_I_II_up_to_K500/extend_to_500.py measure`, then `install_type1_common_grid.py`) and
the completed type I side branches (folder 02, `p4_type1_branches_install.py`). The stored `islets_final.json` and
`fits.json` are those of the last `report`; re-running `report` reproduces them byte for byte (it reads only
`islets_measured.json` and takes seconds). Then:

```
python 01_2D_islets_census/make_figures.py timeline         # Fig. S1
python 01_2D_islets_census/p4_identification_check.py
python 01_2D_islets_census/p4_identification_partner.py
python 01_2D_islets_census/p4_quadtree_bench.py
```

Two earlier states of the census are kept, because stored results and the SI refer to them:

* `results/standard_map_2D/v1_backup/` (`islets_final.json`, `fits.json`; 5 Nov): before the type I curves were
  moved to the common grid. SI Sect. S6 (x) quotes its type I volume exponent. The settings test of the error budget
  (folder 11) and the independent area check (folder 06) were run on this census.
* `results/standard_map_2D/v2_backup/` (`islets_final.json`, `islets_measured.json`, `islets_ext500_measured.json`,
  `fits.json`; 28 Nov): on the common grid, before the type I side branches were completed. Folder 02 starts from
  it, and SI Sect. S6 (xix) quotes the type I exponents before and after the side branches.
