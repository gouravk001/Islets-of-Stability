# 05 — 2D satellite families

Article: Sect. 4 (three further islet families, exponents in Table 2); SI Sect. S2 (Table S1, Fig. S3).

Besides the four fitted families, three islet families of the census recur in K like the type I and II islets:

* `acc13` — period 3, the elliptic 1:3 resonance chain of accelerator mode n (born at K_eff² = K² − (2πn)² ≈ 8);
* `acc14` — period 4, born exactly at K_eff = 2, the 1:4 resonance of accelerator mode n;
* `t2s4` — period 4, born at X = (K − K_i)K_i ≈ 2 of a type II copy, where its central orbit approaches period doubling.

`p4_families.py` continues each family to K ≈ 100 (new copies located like the type I/II copies, from the previous
copy at the same rescaled position), checks the recomputed census copies against the census, measures A(K) with the
census leak test (with the box and merge rules described in the script) and fits the power laws.

## Scripts

| Script / subcommand | What it does | Writes (in `results/standard_map_2D/`) |
|---|---|---|
| `p4_families.py kernel_check` | the compiled leak classifier gives the same labels as the census classifier | (printed) |
| `p4_families.py windows` | copies and exact windows of the three families | `p4_families_windows.json` |
| `p4_families.py validate` | recomputed census copies against `islets_final.json` | `p4_families_validate.json` |
| `p4_families.py measure` | A(K) of every copy | `p4_families_points.jsonl` (one line per sample), `p4_families_measured.json` |
| `p4_families.py bfs_check` | the fast area routine (breadth-first component) against the full-grid component on stored samples of every family (identical areas expected) | `p4_families_bfs_check.json` |
| `p4_families.py report` | windows, max A, V and their exponents (also with the 1/K_i² term) | `p4_families_report.json` |
| `p4_fig_families.py` | Fig. S3: rescaled area K_i²A against the rescaled position for every copy | `p4_fig_families.png` |

```
python 05_2D_satellite_families/p4_families.py kernel_check
python 05_2D_satellite_families/p4_families.py windows
python 05_2D_satellite_families/p4_families.py validate
python 05_2D_satellite_families/p4_families.py bfs_check
python 05_2D_satellite_families/p4_families.py measure        # expensive (Numba, process pool)
python 05_2D_satellite_families/p4_families.py report
python 05_2D_satellite_families/p4_fig_families.py
```

The leak kernel `leak_regular` of `p4_families.py` is also used by `02_2D_type_I_side_branches/p4_type1_tail_search.py`.
