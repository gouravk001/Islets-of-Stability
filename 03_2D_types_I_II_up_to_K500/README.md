# 03 — 2D types I and II continued to large K (K ≤ 500)

Article: Sect. 4 and Table 2 (rows "K_i ≤ 500" and the caption values over all copies with 9 ≤ K_i ≤ 500),
comparison with Nieto et al. (their range 9 ≤ K ≤ 500).

The census (folder 01) covers K ≤ 50 and continues the type I and type II families to K ≈ 97. Here both families are
continued to K = 500 with the same algorithm as `01_2D_islets_census/extend_copies.py` (prediction of the next birth,
Newton's method from the previous copy's chains, continuation with bridging), with a continuation reach of
min(3, 60/K) because the windows shrink as 1/K. Exact windows are computed for every copy; areas are measured for
every fourth new copy beyond K = 100, and the type I curves of the article's 15 copies are re-measured on the common
grid X = (K − K_i)K_i = j/60, j = 1 … 138.

## Script

| Subcommand of `extend_to_500.py` | What it does | Writes (in `results/standard_map_2D/`) |
|---|---|---|
| `windows` | all type I and II copies up to K = 500 and their exact windows | `islets_ext500.json` |
| `check` | the copies up to K = 100 must reproduce the stored extended copies of the census | (printed) |
| `windows_report` | numbers of copies with 9 ≤ K_i ≤ 500 (Nieto et al.: 79 and 78), window exponents, check of the type I central window end at (2m+1)π | `ext500_windows_report.json` |
| `measure` | A(K) of every fourth new copy beyond K = 100 and of the article's 15 type I copies on the common grid | `islets_ext500_area_points.jsonl` (one line per sample), `islets_ext500_measured.json` |
| `areas_report` | exponents of max A, V and the 1 %-area length over the article's copies together with the measured new copies | `ext500_areas_report.json` |

```
python 03_2D_types_I_II_up_to_K500/extend_to_500.py windows          # expensive (continuation to K = 500)
python 03_2D_types_I_II_up_to_K500/extend_to_500.py check
python 03_2D_types_I_II_up_to_K500/extend_to_500.py windows_report
python 03_2D_types_I_II_up_to_K500/extend_to_500.py measure          # expensive (process pool)
python 03_2D_types_I_II_up_to_K500/extend_to_500.py areas_report
```

The type I curves on the common grid were then put into the census by
`01_2D_islets_census/install_type1_common_grid.py`, and their tails were completed in folder 02, which also updated
`islets_ext500_measured.json`; `areas_report` was re-run afterwards. The error budget of the K ≤ 500 rows of Table 2
is computed in folder 11 (`systematics_budget.py`).
