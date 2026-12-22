# 06 — 4D islets: exact windows, first census, full islets

Article: Sect. 2.3 (coupled standard maps, the 4D leak test), Sect. 5.1 (synchronized islets: exact 4D windows),
Sect. 5.2 (full islets), Sect. 5.3 (dependence on coupling, Fig. 5 data), Table 3 (window exponents); SI Sect. S4
(4D procedures and checks).

Two standard maps coupled by ε sin(θ₁ − θ₂). The central 2D orbit x_t of an islet gives the synchronized 4D orbit
(x_t, x_t); its 4D window is where both monodromy blocks (symmetric = 2D; antisymmetric = 2D with a → a + 2ε) are
elliptic, and its hypervolume V4(K) is measured with the 4D leak test (points near the orbit that stay in the boxes
around it for T steps). The full 4D islet takes every combination of the islet's 2D islands, not only the
synchronized one. This folder holds the first census of all 41 islets (12 accelerator modes, 14 type II and 15
type I copies). The converged hypervolumes that the article quotes are measured in folder 07, on the windows and
boxes defined here.

## Scripts

| Script / subcommand | What it does | Writes (in `results/coupled_maps_4D/`) |
|---|---|---|
| `phase3_census.py checks` | ε = 0 factorization, convergence in T and N, SALI cross-check | `checks.json` |
| `phase3_census.py census` | ε = 0.01, all 41 islets: exact 4D window, V4(K) on the window, peak, 5D volume (later refined by the subcommands `refine1`, `refine2`, `rewindow`, `fill`) | `census.json` |
| `phase3_census.py coupling` | peak V4 against ε (0 … 2.5) for accelerator modes and type II islets, windows at large ε (`fill` adds missing points) | `coupling.json` |
| `phase3_census.py tdep` | peak V4 at T = 10³, 3×10⁴ and at ε = 0 (not quoted in the article; see below) | `tdep.json` |
| `phase3_census.py report` | exponents of the window length, max V4 and V5 (Table 3 uses the window exponents) | `fits.json` |
| `remeasure_census.py run` / `build` | re-measures the V4(K) curves of all type I and II islets with the final code (some points near branch points had been measured around a different orbit) | `census_v2_points.jsonl`, `census_v2.json` |
| `tdep_update.py` | recomputes `tdep.json` at the four islets whose peak moved in the re-measurement | `tdep.json` |
| `phase3_full.py run` / `type1` / `extra` / `peaks2` | full 4D islets: every island combination (class) at the peaks and along the windows (`type1`: curves across the type I windows; `extra`: islets added later and dense type I peaks; `peaks2`: the full islet at refined census peaks) | `full_chains.json`, `full_classes.json` |
| `phase3_full.py report` | fits of the full hypervolume, decomposition into classes, coupling | `full_report.json` |
| `independent_area_check.py` | the 2D island areas measured in the 4D boxes against the leak-test areas of the 2D census, at the same K | `independent_area_check.json` |

Shared code (folder `common/`): `islets4d.py` (central orbit, 4D window, boxes, leak test; `central_member` chooses
the type I central chain and caches it in `type1_central.json`), `full4d.py` (island combinations of the full islet),
`coupled_map_4d.py` (map and tangent map).

```
python 06_4D_islets_windows_census/phase3_census.py checks
python 06_4D_islets_windows_census/phase3_census.py census        # expensive (process pool)
python 06_4D_islets_windows_census/phase3_census.py coupling
python 06_4D_islets_windows_census/phase3_census.py tdep
python 06_4D_islets_windows_census/remeasure_census.py run        # expensive (process pool)
python 06_4D_islets_windows_census/remeasure_census.py build
#   census_v2.json -> census.json (by hand, see below)
python 06_4D_islets_windows_census/tdep_update.py
python 06_4D_islets_windows_census/phase3_census.py report
python 06_4D_islets_windows_census/phase3_full.py run             # expensive
python 06_4D_islets_windows_census/phase3_full.py type1           # expensive
python 06_4D_islets_windows_census/phase3_full.py extra           # expensive
python 06_4D_islets_windows_census/phase3_full.py peaks2          # expensive
python 06_4D_islets_windows_census/phase3_full.py report
python 06_4D_islets_windows_census/independent_area_check.py
```

## Notes

* **census.json** is `census_v2.json` with one addition per islet, made by hand when the re-measured curves were
  installed: `K_peak_v1`, the peak K of the census before the re-measurement, and the explanatory key
  `remeasured.K_peak_v1_note`. Every other entry is identical to `census_v2.json`. `K_peak_v1` differs from
  `K_peak` for four islets: type II K_i = 24.81 (24.882133758 → 24.882064484) and 31.16 (31.21639009 →
  31.216591619), type I K_i = 9.21 (9.236369781 → 9.234378609) and 15.58 (15.596080655 → 15.595093888).
* **The census before the re-measurement** is included as `results/coupled_maps_4D/v1_backup/census_v1_stored.json`
  (its `K_peak` values are exactly the `K_peak_v1` values of `census.json`). `remeasure_census.py` reads it: the
  original read `census.json`, which at that time was this file. With it, `remeasure_census.py build` reproduces the
  stored `census_v2.json` byte for byte.
* **Peak K of the stored runs.** Every stored run records the K it used. Which census peak that is:

  | Stored file (script) | K used at the peak |
  |---|---|
  | `checks.json` (`phase3_census.py checks`), `coupling.json` (`phase3_census.py coupling`, `fill`) | `K_peak_v1` |
  | `resonance_rotation.json`, `resonance_exchange.json` (folder 08), `leakage_exchange_trace.json` (folder 10) | `K_peak_v1` |
  | `tdep.json` (`tdep_update.py`), every `p1_*` file (folder 07), `p3_leak*`, `p3_freq*` (folder 10), `systematics_v2_4d.jsonl` (folder 11) | `K_peak` |
  | `leakage.json`, `leakage_small_eps.json`, `leakage_checks.json` (`10_4D_leakage/leakage.py`) | an earlier census stage: equal to `K_peak` within 4×10⁻¹⁰, except type II K_i = 18.41 (18.51117 instead of 18.51328) |
  | `full_chains.json`, `full_classes.json` (`phase3_full.py`) | built in four stages (`run`, `type1`, `extra`, `peaks2`) at the census peaks of the time; each row stores its K |

  In this repository the scripts of the first two rows read `K_peak_v1`, and `leakage.py` takes the K of the stored
  run (as `phase3_leak.py` already did), so that a re-run repeats the stored runs. The comments at those lines say
  so. `K_peak_v1_note` inside `census.json` is shorter than this table and lists more runs than were measured at
  `K_peak_v1`: `tdep.json` was later recomputed at `K_peak`, and the leakage runs come from the earlier stage.
  Re-run checks: `checks` reproduces `checks.json` (apart from the run times and the order of the rows), and
  `resonance_analysis.py rotation` reproduces `resonance_rotation.json` (apart from the run times). For
  `coupling.json` and the three leakage files, the (islet, K, ε) values of the tasks equal the stored ones (the runs
  themselves were not repeated).
* **independent_area_check.py** was run (17 Nov) on the 2D census before the type I side branches were added (folder
  02), so it reads the member lists of `results/standard_map_2D/v1_backup/islets_final.json`. It was not repeated
  for this repository.
* **tdep.json** (peak V4 at other T and at ε = 0) is not quoted in the article; it is included because
  `phase3_census.py report` writes it into `fits.json` (key `T_dependence`), so that the report reproduces the
  stored `fits.json`.
* The SALI cross-check (`phase3_census.py sali`) and the T-dependence are superseded by the converged measurement of
  folder 07; their outputs are not included except `tdep.json`.
* The subcommands `census`, `census_new`, `refine1`, `refine2` and `rewindow` rewrite `census.json` (`refine1` and
  `refine2` also `tdep.json`, `refine2` also `coupling.json`; `fill` rewrites `coupling.json` and `tdep.json`).
  Re-running them replaces the installed (re-measured) census and the stored files; run them only on a copy.
