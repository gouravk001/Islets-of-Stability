# 11 — Systematic errors, fits with the 1/K_i² term, and the exponent tables

Article: Table 2 (2D exponents), Table 3 (4D exponents), Sect. 4 and Sect. 5.1 (combined errors); SI Sect. S3
(systematic error budget, fits with the 1/K_i² term, Table S2), SI Sect. S6 (x) and (xix).

Every exponent of Tables 2 and 3 carries a statistical error (standard error of the fit) and a measured systematic
error, the quadrature sum of two contributions (Table S2):

* **settings.** In 2D, the spread of the exponent over the base leak test (10⁴ iterations, 400² grid) and two
  alternatives (3×10⁴ iterations; 800² grid). In 4D, the change from T = 10⁴ to 3×10⁴; these 4D values come from
  `07_4D_converged_hypervolumes/phase1_final.py`.
* **sampling.** The change of the exponent when every second K sample is dropped. For the maxima it is the larger
  change when the largest sample is taken on either of the two interleaved half-grids.

The second line of each family in Tables 2 and 3 fits log₁₀ Y = b log₁₀ K_i + c + d/K_i², with the same
contributions recomputed for that model.

## Scripts

| Script / subcommand | What it does | Writes (in `results/coupled_maps_4D/`) |
|---|---|---|
| `systematics_v2.py run2d` | 2D: A(K) of every islet re-measured at every 4th sample of the 121-point grid and the near-peak samples, with the base settings and the two alternatives | `systematics_v2_2d.jsonl` |
| `systematics_v2.py run4d` | 4D synchronized islets: V4 at ~15 census samples and the peak, box 2.0× and T = 3×10⁴ | `systematics_v2_4d.jsonl` |
| `systematics_v2.py runfull` | 4D full islets: every island combination at the maximum, box 2.0× and T = 3×10⁴ | `systematics_v2_full.jsonl` |
| `systematics_v2.py report` | exponents from each setting; reproduction of the stored curves by the base re-run | `systematics_v2_report.json` |
| `systematics_budget.py` | statistical error and the settings and sampling contributions of every exponent (2D rows of Tables 2 and S2) | `systematics_budget.json` |
| `p4_corrections.py` | fits with the 1/K_i² term, with their statistical and systematic errors (second lines of Tables 2 and 3) | `p4_corrections.json` |
| `make_error_tables.py` | prints the LaTeX rows of Tables 2, 3 and S2 from the files above and `p1_final.json` (folder 07), so that the table numbers are generated, not copied | (printed) |

```
python 11_error_budget_tables/systematics_v2.py run2d        # expensive (process pool)
python 11_error_budget_tables/systematics_v2.py run4d        # expensive
python 11_error_budget_tables/systematics_v2.py runfull      # expensive
python 11_error_budget_tables/systematics_v2.py report
python 11_error_budget_tables/systematics_budget.py
python 11_error_budget_tables/p4_corrections.py
python 11_error_budget_tables/make_error_tables.py
```

The 2D exponents themselves come from `01_2D_islets_census/islet_census.py report` (`results/standard_map_2D/fits.json`)
and, for the copies up to K = 500, from folder 03; the 4D exponents from `p1_final.json` (folder 07).

## Notes

* **2D census of the settings test.** `run2d` and `report` were run on the 2D census before the type I curves were
  moved to a common grid (28 Nov; SI Sect. S6 (x)). As the SI says, the type I settings were tested on each copy's
  own window and with the chains known before the side branches were completed. That census is included as
  `results/standard_map_2D/v1_backup/islets_final.json`, and `systematics_v2.py` reads it (comment at the line).
  With it, `report` reproduces `systematics_v2_report.json` byte for byte, and `systematics_budget.py` then
  reproduces `systematics_budget.json` byte for byte.
* **Docstring of systematics_budget.py.** The script writes its own docstring into its output (key `_definition`).
  The docstring is therefore left exactly as it was: it still names the old result folder (`phase3_results/`, now
  `results/coupled_maps_4D/`) and the project's internal notebook (`RESULTS_REGISTRY.md`, not included).
* **Earlier values quoted in SI Sect. S6.**
  * `results/coupled_maps_4D/v2_backup/p4_corrections.json` is the output of `p4_corrections.py` before the type I
    side branches were completed (folder 02). SI S6 (xix) quotes the change of the corrected type I exponents
    between it and `p4_corrections.json`.
  * `results/standard_map_2D/v2_backup/fits.json` and `v1_backup/fits.json` give the plain-fit values quoted in
    S6 (xix) and (x). For example, the type I volume exponent is −3.0365 before the common grid (`v1_backup`),
    −3.0278 on the common grid (`v2_backup`) and −3.0287 with the side branches (`fits.json`).
* `make_error_tables.py` prints all rows; its output was compared with the tables of the article.
