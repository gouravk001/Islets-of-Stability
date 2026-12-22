# Islets of Stability in Coupled Standard Maps: code and data

Code, result files and figures for the article

> Gourav Kumar, Prasoon Patel, Saiteja Kotha, Sushant Verma, Mary Samuel,
> *Islets of Stability in Coupled Standard Maps: Scaling Laws, Coupling and Slow Leakage*.

The repository contains only the scripts whose results are used in the article and its Supplementary Information
(SI), the result files those numbers, tables and figures were taken from, and the figures as used in the article.
Each numbered folder holds the scripts for one part of the work and has its own README. That README says which part
of the article the folder belongs to, what each script does, which files it writes, and in which order to run them.

## Layout

```
01_2D_islets_census/            standard map: symmetry-free census of all islets for 7 <= K <= 50, areas, power laws
02_2D_type_I_side_branches/     standard map: completion of the side branches and tails of the type I islets
03_2D_types_I_II_up_to_K500/    standard map: type I and type II families continued to K = 500
04_2D_exact_results_symmetry/   standard map: exact window ends, type II islets as accelerator modes, symmetry lines; Figs. 1, 3
05_2D_satellite_families/       standard map: the three satellite families (SI S2)
06_4D_islets_windows_census/    coupled maps: exact 4D windows, first census of the 41 synchronized islets, full islets, coupling scan
07_4D_converged_hypervolumes/   coupled maps: converged hypervolumes (every 4D value of the article: p1_final.json)
08_4D_coupling_resonances/      coupled maps: resonances along the windows, exchange of action between the two maps
09_4D_unequal_kicks_K1_K2/      coupled maps with different kick strengths K1 != K2
10_4D_leakage/                  coupled maps: slow leakage out of the 4D islets
11_error_budget_tables/         systematic errors, fits with the 1/K_i^2 term, rows of Tables 2, 3 and S2
12_figures/                     figure scripts; all 14 figures and the graphical abstract at print size (p6_figures.py)
common/                         shared modules (maps, leak tests, compiled kernels)
results/standard_map_2D/        result files of folders 01-05
results/coupled_maps_4D/        result files of folders 06-11
figures/                        the figures as used in the article (vector PDF, PNG at 300 dpi): Figure_1 ... Figure_8,
                                Figure_S1 ... Figure_S6, Graphical_abstract
project_paths.py                result paths; puts common/ and the numbered folders on the Python path
```

## Where the results of the article come from

| Part of the article | Folders |
|---|---|
| Sect. 2.2 symmetry-free islet search; SI S1 census procedures and checks | 01, 02, 03 |
| Sect. 3 exact results | 04 |
| Sect. 4 census and scaling laws: Table 1, Table 2, Figs. 1–3 | 01, 02, 03, 04, 05, 11 |
| Sect. 5.1 synchronized 4D islets: Table 3, Fig. 4 | 06, 07, 11 |
| Sect. 5.2 full 4D islets | 06, 07 |
| Sect. 5.3 dependence on coupling: Table 4, Figs. 5, 6 | 06, 07, 08, 10 |
| Sect. 5.4 unequal kick strengths: Fig. 7 | 09 |
| Sect. 6 leakage: Tables 5, 6, Fig. 8 | 10 |
| SI S2 satellite families: Table S1, Fig. S3 | 05 |
| SI S3 exponents and systematic errors: Table S2 | 11 (4D contributions from 07) |
| SI S4 4D procedures and checks: Table S3, Figs. S4, S5 | 06, 07, 08 |
| SI S5 leakage details: Fig. S6 | 10 |
| SI S6 development of the method | 01, 02, 11 and the earlier census states in `results/` |
| Figures 1–8, S1–S6 | `12_figures/README.md` (script of every figure) |

## Requirements and running

Python 3.12 with NumPy, SciPy, Numba and Matplotlib (versions used: `requirements.txt`).

```
python -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python 01_2D_islets_census/islet_census.py report
```

Scripts can be run from any directory; `project_paths.py` sets the result folders and the import path. Most
measurement subcommands compile Numba kernels, use all cores and run for minutes to many hours, so run one at a time
(the number of worker processes can be set with the environment variable `WORKERS` where a script uses a process
pool). Measurement and report subcommands **overwrite** the stored result files; to compare a re-run with the stored
results, run it on a copy of the repository.

## Checks of this repository

The scripts were reorganized for this repository: the result paths were changed, a few scripts read an earlier
state of the census where the stored results were computed from it, and code not used for the article was removed.
Every change is described in the README of its folder. The repository was then copied and re-run in the copy:

* **Reproduced byte for byte:**
  * 2D: `islets_final.json` and `fits.json` (`islet_census.py report`), `ext500_windows_report.json` and
    `ext500_areas_report.json`, `p4_identification_check.json`, `p4_identification_partner.json`,
    `p4_families_report.json`, `p4_exact_ends.json`, `p4_symmetry.json` (from the census state it was computed on),
    the type I side-branch chain of folder 02 (`islets_measured.json`, `islets_ext500_measured.json`,
    `p4_type1_branches_check.json`, `p4_type1_branches_measured.json`, `p4_type1_tails_complete.json`);
  * 4D: `census_v2.json`, `fits.json`, `full_report.json`, `p1_peaks_report.json`,
    `p1_finepeak_eps0_report.json`, `p1_finepeak_full_eps0_report.json`, `p1_final.json`,
    `resonance_exchange_summary.json`, `resonance_exchange_shape.json`, `p3_sumres_report.json`,
    `unequal_k_homogeneity.json`, `leakage_vs_T.json`, `leakage_timescale.json`, `leakage_collapse2.json`,
    `leakage_exchange_trace.json`, `p3_copies.json`, `p3_tail_origin.json`, `p3_collapse_check.json`,
    `p3_freq_report.json`, `systematics_v2_report.json`, `systematics_budget.json`, `p4_corrections.json`.
* **Same values, different run times or order:** `checks.json` and `resonance_rotation.json` (re-measured), and
  `p3_leak_report.json` (one dictionary in another key order).
* `make_error_tables.py` prints the rows of Tables 2, 3 and S2 as they are in the article.
* All 14 figures, redrawn from the stored results, are pixel-identical to the figures of the article. They are
  drawn at their printed size for the journal's two-column layout by `12_figures/p6_figures.py`; its `verify`
  subcommand shows that every plotted array equals that of the figure drawn by the original script, and the PDF
  files in `figures/` are the article's figure files.
* `08_4D_coupling_resonances/p5_resonance_dips.py` reproduces `p5_resonance_dips.json` byte for byte.

The long measurements (the census scan and area measurements, the 4D hypervolume runs, the leakage and frequency
runs, the systematics runs) were not repeated. Where a stored run used an earlier census peak, the K of every task
was compared with the K stored in the result file (`06_4D_islets_windows_census/README.md`).

## Notes

* Script names keep the prefixes of the project's stages: `phase1_` (folder 07) is the first stage of the converged
  4D measurements, not the 2D census; `phase3_` marks the census and leakage scripts of the coupled maps; `p4_` the
  checks added before submission.
* Docstrings refer to `RESULTS_REGISTRY.md`, the project's internal notebook (not included), and sometimes to
  section, appendix or figure numbers of earlier drafts. The current numbers are those in the READMEs.
* Some result files record the writing script as `"script": "Phase1/…"`, the path in the original project
  (`Phase1/` = folders 01–05, `Phase3/` = folders 06–11); see `results/README.md`.
* Earlier states of the census are kept in `results/*/v1_backup/` and `results/*/v2_backup/`, because some stored
  results were computed from them and the SI quotes values before and after the corrections; see `results/README.md`.
