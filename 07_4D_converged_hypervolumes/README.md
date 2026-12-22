# 07 — 4D islets: converged hypervolumes (source of every 4D value in the article)

Article: Sect. 5.1 (synchronized islets: max V4, V5 and their exponents, Table 3, Fig. 4), Sect. 5.2 (full islets),
regular parts of the hypervolume, ε = 0 references, systematic contributions of Table 3; SI Sect. S4 (box size,
observation time, sampling, Monte Carlo error, regular orbits; Figs. S4 and S5).

The first census (folder 06) sampled each V4(K) curve at 29–50 points with the numpy leak test. Here the same islets,
windows and boxes are re-measured with the compiled leak test of `common/kernels4d.py` and `common/measure4d.py`
(the same operations in the same order as the numpy code; `p1_peaks_report.json` records the reproduction of the census values): dense curves of the synchronized and the full islets, fine scans of
the peak regions, an independent re-measurement with ten times more points at each curve's largest sample, all box
sizes F = 1.0–3.0 and observation times T = 10³–10⁶ in one run, regularity of the survivors (FTLE, SALI, frequency
drift; `common/regularity.py`), and the correction for the pitchfork bifurcation of the type II islets.
`phase1_final.py` then computes every 4D number the article quotes into `p1_final.json`.

(The prefix `phase1_` names the first stage of the plan for the 4D measurements, not folder 01.)

## Scripts

| Script / subcommands | What it does | Writes (in `results/coupled_maps_4D/`) |
|---|---|---|
| `phase1_peaks.py setup` / `box` / `seeds` | at the census peak of each of the 41 synchronized islets: nested boxes F = 1.0–3.0, T = 10³–10⁶, ε = 0.01 and 0, classification of the survivors; `seeds`: repeated with other random seeds (Monte Carlo error) | `p1_setup_peaks.json`, `p1_peaks.jsonl`, `p1_seeds.jsonl` |
| `phase1_report.py` | box convergence, T-dependence, regular fractions, seed scatter, exponents at the peaks | `p1_peaks_report.json` |
| `phase1_curves.py setup` / `run` / `peak` | dense synchronized curves (census samples + 99 points of a uniform grid on the window); `peak`: largest sample re-measured with 10× more points | `p1_setup_curves.jsonl`, `p1_curves.jsonl`, `p1_curves_peak.jsonl` |
| `phase1_finepeak.py setup` / `run` / `peak` / `peak_T` / `eps0_ref` / `eps0_report` | fine scan of the peak regions (accelerator modes, type II), 10× re-measurement of the fine maximum, maxima for every T, ε = 0 references | `p1_setup_finepeak.jsonl`, `p1_finepeak.jsonl`, `p1_finepeak_peak.jsonl`, `p1_finepeak_peakT.jsonl`, `p1_finepeak_eps0.jsonl`, `p1_finepeak_eps0_report.json` |
| `phase1_full.py setup` / `run` | dense curves of the 41 full islets (all island combinations) | `p1_setup_full.jsonl`, `p1_full.jsonl` |
| `phase1_finepeak_full.py setup` / `run` / `peak` / `eps0_ref` / `eps0_report` | the same fine peak scan and 10× re-measurement for the full islets, ε = 0 references | `p1_setup_finepeak_full.jsonl`, `p1_finepeak_full.jsonl`, `p1_finepeak_full_peak.jsonl`, `p1_finepeak_full_eps0.jsonl`, `p1_finepeak_full_eps0_report.json` |
| `phase1_full_dense2.py setup` / `scan` / `run` / `peak2` | full-islet curves densified to ΔX = 0.01 to converge V5; `peak2`: 10× re-measurement where a new largest sample appears | `p1_setup_full_dense2.jsonl`, `p1_full_dense2_scan.jsonl`, `p1_full_dense2.jsonl`, `p1_full_dense2_peak.jsonl` |
| `phase1_pitchfork.py scan` / `run` | type II islets: near X = (K − K_i)K_i ≈ 8 the symmetric period-2 orbit turns hyperbolic and two stable mirror-image chains are born; the samples past this pitchfork bifurcation, where the dense runs missed or mis-assigned the mirror chain, are re-measured with both chains | `p1_pitchfork_scan.jsonl`, `p1_pitchfork_sync.jsonl`, `p1_pitchfork_full.jsonl` |
| `phase1_curves_report.py` | helper functions used by the scripts above (and a report of the dense curves, not used in the article) | — |
| `phase1_final.py` | every 4D value of the article: converged maxima, V5, exponents, regular parts, ε = 0 references, systematic contributions | `p1_final.json` |
| `phase1_figures.py` | Fig. 4 (4D power laws), Fig. S4 (rescaled synchronized curves), Fig. S5 (full islets) | `p1_power_laws_4d.png`, `p1_v4_curves_rescaled.png`, `p1_full_islets.png` |

Order: `phase1_peaks` (setup, box, seeds) → `phase1_report` → `phase1_curves` (setup, run, peak) → `phase1_full`
(setup, run) → `phase1_pitchfork` (scan, run) → `phase1_finepeak` and `phase1_finepeak_full` → `phase1_full_dense2`
→ `phase1_final` → `phase1_figures`, each run as `python 07_4D_converged_hypervolumes/<script>.py <subcommand>`.
The measurement subcommands (`setup`, `box`, `seeds`, `run`, `scan`, `peak`, `eps0_ref`) are long computations
(Numba kernels, process pools; run one at a time); `phase1_report.py`, the `eps0_report` subcommands,
`phase1_final.py` and `phase1_figures.py` only read stored files.

## Not included

* `p1_survivors/` (40 MB): the per-survivor indicators written by `phase1_peaks.py box`. They are read only by
  section F of `phase1_report.py` (a classifier check that the article does not quote). Without them,
  `phase1_report.py` copies section F from the stored `p1_peaks_report.json`, so it still reproduces that file.
* The reports `p1_curves_report.json`, `p1_finepeak_report.json`, `p1_finepeak_full_report.json`,
  `p1_full_dense2_report.json`, `p1_finepeak_peakT_report.json`, `p1_pitchfork_report.json` and the regression and
  old-code checks (`phase1_full.py regress`, `phase1_pitchfork.py check_old`): intermediate checks that no article
  value is taken from; the scripts regenerate them from the included files.
