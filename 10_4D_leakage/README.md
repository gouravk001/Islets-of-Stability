# 10 — Leakage of 4D islets (slow loss under coupling)

Article: Sect. 6 (leakage of four-dimensional islets: L(T), Table 4 (exponent α), Fig. 8), Sect. 5.3 (exchange of
action, the trace part), SI Sect. S5 (leakage details: copies, collapse, origin of the slow tail, frequency analysis;
Fig. S6).

At ε > 0 points leave a synchronized islet slowly. For each run, N points uniform in the islet's 4D box (the census
box, 1.3 times the island extent) are followed and the survivors are counted at log-spaced checkpoints; the ε = 0
control uses the same points and the same K. L(T) = [S_ε(T)/S_ε(10³)] / [S₀(T)/S₀(10³)] is the coupling-induced
survival, and 1 − L(T) ∝ ε^α defines the exponent of Table 4.

## Scripts

| Script / subcommand | What it does | Writes (in `results/coupled_maps_4D/`) |
|---|---|---|
| `leakage.py run` / `small` / `checks` | first leakage runs: accelerator n = 1, 2, 3, 4, 6, 8 and three type II copies, ε = 3×10⁻³ … 0.3 to T = 10⁶ (`small`: ε = 10⁻⁴ … 10⁻³; `checks`: box 2.0, runs to 10⁷) | `leakage.json`, `leakage_small_eps.json`, `leakage_checks.json` |
| `leakage_vs_T.py` | pooled α against the observation time from the stored checkpoints | `leakage_vs_T.json` |
| `leakage_mechanism.py timescale` / `collapse2` / `exchange_traces` | time of the coupling-induced loss against ε and the beat period; two-factor collapse ε^a G(T ε^b); action proxies of the two subsystems along single orbits (accelerator n = 4, type II K_i = 24.81) | `leakage_timescale.json`, `leakage_collapse2.json`, `leakage_exchange_trace.json` |
| `phase3_leak.py check` | fast against exact kernel arithmetic, type I island assignment, reproduction of `leakage.json` | `p3_leak_check.json` |
| `phase3_leak.py run D` / `B` / `A` / `C` | the leakage runs of the article: D = all 41 islets to 10⁶; B = six islets to 10⁷; A = four islets on a dense ε grid to 10⁸; C = accelerator n = 4 to 10⁹. Stores the escape step of every orbit | `p3_leak.jsonl`, `p3_leak_orbits/` (490 files) |
| `phase3_leak_report.py` | L(T), per-decade loss, copy spreads, α(T) for every family (Table 4 = section R4), late loss rate, collapse | `p3_leak_report.json` |
| `phase3_copies.py` | do the copies of a family leak alike? bootstrap over the initial points | `p3_copies.json` |
| `phase3_tail_origin.py` | were the orbits of the slow tail regular or chaotic at ε = 0? | `p3_tail_origin.json` |
| `phase3_collapse_check.py` | is the collapse ε^a G(T ε^b) determined by the data? the same fit on other data sets and grids | `p3_collapse_check.json` |
| `phase3_freq.py check` / `run` | frequency analysis of the first 10⁴ orbits of the group A runs (same orbits, bit for bit) | `p3_freq_check.json`, `p3_freq.jsonl`, `p3_freq/` (12 files) |
| `phase3_freq_report.py` | own exchange period, fate against frequency, frequency drift of the slow-tail orbits | `p3_freq_report.json` |
| `p4_fig_leakage.py` | Fig. 8 | `p4_fig_leakage.png` |
| `phase3_figures.py` | Fig. S6 (frequency analysis; `p3_fig_freq.png`) and an earlier version of Fig. 8 (`p3_fig_leakage.png`, not used) | `p3_fig_freq.png`, `p3_fig_leakage.png` |

```
python 10_4D_leakage/leakage.py run                    # expensive (process pool)
python 10_4D_leakage/leakage.py small                  # expensive
python 10_4D_leakage/leakage.py checks                 # expensive
python 10_4D_leakage/leakage_vs_T.py
python 10_4D_leakage/leakage_mechanism.py timescale
python 10_4D_leakage/leakage_mechanism.py collapse2
python 10_4D_leakage/leakage_mechanism.py exchange_traces
python 10_4D_leakage/phase3_leak.py check
python 10_4D_leakage/phase3_leak.py run D              # long (Numba, process pool); B, A, C likewise, one at a time
python 10_4D_leakage/phase3_leak_report.py
python 10_4D_leakage/phase3_copies.py
python 10_4D_leakage/phase3_tail_origin.py
python 10_4D_leakage/phase3_collapse_check.py
python 10_4D_leakage/phase3_freq.py check
python 10_4D_leakage/phase3_freq.py run                # long
python 10_4D_leakage/phase3_freq_report.py
python 10_4D_leakage/p4_fig_leakage.py
python 10_4D_leakage/phase3_figures.py
```

Shared code (folder `common/`): `kernels_p3.py` (survival and strobe kernels of the `phase3_` scripts),
`kernels4d.py`, `measure4d.py`, `islets4d.py`.

## Notes

* **Peak K.** `leakage.py` uses the K of the stored run where there is one (as `phase3_leak.py` does): the stored
  runs were made at an earlier census stage, and for type II K_i = 18.41 that K (18.51117) differs from today's
  census peak (18.51328). `leakage_mechanism.py exchange_traces` uses `K_peak_v1`. Both are explained in
  `06_4D_islets_windows_census/README.md`.
* **Order of the keys.** `phase3_leak_report.py` writes the dictionary `fits` of the late-loss rate in an order that
  depends on Python's hash seed, so a re-run can list the same entries in another order. The values are identical.
* **Docstrings copied into outputs.** `phase3_collapse_check.py`, `phase3_copies.py` and `phase3_tail_origin.py` copy
  the second paragraph of their docstring into their output (key `method`); `phase3_collapse_check.py` copies its run
  line, which names the old result folder (`phase3_results/`, now `results/coupled_maps_4D/`). These paragraphs are
  left exactly as they were, so that the scripts reproduce the stored outputs (the whole docstring of
  `phase3_collapse_check.py` is unchanged). `RESULTS_REGISTRY.md`, named in several docstrings, is the project's
  internal notebook and is not included.
* **Section, appendix and figure numbers in docstrings** come from earlier drafts of the article (for example the
  "Fig. 11 (leakage)" of `p4_fig_leakage.py` is Figure 8, and "App. A", "App. B", "App. C" are parts of what is now
  the Supplementary Information). The current numbers are those in these READMEs.
* `p3_leak_orbits/` (72 MB in 490 small files) is read by `phase3_leak_report.py`, `phase3_copies.py` and
  `phase3_tail_origin.py`.
* Not included: `leakage_mechanism.py collapse` (first version of the collapse, superseded by `collapse2`),
  `phase3_leak.py boxcheck` and the diagnostic plots of the reports; the article uses none of them.
