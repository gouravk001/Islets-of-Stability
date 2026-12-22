# common — shared modules

Modules imported by the scripts of the numbered folders. `project_paths.py` (repository root) puts this folder and
every numbered folder on the Python path, so the scripts import these modules by name from any working directory.

| Module | Contents | Used in folders |
|---|---|---|
| `fast_quadtree.py` | 2D standard map: the leak classifier of the census (leaks L1 = [0.1π, 0.3π] × [0, 2π], L2 = [1.7π, 1.9π] × [0, 2π]), adaptive quadtree over the torus, periodic orbits, continuation in K, stability windows, island areas | 01–05, 07–09 |
| `quadtree_map.py` | recursive quadtree refinement, the comparison case of the benchmark `01_2D_islets_census/p4_quadtree_bench.py` (not used by the census) | 01 |
| `coupled_map_4d.py` | the 4D coupled map and its tangent map (numpy) | 06, 08 (and `full4d.py`) |
| `islets4d.py` | synchronized 4D islets: central orbit, the two monodromy blocks, exact 4D window, island boxes, numpy leak test; `central_member` caches the type I central chain in `results/coupled_maps_4D/type1_central.json` | 06–11 |
| `full4d.py` | full 4D islets: classes of island combinations and their volumes | 06, 07, 11 |
| `kernels4d.py` | compiled (Numba) leak-test kernels, the same operations in the same order as the numpy code | 07, 08, 10 |
| `measure4d.py` | hypervolumes with the compiled leak test for all box sizes and observation times in one run | 07, 08, 10 |
| `kernels_p3.py` | compiled kernels for the long leakage runs (to 10⁹ steps) and for frequency analysis along orbits | 08, 10 |
| `regularity.py` | regularity of leak-test survivors: FTLE, SALI and frequency drift | 07 |

Several docstrings refer to "Phase 0/1/3 of the plan of 2026-11-28" and to `RESULTS_REGISTRY.md`. These are stages
and the internal notebook of the project; the notebook is not included. Which article results each stage produced is
given in the README of each numbered folder (`phase1_` scripts: folder 07; `phase3_` leakage scripts: folder 10).
