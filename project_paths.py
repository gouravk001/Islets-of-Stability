"""Locations used by every script of this repository.

Each script starts with

    import os, sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from project_paths import R2D, R4D

which puts the repository root on the import path and imports this module. This module then

  * puts every code folder (common/ and the numbered topic folders) on the import path, so that a script can import
    the modules of another folder by name (for example `import islet_census` or `from islets4d import ...`), and
  * defines the two result folders:
        R2D = results/standard_map_2D   (2D standard map; formerly Phase1/census_results)
        R4D = results/coupled_maps_4D   (4D coupled standard maps; formerly Phase3/phase3_results)

Scripts can therefore be run from any directory, e.g. `python 01_2D_islets_census/islet_census.py report`.
"""
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
R2D = os.path.join(ROOT, "results", "standard_map_2D")
R4D = os.path.join(ROOT, "results", "coupled_maps_4D")
FIGURES = os.path.join(ROOT, "figures")

CODE_DIRS = sorted(d for d in os.listdir(ROOT)
                   if os.path.isdir(os.path.join(ROOT, d)) and (d == "common" or d[:2].isdigit()))
for _d in reversed(CODE_DIRS):
    _p = os.path.join(ROOT, _d)
    if _p not in sys.path:
        sys.path.insert(1, _p)
