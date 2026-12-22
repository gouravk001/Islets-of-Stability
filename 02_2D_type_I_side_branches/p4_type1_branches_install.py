"""
E2 of RESULTS_REGISTRY.md section E: install the type I tails measured with complete chain sets.

Input: results/standard_map_2D/p4_type1_tail_search.json (chain sets of the 31 type I copies measured on the common grid,
completed by bridging, symmetry images and the direct search) and results/standard_map_2D/p4_type1_tail_search_measured.json
(their A(K) curves: the stored common-grid curves with the 19 samples X_j = j/60 >= 2.0 re-measured; controls
reproduced exactly, max A unchanged -- both asserted here).

For the 15 type I copies of the paper (islets_measured.json records with A_grid; islets_ext500_measured.json records
with paper=True) and the 16 measured copies beyond K = 100 (islets_ext500_measured.json, paper absent): members (the
completed chain set), n_chains, K_f (largest K_f of the members, i.e. including the side branches), dK = K_f - K_i,
A_curve, max A, V (trapezoidal rule, as before) and, where the record has them, dK_area / dK_1pct.
islets.json (the census grouping output) keeps the census chains; the chain sets before this step are in the backups.

Backups first (kept if they already exist): results/standard_map_2D/v2_backup/ <- islets_measured.json, islets_final.json,
fits.json, islets_ext500_measured.json, ext500_areas_report.json, power_laws.png, area_curves_rescaled.png,
census_timeline.png.  Run:  python 02_2D_type_I_side_branches/p4_type1_branches_install.py
Then: python 01_2D_islets_census/islet_census.py report; python 01_2D_islets_census/make_figures.py timeline;
python 03_2D_types_I_II_up_to_K500/extend_to_500.py areas_report; python 11_error_budget_tables/systematics_budget.py;
python 11_error_budget_tables/p4_corrections.py; 12_figures/article_figures_bw.py (power_laws_2d);
python 12_figures/collect_figures.py.
"""
import os, sys  # noqa: E401  -- repository paths, see project_paths.py at the repository root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from project_paths import R2D, R4D  # noqa: E402,F401
import json
import os
import shutil

import numpy as np

OUT = R2D
BK = os.path.join(OUT, "v2_backup")
TYPE1 = "type I (period 4)"
BACKUP = ("islets_measured.json", "islets_final.json", "fits.json", "islets_ext500_measured.json",
          "ext500_areas_report.json", "power_laws.png", "area_curves_rescaled.png", "census_timeline.png")


def main():
    srch = {c["key"]: c for c in json.load(open(os.path.join(OUT, "p4_type1_tail_search.json")))["copies"]}
    meas = {c["key"]: c for c in json.load(open(os.path.join(OUT, "p4_type1_tail_search_measured.json")))["copies"]}
    assert set(srch) == set(meas) and len(srch) == 31, (len(srch), len(meas))
    for k, c in meas.items():
        assert c["controls_reproduced"], k
        assert c["maxA"] == c["maxA_stored"], k
    os.makedirs(BK, exist_ok=True)
    for f in BACKUP:
        src, dst = os.path.join(OUT, f), os.path.join(BK, f)
        if os.path.exists(src) and not os.path.exists(dst):
            shutil.copy2(src, dst)

    def update(r, key):
        s, m = srch[key], meas[key]
        assert abs(r["Ki"] - m["Ki"]) < 1e-12, key
        r["members"] = s["members"]
        r["n_chains"] = len(s["members"])
        r["Kf"] = float(max(mm["Kf"] for mm in s["members"]))
        r["dK"] = r["Kf"] - r["Ki"]
        r["A_curve"], r["maxA"], r["V"] = m["A_curve"], m["maxA"], m["V"]
        if "dK_area" in r:
            c = np.array(m["A_curve"])
            nz = c[c[:, 1] > 0, 0]
            r["dK_area"] = float(nz.max() - nz.min()) if nz.size else 0.0
        if "dK_1pct" in r:
            r["dK_1pct"] = m["dK_1pct"]

    # repository version: read the pre-installation state from the backups, so that a re-run reproduces the stored files
    measured = json.load(open(os.path.join(BK, "islets_measured.json")))
    n1 = 0
    for r in measured["islets"]:
        if r["q"] == 4 and r.get("A_grid"):
            update(r, f"paper|{r['Ki']:.6f}")
            n1 += 1
    ext = json.load(open(os.path.join(BK, "islets_ext500_measured.json")))
    n2 = n3 = 0
    for r in ext:
        if r.get("family") != TYPE1:
            continue
        if r.get("paper"):
            update(r, f"paper|{r['Ki']:.6f}")
            n2 += 1
        else:
            update(r, f"ext500|{r['Ki']:.6f}")
            n3 += 1
    assert (n1, n2, n3) == (15, 15, 16), (n1, n2, n3)
    json.dump(measured, open(os.path.join(OUT, "islets_measured.json"), "w"), indent=1)
    json.dump(ext, open(os.path.join(OUT, "islets_ext500_measured.json"), "w"), indent=1)
    print(f"installed: {n1} records in islets_measured.json, {n2} + {n3} in islets_ext500_measured.json; backups in {BK}")


if __name__ == "__main__":
    main()
