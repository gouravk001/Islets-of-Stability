"""
Type I side branches in the census copies: complete the chains and re-measure the area tail (2026-11-30; authors'
decision after p4_type1_branches_check.py: "re-measure the 3 copies").

The census (K <= 50) finds orbits beyond trace-touching and pitchfork points only when it detects them directly at
larger K; for three type I copies (K_i = 15.58, 21.90, 40.79) it found none, and the 5 pi branch of K_i = 15.58 was
detected with a non-minimal period and discarded (p4_identification_check.py). The copies found by continuation
(extend_copies.py / extend_to_500.py, K_i >= 53) pass such points systematically (bridging) and store the orbits found
beyond them as additional chains. Here the same bridging is applied to every chain of all seven census type I copies
(also the four that have side branches, as a check that their chains are complete), and the bridged orbits are added
to the copy's chains exactly as extend_copies.py adds them (member K_f = window end after bridging; one member per
bridged orbit, K = K_f + d, x = the orbit there, K_i / K_f of its chain; orbits already stored within 1e-6 skipped).

Areas: A(K) of the type I copies is sampled on the common grid X_j = (K - K_i) K_i = j/60, j = 1..138, plus 14
refinement points near the peak (extend_to_500.py measure; islet_census.area_task, 10^4 leak-test iterations,
400^2 grid). The bridged orbits exist only beyond the end of their parent's window (X >= 2.00 in every copy), and
below it their continuation runs onto the parent orbit, which area_task counts once; so only the samples X_j >= 2.0
(j = 120..138) can change. These are re-measured with the completed chains, and two control samples (j = 100, 119)
must reproduce the stored values exactly. The new curve is the stored one with the 19 tail samples replaced; max A, V
(trapezoidal rule from A(K_i) = 0 to X = 2.3, as in extend_to_500.py) and the 1%-area length are recomputed.

Light NumPy, parallel over samples (no Numba; nothing else running). Runs from any directory.
Output: results/standard_map_2D/p4_type1_branches_measured.json (no stored file is changed here; installation:
p4_type1_branches_install.py)
"""
import os, sys  # noqa: E401  -- repository paths, see project_paths.py at the repository root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from project_paths import R2D, R4D  # noqa: E402,F401
# Repository version: this step was run on the census before the type I side branches were completed, i.e. on the
# files that p4_type1_branches_install.py later backed up into results/standard_map_2D/v2_backup/ (see README.md).
CENSUS0 = os.path.join(R2D, "v2_backup")
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")

import numpy as np  # noqa: E402

from fast_quadtree import stability_window, wrap  # noqa: E402
from p4_type1_branches_check import bridge  # noqa: E402

OUT = os.path.join(R2D, "p4_type1_branches_measured.json")
TYPE1 = "type I (period 4)"
DX = 1.0 / 60
J_TAIL = list(range(120, 139))
J_CONTROL = [100, 119]
WORKERS = int(os.environ.get("WORKERS", 18))


def completed_members(r):
    """Census members with their K_f extended by bridging, plus one member per bridged orbit (as extend_copies.py)."""
    members = []
    extra = []
    for m in r["members"]:
        dK0 = min(1e-3, 0.02 / m["K"])
        Ki, Kf, xi, xf = stability_window(np.array(m["x"]), m["K"], 4, dK0=dK0)
        Kf_b, br = bridge(np.array(xf), Kf, dK0)
        members.append(dict(K=m["K"], x=m["x"], Ki=m["Ki"], Kf=float(max(m["Kf"], Kf_b))))
        for b in br:
            extra.append(dict(K=b["K"], x=b["x"], Ki=m["Ki"], Kf=float(Kf_b)))
    for e in extra:
        if not any(np.hypot(*wrap(np.array(mm["x"]) - np.array(e["x"]))) < 1e-6 for mm in members):
            members.append(e)
    return members


def _area(args):
    import islet_census as ic
    key, j, K, members = args
    ic.MAX_ITER = 10000
    return dict(key=key, j=j, K=K, A=float(ic.area_task((0, K, 4, members, 400))["A"]))


def main():
    import islet_census as ic
    fin = json.load(open(os.path.join(CENSUS0, "islets_final.json")))
    copies = sorted([r for r in fin if r.get("family") == TYPE1 and not r.get("extended")], key=lambda r: r["Ki"])
    recs, tasks = {}, []
    for r in copies:
        key = f"{r['Ki']:.6f}"
        mem = completed_members(r)
        grid = r["Ki"] + np.arange(1, 139) * DX / r["Ki"]          # identical to extend_to_500.grid_of
        stored = {round(k, 12): a for k, a in r["A_curve"]}
        recs[key] = dict(Ki=r["Ki"], Kf_old=r["Kf"], n_chains_old=r["n_chains"], members=mem, n_chains_new=len(mem),
                         Kf_new=max(m["Kf"] for m in mem), grid=grid, stored=stored, A_curve_old=r["A_curve"],
                         maxA_old=r["maxA"], V_old=r["V"], dK_1pct_old=r["dK_1pct"])
        print(f"K_i = {r['Ki']:.4f}: {r['n_chains']} chains -> {len(mem)}; X_f {(r['Kf'] - r['Ki']) * r['Ki']:.3f} -> "
              f"{(recs[key]['Kf_new'] - r['Ki']) * r['Ki']:.3f}", flush=True)
        for j in J_TAIL + J_CONTROL:
            tasks.append((key, j, float(grid[j - 1]), mem))
    print(f"{len(tasks)} area evaluations", flush=True)
    res = []
    with ProcessPoolExecutor(WORKERS) as ex:
        futs = [ex.submit(_area, t) for t in tasks]
        for n, fu in enumerate(as_completed(futs), 1):
            res.append(fu.result())
            if n % 20 == 0 or n == len(tasks):
                print(f"  {n}/{len(tasks)}", flush=True)
    out = []
    for key, rec in recs.items():
        new = {x["j"]: x for x in res if x["key"] == key}
        rows = []
        for j in J_CONTROL + J_TAIL:
            K = new[j]["K"]
            rows.append(dict(j=j, X=j / 60, K=K, A_stored=rec["stored"].get(round(K, 12)), A_new=new[j]["A"],
                             control=j in J_CONTROL))
        ctrl_ok = all(x["A_stored"] is not None and x["A_new"] == x["A_stored"] for x in rows if x["control"])
        repl = {round(x["K"], 12): x["A_new"] for x in rows if not x["control"]}
        curve = [[k, repl.get(round(k, 12), a)] for k, a in rec["A_curve_old"]]
        c = np.array(curve)
        maxA, V = float(c[:, 1].max()), float(np.trapezoid(c[:, 1], c[:, 0]))
        L = float(ic.length_from_area(c))
        out.append(dict(Ki=rec["Ki"], Kf_old=rec["Kf_old"], Kf_new=rec["Kf_new"], n_chains_old=rec["n_chains_old"],
                        n_chains_new=rec["n_chains_new"], X_f_new=(rec["Kf_new"] - rec["Ki"]) * rec["Ki"],
                        controls_reproduced=ctrl_ok, samples=rows, members=rec["members"], A_curve=curve,
                        maxA_old=rec["maxA_old"], maxA=maxA, V_old=rec["V_old"], V=V, dK_1pct_old=rec["dK_1pct_old"],
                        dK_1pct=L))
        ch = [x for x in rows if not x["control"] and x["A_new"] != x["A_stored"]]
        print(f"K_i = {rec['Ki']:.4f}: controls reproduced {ctrl_ok}; tail samples changed {len(ch)}/19; "
              f"max A {maxA / rec['maxA_old']:.6f} x stored; V {V / rec['V_old'] - 1:+.4%}; "
              f"dK(1%) {L / rec['dK_1pct_old'] - 1:+.4%}", flush=True)
    with open(OUT, "w") as f:
        json.dump(dict(script="Phase1/p4_type1_branches_measure.py", copies=out), f, indent=1)
    print("wrote", OUT)


if __name__ == "__main__":
    sys.exit(main())
