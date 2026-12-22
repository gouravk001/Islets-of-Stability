"""
Type I area tails with complete chain sets (2026-11-30; follows p4_type1_branches_measure.py).

Findings so far: inside the central window (X = (K - K_i) K_i < 2) the chain set of every type I copy is closed under
the map's symmetries S(theta, p) = (-theta, -p), I_a(theta, p) = (-theta, p + K sin theta) and S o I_a (tested at
X = 0.3, 1.0, 1.8: every image of a stable chain is a stable chain of the copy). Beyond it (X >= 2, side branches born
where the central orbit ends) the chain sets of most copies are not closed -- also in the copies found by continuation
(extend_copies.py / extend_to_500.py), whose bridging finds one stable solution per restart. An image of a stable
chain under these maps is a stable chain born at the same K_i, i.e. a chain of the same islet (the definition of
Sect. 2.2), so the side-branch area of these copies is incomplete.

Completion (the procedure used for the satellite families, SI S2): the chain set of each copy is extended by the
images of all its chains under S, I_a and S o I_a, each image taken at the K of the chain it comes from (S and I_a
commute, so one step closes the set). For the seven census copies the starting set is the census chains plus the
bridged chains of p4_type1_branches_measure.py; for the copies found by continuation it is their stored chains.
Closure is re-tested at X = 2.02, 2.1, 2.2 after the completion.

Areas: as in p4_type1_branches_measure.py -- the 19 samples X_j = j/60 >= 2.0 (j = 120..138) of the common type I grid
are re-measured with islet_census.area_task (10^4 iterations, 400^2 grid; identical orbits counted once), and two
control samples (j = 100, 119) must reproduce the stored values exactly. All 31 type I copies measured on the common
grid: the 15 of the paper (K_i <= 97, islets_final.json) and the 16 measured copies beyond K = 100
(islets_ext500_measured.json). New curve = stored curve with the 19 tail samples replaced; max A, V and the 1%-area
length recomputed.

Parallel over samples (NumPy, no Numba; nothing else running). Runs from any directory.
Output: results/standard_map_2D/p4_type1_tails_complete.json (no stored file changed; installation: p4_type1_branches_install.py)
"""
import os, sys  # noqa: E401  -- repository paths, see project_paths.py at the repository root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from project_paths import R2D, R4D  # noqa: E402,F401
# Repository version: this step was run on the census before the type I side branches were completed, i.e. on the
# files that p4_type1_branches_install.py later backed up into results/standard_map_2D/v2_backup/ (see README.md).
CENSUS0 = os.path.join(R2D, "v2_backup")
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")

import numpy as np  # noqa: E402

from fast_quadtree import TWO_PI, continue_orbit, find_periodic_orbit, step, wrap  # noqa: E402

OUT = os.path.join(R2D, "p4_type1_tails_complete.json")
TYPE1 = "type I (period 4)"
DX = 1.0 / 60
J_TAIL = list(range(120, 139))
J_CONTROL = [100, 119]
X_CLOSURE = (2.02, 2.1, 2.2)
WORKERS = int(os.environ.get("WORKERS", 18))


def images(x, K):
    th, p = x
    return [np.array([-th, -p]) % TWO_PI,                                   # S
            np.array([-th, p + K * np.sin(th)]) % TWO_PI,                   # I_a
            np.array([th, -p - K * np.sin(th)]) % TWO_PI]                   # S o I_a


def orbit_pts(x, K):
    th, p = x
    out = []
    for _ in range(4):
        out.append(np.array([th, p]) % TWO_PI)
        th, p = step(th, p, K)
    return np.array(out)


def complete(members):
    """members + their images under S, I_a, S o I_a (at the member's K); images lying on the orbit of a member stored at
    the same K are skipped (the rest are merged by area_task when they coincide)."""
    out = [dict(m) for m in members]
    for m in members:
        for xi in images(np.array(m["x"], float), m["K"]):
            same_K = [o for o in out if abs(o["K"] - m["K"]) < 1e-12]
            if any(min(np.hypot(*wrap(q - xi)) for q in orbit_pts(np.array(o["x"], float), m["K"])) < 1e-6 for o in same_K):
                continue
            out.append(dict(K=m["K"], x=xi.tolist(), Ki=m["Ki"], Kf=m["Kf"], image=True))
    return out


def closure(members, Ki):
    res = []
    for X in X_CLOSURE:
        K = Ki + X / Ki
        h = min(1e-3, 0.02 / K)
        orbs = []
        for m in members:
            path = continue_orbit(np.array(m["x"], float), m["K"], 4, (np.sign(K - m["K"]) or 1.0) * h, K)
            if not path or abs(path[-1][0] - K) > 1.5 * h:
                continue
            r = find_periodic_orbit(*path[-1][1], K, 4)
            if r is None or abs(np.trace(r[1])) >= 2:
                continue
            P = orbit_pts(r[0], K)
            if not any(min(np.hypot(*wrap(o - P[0])) for o in O) < 1e-6 for O in orbs):
                orbs.append(P)
        miss = 0
        for P in orbs:
            for I in ((-P) % TWO_PI, np.c_[-P[:, 0], P[:, 1] + K * np.sin(P[:, 0])] % TWO_PI,
                      np.c_[P[:, 0], -P[:, 1] - K * np.sin(P[:, 0])] % TWO_PI):
                if not any(min(np.hypot(*wrap(o - I[0])) for o in O) < 1e-6 for O in orbs):
                    miss += 1
        res.append(dict(X=X, stable_orbits=len(orbs), missing_images=miss))
    return res


def _prep(args):
    key, Ki, members = args
    full = complete(members)
    return dict(key=key, members=full, closure_before=closure(members, Ki), closure_after=closure(full, Ki))


def _area(args):
    import islet_census as ic
    key, j, K, members = args
    ic.MAX_ITER = 10000
    return dict(key=key, j=j, K=K, A=float(ic.area_task((0, K, 4, members, 400))["A"]))


def main():
    import islet_census as ic
    fin = json.load(open(os.path.join(CENSUS0, "islets_final.json")))
    ext = json.load(open(os.path.join(CENSUS0, "islets_ext500_measured.json")))
    bridged = {round(c["Ki"], 6): c["members"] for c in json.load(open(os.path.join(R2D, "p4_type1_branches_measured.json")))["copies"]}
    recs = {}
    for r in sorted([r for r in fin if r.get("family") == TYPE1], key=lambda r: r["Ki"]):
        recs[f"paper|{r['Ki']:.6f}"] = dict(set="K_i <= 97 (paper)", r=r, start=bridged.get(round(r["Ki"], 6), r["members"]))
    for r in sorted([r for r in ext if r.get("family") == TYPE1 and not r.get("paper")], key=lambda r: r["Ki"]):
        recs[f"ext500|{r['Ki']:.6f}"] = dict(set="K_i > 100 (ext500)", r=r, start=r["members"])
    print(f"{len(recs)} type I copies; completing the chain sets", flush=True)
    with ProcessPoolExecutor(WORKERS) as ex:
        for fu in as_completed([ex.submit(_prep, (k, v["r"]["Ki"], v["start"])) for k, v in recs.items()]):
            x = fu.result()
            recs[x["key"]].update(members=x["members"], closure_before=x["closure_before"], closure_after=x["closure_after"])
    for k, v in recs.items():
        print(f"  {k}: {len(v['start'])} -> {len(v['members'])} chains; missing images at X = 2.02/2.1/2.2 before "
              f"{[c['missing_images'] for c in v['closure_before']]}, after {[c['missing_images'] for c in v['closure_after']]}",
              flush=True)
    tasks = []
    for k, v in recs.items():
        grid = v["r"]["Ki"] + np.arange(1, 139) * DX / v["r"]["Ki"]           # identical to extend_to_500.grid_of
        for j in J_TAIL + J_CONTROL:
            tasks.append((k, j, float(grid[j - 1]), v["members"]))
    print(f"{len(tasks)} area evaluations", flush=True)
    res = []
    with ProcessPoolExecutor(WORKERS) as ex:
        futs = [ex.submit(_area, t) for t in tasks]
        for n, fu in enumerate(as_completed(futs), 1):
            res.append(fu.result())
            if n % 50 == 0 or n == len(tasks):
                print(f"  {n}/{len(tasks)}", flush=True)
    out = []
    for k, v in recs.items():
        r = v["r"]
        stored = {round(kk, 12): a for kk, a in r["A_curve"]}
        new = {x["j"]: x for x in res if x["key"] == k}
        rows = [dict(j=j, X=j / 60, K=new[j]["K"], A_stored=stored.get(round(new[j]["K"], 12)), A_new=new[j]["A"],
                     control=j in J_CONTROL) for j in J_CONTROL + J_TAIL]
        ctrl_ok = all(x["A_stored"] is not None and x["A_new"] == x["A_stored"] for x in rows if x["control"])
        repl = {round(x["K"], 12): x["A_new"] for x in rows if not x["control"]}
        curve = [[kk, repl.get(round(kk, 12), a)] for kk, a in r["A_curve"]]
        c = np.array(curve)
        maxA, V, L = float(c[:, 1].max()), float(np.trapezoid(c[:, 1], c[:, 0])), float(ic.length_from_area(c))
        out.append(dict(key=k, set=v["set"], Ki=r["Ki"], n_chains_start=len(v["start"]), n_chains=len(v["members"]),
                        closure_before=v["closure_before"], closure_after=v["closure_after"], controls_reproduced=ctrl_ok,
                        samples=rows, members=v["members"], A_curve=curve, maxA_old=r["maxA"], maxA=maxA, V_old=r["V"], V=V,
                        dK_1pct_old=r["dK_1pct"], dK_1pct=L))
        print(f"{k}: controls {ctrl_ok}; tail samples changed {sum(x['A_new'] != x['A_stored'] for x in rows if not x['control'])}/19; "
              f"max A x{maxA / r['maxA']:.6f}; V {V / r['V'] - 1:+.4%}; dK(1%) {L / r['dK_1pct'] - 1:+.4%}", flush=True)
    with open(OUT, "w") as f:
        json.dump(dict(script="Phase1/p4_type1_tails_complete.py", copies=out), f, indent=1)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
