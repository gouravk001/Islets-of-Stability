"""
Phase 3 of the plan of 2026-11-28 (leakage science; RESULTS_REGISTRY.md B8), part 1: leakage runs.

Questions (paper Sect. 6 and the review): (1) the coupling-induced loss continues over hundreds of beat periods (the
"slow tail"); is the late loss rate a power of eps (resonance-driven, as the exchange of action of Sect. 5.3), or
does it fall off like exp(-c / eps^a), the Nekhoroshev form that signals Arnold diffusion? (2) Is the leakage the
same for every copy of all three families (the paper's leakage runs cover accelerator modes n <= 8 and the first
three type II copies; type I is missing)? (3) The scaling form eps^a G(T eps^b) of the loss, with a denser eps grid
and longer runs (the time exponent b was poorly determined because the runs to 1e6 do not reach saturation).

Protocol = the paper's leakage runs (leakage.py), extended in time, in eps and in copies:
  synchronized islet at its census peak K (the K of leakage.json for the nine islets run there, so that the new
  curves continue the old ones -- for type II K_i = 18.41 this is 18.5112, (K - K_i)K_i = 1.80, slightly below the
  present census peak 18.5133; otherwise census.json K_peak), box = the census box (1.3 times the island extent),
  N points numpy default_rng(1).uniform(-1, 1, (N, 4)) (the first N points of leakage.py's sample, so runs with
  different N or T share their first points), survival counted at log-spaced checkpoints (20 per decade from
  T = 10), the eps = 0 control at the same K and with the same points, L(T) = S_eps(T) / S_0(T) normalized at
  T = 1e3. Island assignment (the centroid rule of the 4D measurements) only for type I, whose chains touch near
  the peak; accelerator and type II runs use the plain box test, as leakage.py.
Kernel: kernels_p3.survive_kernel in mode "fast" (map reductions x - 2pi floor(x/2pi), 2.4x faster than mode
"exact", which uses the modulo arithmetic of kernels4d.leak_kernel and reproduces it orbit by orbit). Neither mode
follows the true orbit of a chaotic trajectory over 1e8 steps (round-off), so the requirement is statistical
equivalence: `check` demands that fast and exact counts agree to within one binomial standard error at every
checkpoint (and reports how many escape steps are identical), and that the type I assignment of survive_kernel
equals leak_kernel's.

Runs (E9 = the eps values of the paper's leakage runs; EPS4 = 4 per decade, 10^(k/4)):
  D  all 41 islets of the census -- eps in E9 = 0, 1e-4, 3e-4, 1e-3, 3e-3, 0.01, 0.03, 0.1, 0.3; T = 1e6, N = 1e5
     (copy independence; alpha(T) pooled over all copies of each family; for the nine leakage.json islets the runs
     at the same eps reproduce leakage.json / leakage_small_eps.json point by point up to round-off)
  B  accelerator n = 1, 8; type II 11.89, 18.41, 43.80; type I 59.66 -- eps in E9, T = 1e7, N = 1e5 (same points
     as D, which they continue)
  A  accelerator n = 4, 12; type II 24.81; type I 21.90 -- eps = 0 and EPS4 (1e-4 ... 0.178) and 0.3, T = 1e8,
     N = 5e4 (dense eps grid, slow tail)
  C  accelerator n = 4 -- eps = 0, 1e-3, 1e-2, T = 1e9, N = 1e4 (the first 1e4 points of A)
The plan asked for all ten A + B islets to 1e8 at 4 eps per decade (~29 h); A + B is the reduction to ~14 h, with
the long, dense runs on one copy of each family plus a second accelerator copy at large n.
Every run stores, besides the counts, the escape step of every orbit (p3_leak_orbits/<key>.npz; for type I also
the assignment at the checkpoints) and the final states of the survivors at T_max, for the frequency analysis
(phase3_freq.py). Survivors at T_max of groups A and C are classified by FTLE and SALI over a further 1e6 steps
from their final states (regular: FTLE < 0.05 and SALI > 1e-8 -- the criterion of App. A, phase3_census.sali_ftle).

    python phase3_leak.py check          # fast vs exact; type I assignment vs leak_kernel; leakage.json reproduced
    python phase3_leak.py boxcheck       # which box 0 the stored leakage runs used (type II copies)
    python phase3_leak.py run D|B|A|C    # -> results/coupled_maps_4D/p3_leak.jsonl (+ p3_leak_orbits/), resumable
"""
import os, sys  # noqa: E401  -- repository paths, see project_paths.py at the repository root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from project_paths import R2D, R4D  # noqa: E402,F401
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
OUT = R4D
RUN = os.path.join(OUT, "p3_leak.jsonl")
CHECK = os.path.join(OUT, "p3_leak_check.json")
ORBITS = os.path.join(OUT, "p3_leak_orbits")
SEED = 1
E9 = [0.0, 1e-4, 3e-4, 1e-3, 3e-3, 0.01, 0.03, 0.1, 0.3]
EPS4 = [0.0] + [float(f"{10 ** (k / 4):.3g}") for k in range(-16, -2)] + [0.3]   # 1e-4, 1.78e-4, ..., 0.178, 0.3


def all_labels():
    from phase3_census import islets
    return [s["family"] + " " + s["label"] for s in islets()]


GROUPS = {
    "D": dict(labels=None, eps=E9, T=1_000_000, N=100_000, classify=False),
    "B": dict(labels=["accelerator n=1", "accelerator n=8", "type II K_i=11.89", "type II K_i=18.41",
                      "type II K_i=43.80", "type I K_i=59.66"], eps=E9, T=10_000_000, N=100_000, classify=False),
    "A": dict(labels=["accelerator n=4", "accelerator n=12", "type II K_i=24.81", "type I K_i=21.90"], eps=EPS4,
              T=100_000_000, N=50_000, classify=True),
    "C": dict(labels=["accelerator n=4"], eps=[0.0, 1e-3, 1e-2], T=1_000_000_000, N=10_000, classify=True),
}


def checkpoints(T_max, per_decade=20):
    dec = np.log10(T_max) - 1
    return np.unique(np.round(np.logspace(1, np.log10(T_max), int(round(per_decade * dec)) + 1)).astype(np.int64))


def islet_setup(label):
    """(i, isl, K, C (q,4), w (q,2), others (m,2), source of K)"""
    from measure4d import sync_boxes
    from phase3_census import islets
    isl_all = islets()
    i = next(j for j, s in enumerate(isl_all) if s["family"] + " " + s["label"] == label)
    old = [r for r in json.load(open(os.path.join(OUT, "leakage.json"))) if r["label"] == label]
    if old:
        K, src = old[0]["K"], "leakage.json"
    else:
        cen = {c["family"] + " " + c["label"]: c for c in json.load(open(os.path.join(OUT, "census.json")))["islets"]}
        K, src = cen[label]["K_peak"], "census K_peak"
    isl, C, w, oth = sync_boxes(i, K)
    O = np.ascontiguousarray(np.asarray(oth, dtype=float).reshape(-1, 2)) if oth is not None and len(oth) else np.zeros((0, 2))
    return i, isl, float(K), np.ascontiguousarray(C, dtype=float), np.ascontiguousarray(w, dtype=float), O, src


def initial(C, w, N, seed=SEED):
    from measure4d import initial_points
    u = np.random.default_rng(seed).uniform(-1, 1, (N, 4))
    return initial_points(u, C, w, w)


def fname(key):
    return os.path.join(ORBITS, key.replace(" ", "_").replace("|", "__").replace("=", "") + ".npz")


def one_run(label, eps, T_max, N, classify, fast=True):
    from kernels_p3 import survive_kernel
    from kernels4d import sali_kernel
    i, isl, K, C, w, O, src = islet_setup(label)
    use = isl["family"] == "type I" and O.shape[0] > 0
    t1, p1, t2, p2 = initial(C, w, N)
    cps = checkpoints(T_max)
    t0 = time.time()
    esc, asg, f1, g1, f2, g2 = survive_kernel(t1, p1, t2, p2, C, w, w, K, float(eps), int(isl["q"]), int(T_max),
                                              cps, O, O, use, fast)
    counts = [int(((esc > T) & asg[:, j]).sum()) for j, T in enumerate(cps)]
    key = f"{label}|{eps:g}|{T_max}|{N}"
    row = dict(key=key, label=label, family=isl["family"], i=i, q=isl["q"], K=K, K_source=src, eps=eps, N=N,
               seed=SEED, T_max=T_max, fast=fast, assignment=bool(use), checkpoints=cps.tolist(), counts=counts,
               seconds_run=time.time() - t0)
    surv = np.flatnonzero((esc > T_max) & asg[:, -1])
    extra = {}
    if classify and surv.size:
        t0 = time.time()
        nmax = 1_000_000
        f, smin = sali_kernel(f1[surv], g1[surv], f2[surv], g2[surv], K, float(eps), nmax,
                              np.array([10_000, 100_000, nmax], dtype=np.int64))
        reg = (f < 0.05) & (smin > 1e-8)
        row.update(n_classified=int(surv.size), classify_steps=[10_000, 100_000, nmax],
                   frac_regular=reg.mean(axis=0).tolist(), seconds_classify=time.time() - t0)
        extra = dict(ftle=f, sali_min=smin)
    os.makedirs(ORBITS, exist_ok=True)
    np.savez_compressed(fname(key), esc=esc.astype(np.int32), survivors=surv.astype(np.int32),
                        final=np.stack([f1[surv], g1[surv], f2[surv], g2[surv]], axis=1), checkpoints=cps,
                        **(dict(assigned=asg) if use else {}), **extra)
    return row


def check():
    """(1) fast vs exact kernel, accelerator n = 4 at eps = 1e-3, N = 1e4, T = 1e7: counts within one binomial
    standard error at every checkpoint; (2) type I K_i = 21.90 at eps = 0.01, N = 2e4, T = 1e5: survive_kernel
    (exact, with assignment) gives the same counts (esc > T and assigned) as kernels4d.leak_kernel at every
    checkpoint, and fast mode agrees within one standard error; (3) leakage.json (accelerator n = 4, eps = 0.01,
    N = 1e5, T = 1e6, NumPy) reproduced within one standard error; (4) box construction = leakage.py's."""
    from kernels_p3 import survive_kernel
    from kernels4d import leak_kernel
    from islets4d import orbit_path, orbit_at, island_boxes
    out = {}

    def agree(a, b):
        a, b = np.asarray(a), np.asarray(b)
        se = np.sqrt(np.maximum(np.maximum(a, b), 1))
        return dict(max_abs_diff=int(np.abs(a - b).max()), n_cp_diff=int((a != b).sum()),
                    max_diff_over_se=float((np.abs(a - b) / se).max()), ok=bool((np.abs(a - b) <= se).all()))

    # (1)
    i, isl, K, C, w, O, src = islet_setup("accelerator n=4")
    t1, p1, t2, p2 = initial(C, w, 10_000)
    T = 10_000_000
    cps = checkpoints(T)
    r = {}
    for fast in (False, True):
        t0 = time.time()
        r[fast] = survive_kernel(t1, p1, t2, p2, C, w, w, K, 1e-3, int(isl["q"]), T, cps, O, O, False, fast)
        print(f"  (1) mode {'fast' if fast else 'exact'}: {time.time() - t0:.0f}s, survivors at 1e7: "
              f"{int((r[fast][0] > T).sum())}", flush=True)
    ce = [int((r[False][0] > t).sum()) for t in cps]
    cf = [int((r[True][0] > t).sum()) for t in cps]
    out["1_fast_vs_exact"] = dict(agree(ce, cf), identical_escape_steps=float((r[False][0] == r[True][0]).mean()),
                                  n_survivors_1e3=ce[list(cps).index(1000)], n_survivors_end=ce[-1])
    print("check (1)", out["1_fast_vs_exact"], flush=True)
    # (2)
    i, isl, K, C, w, O, src = islet_setup("type I K_i=21.90")
    t1, p1, t2, p2 = initial(C, w, 20_000)
    T = 100_000
    cps = checkpoints(T)
    esc_l, asg_l = leak_kernel(t1, p1, t2, p2, C, w, w, K, 0.01, int(isl["q"]), T, np.array([1.0]), cps, O, O, True)
    cl = [int(((esc_l[:, 0] > t) & asg_l[:, j]).sum()) for j, t in enumerate(cps)]
    res = {}
    for fast in (False, True):
        esc, asg, *_ = survive_kernel(t1, p1, t2, p2, C, w, w, K, 0.01, int(isl["q"]), T, cps, O, O, True, fast)
        res[fast] = [int(((esc > t) & asg[:, j]).sum()) for j, t in enumerate(cps)]
    out["2_typeI_assignment"] = dict(n_others=int(O.shape[0]), exact_equals_leak_kernel=res[False] == cl,
                                     fast_vs_leak_kernel=agree(cl, res[True]), counts_1e3_1e5=[cl[list(cps).index(1000)], cl[-1]])
    print("check (2)", out["2_typeI_assignment"], flush=True)
    # (3)
    i, isl, K, C, w, O, src = islet_setup("accelerator n=4")
    L = next(x for x in json.load(open(os.path.join(OUT, "leakage.json"))) if x["label"] == "accelerator n=4" and x["eps"] == 0.01)
    t1, p1, t2, p2 = initial(C, w, L["N"])
    cps = np.array(sorted(int(k) for k in L["counts"]), dtype=np.int64)
    esc, *_ = survive_kernel(t1, p1, t2, p2, C, w, w, K, 0.01, int(isl["q"]), int(cps.max()), cps, O, O, False, True)
    cnt = [int((esc > t).sum()) for t in cps]
    out["3_leakage_json"] = dict(agree([L["counts"][str(t)] for t in cps], cnt), K=K, seed=L.get("seed", SEED))
    print("check (3)", out["3_leakage_json"], flush=True)
    # (4)
    path = orbit_path(isl["member"], isl["q"])
    c, ww, _ = island_boxes(orbit_at(path, K, isl["q"]), K, isl["q"])
    out["4_boxes_equal"] = bool(np.array_equal(np.hstack([c, c]), C) and np.array_equal(ww, w))
    print("check (4) boxes equal:", out["4_boxes_equal"], flush=True)
    ok = (out["1_fast_vs_exact"]["ok"] and out["2_typeI_assignment"]["exact_equals_leak_kernel"]
          and out["2_typeI_assignment"]["fast_vs_leak_kernel"]["ok"] and out["3_leakage_json"]["ok"] and out["4_boxes_equal"])
    out["PASS"] = bool(ok)
    json.dump(out, open(CHECK, "w"), indent=1)
    print("check:", "PASS" if ok else "FAIL", flush=True)
    if not ok:
        sys.exit(1)


def run(group):
    g = GROUPS[group]
    labels = g["labels"] or all_labels()
    done = set()
    if os.path.exists(RUN):
        done = {json.loads(l)["key"] for l in open(RUN)}
    tasks = [(lab, e) for lab in labels for e in g["eps"]]
    print(f"run {group}: {len(tasks)} runs, T = {g['T']:.0e}, N = {g['N']}", flush=True)
    t_start = time.time()
    for k, (lab, e) in enumerate(tasks, 1):
        key = f"{lab}|{e:g}|{g['T']}|{g['N']}"
        if key in done:
            continue
        row = one_run(lab, e, g["T"], g["N"], g["classify"])
        with open(RUN, "a") as fo:
            fo.write(json.dumps(row) + "\n")
        j3 = row["checkpoints"].index(1000)
        print(f"  [{group} {k}/{len(tasks)}, {(time.time() - t_start) / 60:.0f} min] {key}: S(1e3) = {row['counts'][j3]}, "
              f"S(T_max) = {row['counts'][-1]}, {row['seconds_run']:.0f}s"
              + (f", regular after 1e4/1e5/1e6 steps {', '.join(f'{x:.3f}' for x in row['frac_regular'])} of "
                 f"{row['n_classified']} ({row['seconds_classify']:.0f}s)" if "frac_regular" in row else ""), flush=True)


def boxcheck():
    """Why group D differs from leakage.json / leakage_small_eps.json for some type II copies already at T = 10:
    the stored runs (2026-11-02 and 11-05) were made before the last edits of islets4d.py / phase3_census.py
    (2026-11-06), which can change which point of the q = 2 orbit carries box 0 (registry B1.2). Test with
    leakage.py's own NumPy loop (survival(), seed 1, N = 1e5) up to T = 126, where round-off plays no role: counts
    with box 0 at orbit point 0 (current construction) and at orbit point 1 (box sequence rolled by one step),
    against the stored counts."""
    from leakage import survival
    from islets4d import orbit_path, orbit_at, island_boxes
    from phase3_census import islets
    isl_all = islets()
    old = json.load(open(os.path.join(OUT, "leakage.json"))) + json.load(open(os.path.join(OUT, "leakage_small_eps.json")))
    out = []
    for lab in sorted({r["label"] for r in old}):
        i = next(j for j, s in enumerate(isl_all) if s["family"] + " " + s["label"] == lab)
        isl = isl_all[i]
        K = next(r["K"] for r in old if r["label"] == lab)
        c, w, _ = island_boxes(orbit_at(orbit_path(isl["member"], isl["q"]), K, isl["q"]), K, isl["q"])
        variants = {"point 0 (current)": (c, w)}
        if isl["q"] > 1:
            variants["point 1 (rolled)"] = (np.roll(c, -1, 0), np.roll(w, -1, 0))
        for e in (0.0, 0.003):
            o = [r for r in old if r["label"] == lab and r["eps"] == e and r["N"] == 100000 and r["T_max"] == 1000000]
            if not o:
                continue
            oc = {int(k): v for k, v in o[0]["counts"].items()}
            res = {}
            for name, (cc, ww) in variants.items():
                cnt = survival(cc, ww, K, isl["q"], e, 100000, 126, seed=1)
                res[name] = int(max(abs(cnt[t] - oc[t]) for t in cnt if t in oc))
            out.append(dict(label=lab, eps=e, max_abs_diff_T_le_126=res))
            print(lab, e, res, flush=True)
    json.dump(out, open(os.path.join(OUT, "p3_leak_boxcheck.json"), "w"), indent=1)


if __name__ == "__main__":
    if sys.argv[1] == "check":
        check()
    elif sys.argv[1] == "boxcheck":
        boxcheck()
    else:
        run(sys.argv[2])
