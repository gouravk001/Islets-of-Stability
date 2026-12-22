"""
Leakage (Arnold diffusion) out of synchronized 4D islets: survival fraction S(T) of points started in the
islet's 4D box that have stayed in the box sequence up to step T, recorded at log-spaced T in one pass.

    python leakage.py run       # grid in eps and copy n (accelerator modes) + type II copies, T up to 1e6
    python leakage.py checks    # box-size dependence, eps = 0 controls, a few runs to 1e7, SALI of survivors
    python leakage.py small     # eps = 1e-4, 3e-4, 1e-3 (T = 1e6) and eps = 1e-3 to 1e7 -> leakage_small_eps.json

S(T) is normalised by S(T0) at T0 = 1e3 (by then points outside the islet have left), so the decay
measures slow leakage from inside the islet.
"""
import os, sys  # noqa: E401  -- repository paths, see project_paths.py at the repository root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from project_paths import R2D, R4D  # noqa: E402,F401
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

from islets4d import TWO_PI, wrap, island_boxes, orbit_path, orbit_at
from phase3_census import islets, load as load3

OUT = R4D
WORKERS = int(os.environ.get("WORKERS", 18))


def checkpoints(T_max):
    return sorted(set(np.unique(np.round(np.logspace(1, np.log10(T_max), 60)).astype(int)).tolist()))


def survival(centres, halfw, K, q, eps, N, T_max, seed=0):
    """Counts of points still inside the box sequence at each checkpoint (synchronized islet)."""
    rng = np.random.default_rng(seed)
    u = rng.uniform(-1, 1, (N, 4))
    c, w = centres[0], halfw[0]
    t1 = (c[0] + u[:, 0] * w[0]) % TWO_PI
    p1 = (c[1] + u[:, 1] * w[1]) % TWO_PI
    t2 = (c[0] + u[:, 2] * w[0]) % TWO_PI
    p2 = (c[1] + u[:, 3] * w[1]) % TWO_PI
    cps = checkpoints(T_max)
    counts = {}
    nxt = 0
    for s in range(1, T_max + 1):
        cp = eps * np.sin(t1 - t2)
        p1 = (p1 + K * np.sin(t1) + cp) % TWO_PI
        p2 = (p2 + K * np.sin(t2) - cp) % TWO_PI
        t1 = (t1 + p1) % TWO_PI
        t2 = (t2 + p2) % TWO_PI
        k = s % q
        keep = ((np.abs(wrap(t1 - centres[k, 0])) < halfw[k, 0]) & (np.abs(wrap(p1 - centres[k, 1])) < halfw[k, 1])
                & (np.abs(wrap(t2 - centres[k, 0])) < halfw[k, 0]) & (np.abs(wrap(p2 - centres[k, 1])) < halfw[k, 1]))
        if not keep.all():
            t1, p1, t2, p2 = t1[keep], p1[keep], t2[keep], p2[keep]
        if s == cps[nxt]:
            counts[s] = int(t1.size)
            nxt += 1
            if nxt == len(cps) or t1.size == 0:
                break
    return counts


def task(args):
    i, eps, N, T_max, box_scale, seed = args
    isl = islets()[i]
    cen = {(r["family"], r["label"]): r for r in load3("census.json")["islets"]}[(isl["family"], isl["label"])]
    # repository version: the stored runs (leakage.json, leakage_small_eps.json, leakage_checks.json) were made at the
    # census peaks of an earlier census stage; they agree with K_peak to 4e-10 except for type II K_i = 18.41
    # (18.51117 instead of 18.51328). As in phase3_leak.islet_setup, the K of the stored run is used where there is
    # one, so that a re-run repeats the stored runs (see README.md).
    stored = [r["K"] for r in load3("leakage.json") if r["label"] == isl["family"] + " " + isl["label"]]
    K = stored[0] if stored else cen["K_peak"]
    path = orbit_path(isl["member"], isl["q"])
    x = orbit_at(path, K, isl["q"])
    c, w, _ = island_boxes(x, K, isl["q"])
    w = w * box_scale / 1.3
    t0 = time.time()
    counts = survival(c, w, K, isl["q"], eps, N, T_max, seed)
    return dict(i=i, label=isl["family"] + " " + isl["label"], family=isl["family"], Ki=cen["Ki"], K=K,
                eps=eps, N=N, T_max=T_max, box_scale=box_scale, counts=counts, seconds=time.time() - t0)


def accel_index(n):
    return n - 1


def type2_indices():
    isl = islets()
    return [j for j, s in enumerate(isl) if s["family"] == "type II"]


def run_parallel(tasks, label):
    out = []
    with ProcessPoolExecutor(WORKERS) as ex:
        futs = [ex.submit(task, t) for t in tasks]
        for k, f in enumerate(as_completed(futs), 1):
            out.append(f.result())
            print(f"    [{label}] {k}/{len(tasks)}", flush=True)
    return out


def run():
    eps_list = (0.003, 0.01, 0.03, 0.1, 0.3)
    ids = [accel_index(n) for n in (1, 2, 3, 4, 6, 8)] + type2_indices()[:4:1][:3]
    tasks = [(i, e, 100000, 1000000, 1.3, 1) for i in ids for e in eps_list]
    tasks += [(i, 0.0, 100000, 1000000, 1.3, 1) for i in ids]
    tasks.sort(key=lambda t: t[1])      # small eps (slow leakage, many survivors) first
    res = run_parallel(tasks, "survival")
    os.makedirs(OUT, exist_ok=True)
    json.dump(res, open(os.path.join(OUT, "leakage.json"), "w"), indent=1)


def checks():
    ids = [accel_index(1), accel_index(4), type2_indices()[0]]
    tasks = [(i, e, 50000, 1000000, 2.0, 2) for i in ids for e in (0.01, 0.1)]          # bigger box
    tasks += [(i, e, 20000, 10000000, 1.3, 3) for i in ids[:2] for e in (0.01, 0.1)]    # to 1e7
    res = run_parallel(tasks, "checks")
    json.dump(res, open(os.path.join(OUT, "leakage_checks.json"), "w"), indent=1)




def small_eps():
    """Onset of leakage: eps = 1e-4, 3e-4, 1e-3 (T = 1e6), plus eps = 1e-3 to T = 1e7 for two copies."""
    ids = [accel_index(n) for n in (1, 2, 4, 8)] + type2_indices()[:2]
    tasks = [(i, e, 100000, 1000000, 1.3, 1) for i in ids for e in (1e-4, 3e-4, 1e-3)]
    tasks += [(i, 1e-3, 20000, 10000000, 1.3, 3) for i in (accel_index(1), accel_index(4))]
    tasks.sort(key=lambda t: -t[3])
    res = run_parallel(tasks, "small eps")
    json.dump(res, open(os.path.join(OUT, "leakage_small_eps.json"), "w"), indent=1)


if __name__ == "__main__":
    {"run": run, "checks": checks, "small": small_eps}[sys.argv[1]]()
