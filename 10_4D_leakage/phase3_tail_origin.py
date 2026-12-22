"""
Phase 3, item 1 (RESULTS_REGISTRY.md B8): what were the orbits of the slow tail before the coupling acted?

All runs of a copy start from the same N points (seed 1), so orbit i of the eps run and orbit i of the eps = 0
control are the same initial condition. The eps = 0 survivors at T_max of groups A and C were classified from their
final state by FTLE and SALI over a further 1e6 steps (regular: FTLE < 0.05 and SALI > 1e-8, the criterion of App. A).
At eps = 0 the map is the product of two 2D maps, so this classification is that of the uncoupled orbit: regular if
both 2D components lie on invariant curves (or in island chains), chaotic if either lies in a chaotic layer inside
its island.

For every run with eps > 0 and the orbits that are lost from the islet (not "alive": escaped, or for type I no longer
assigned to its island) in a time window, count those that survive at eps = 0 to T_max and how many of them are
chaotic at eps = 0. Windows: early [1e3, 1e5], middle [1e5, 1e6], tail [1e6, T_max]; also the orbits still alive
at T_max. Compared with the chaotic fraction of all eps = 0 survivors, this shows whether the coupling-induced loss
comes from orbits that are already chaotic (confined in a 2D chaotic layer) at eps = 0, or from regular ones.

    python phase3_tail_origin.py      # -> results/coupled_maps_4D/p3_tail_origin.json   (light: NumPy)
"""
import os, sys  # noqa: E401  -- repository paths, see project_paths.py at the repository root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from project_paths import R2D, R4D  # noqa: E402,F401
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
OUT = R4D


def alive(z, T):
    cps = list(z["checkpoints"])
    a = z["esc"] > T
    if "assigned" in z.files:
        a &= z["assigned"][:, cps.index(T)]
    return a


def main():
    from phase3_leak import fname
    rows = [json.loads(l) for l in open(os.path.join(OUT, "p3_leak.jsonl"))]
    res = dict(method=__doc__.strip().split("\n\n")[1], runs=[])
    for c in [r for r in rows if r["eps"] == 0 and r["T_max"] >= 100_000_000]:
        z0 = np.load(fname(c["key"]))
        N, Tm = c["N"], c["T_max"]
        surv0 = z0["survivors"]
        reg0 = (z0["ftle"][:, -1] < 0.05) & (z0["sali_min"][:, -1] > 1e-8)
        chaotic0 = np.zeros(N, bool)
        chaotic0[surv0[~reg0]] = True
        s0 = np.zeros(N, bool)
        s0[surv0] = True
        base = dict(label=c["label"], T_max=Tm, N=N, n_surv0=int(s0.sum()), frac_chaotic_surv0=float((~reg0).mean()))
        for r in sorted([x for x in rows if x["label"] == c["label"] and x["T_max"] == Tm and x["N"] == N and x["eps"] > 0],
                        key=lambda x: x["eps"]):
            z = np.load(fname(r["key"]))
            rec = dict(base, eps=r["eps"])
            for name, (T1, T2) in dict(early=(1e3, 1e5), middle=(1e5, 1e6), tail=(1e6, float(Tm))).items():
                lost = alive(z, int(T1)) & ~alive(z, int(T2))
                m = lost & s0
                rec[name] = dict(n_lost=int(lost.sum()), n_lost_surv0=int(m.sum()), n_chaotic0=int((m & chaotic0).sum()),
                                 frac_chaotic0=float((m & chaotic0).sum() / m.sum()) if m.sum() else None)
            m = alive(z, Tm) & s0
            rec["alive_at_Tmax"] = dict(n=int(alive(z, Tm).sum()), n_surv0=int(m.sum()), n_chaotic0=int((m & chaotic0).sum()),
                                       frac_chaotic0=float((m & chaotic0).sum() / m.sum()) if m.sum() else None)
            res["runs"].append(rec)
            print("%-20s %.0e eps %-8g chaotic at eps=0: survivors %.3f | lost early %s, middle %s, tail %s | alive %s" % (
                c["label"], Tm, r["eps"], base["frac_chaotic_surv0"],
                *("%d/%d" % (rec[k]["n_chaotic0"], rec[k]["n_lost_surv0"]) for k in ("early", "middle", "tail")),
                "%d/%d" % (rec["alive_at_Tmax"]["n_chaotic0"], rec["alive_at_Tmax"]["n_surv0"])), flush=True)
    json.dump(res, open(os.path.join(OUT, "p3_tail_origin.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
