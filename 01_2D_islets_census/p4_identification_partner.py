"""
Check for the SI paragraph on the islet missed by the census (B9 I, E3; 2026-12-02): is the unstable period-3 orbit that
Newton's method reaches from the seeds at K = 13.95 (trace 4.41, p4_identification_check.json) the partner born with
the missed islet in its saddle-node bifurcation at K_i = 13.942004?

Both orbits are followed from K = 13.95 down towards K_i in 39 equal steps with Newton's method (each step started from
the previous solution); at the birth of a saddle-node pair the two orbits coincide and both traces tend to +2.
Light NumPy. Runs from any directory. Output: results/standard_map_2D/p4_identification_partner.json
"""
import os, sys  # noqa: E401  -- repository paths, see project_paths.py at the repository root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from project_paths import R2D, R4D  # noqa: E402,F401
import json

import numpy as np

from fast_quadtree import TWO_PI, find_periodic_orbit, step, wrap

OUT = os.path.join(R2D, "p4_identification_partner.json")


def pts(x, K):
    th, p = x
    out = []
    for _ in range(3):
        out.append(np.array([th, p]) % TWO_PI)
        th, p = step(th, p, K)
    return np.array(out)


def dist(a, b, K):
    return float(min(np.hypot(*wrap(p - q)) for p in pts(a, K) for q in pts(b, K)))


def follow(xs, xu, K0, Ki):
    rs, ru = find_periodic_orbit(*xs, K0, 3), find_periodic_orbit(*xu, K0, 3)
    res = dict(K=K0, trace_stable=float(np.trace(rs[1])), trace_unstable=float(np.trace(ru[1])),
               distance=dist(rs[0], ru[0], K0), path=[])
    x_s, x_u = rs[0], ru[0]
    for K in np.linspace(K0, Ki + 1e-6, 40)[1:]:
        a, b = find_periodic_orbit(*x_s, K, 3), find_periodic_orbit(*x_u, K, 3)
        if a is None or b is None:
            break
        x_s, x_u = a[0], b[0]
        res["path"].append(dict(K=float(K), trace_stable=float(np.trace(a[1])), trace_unstable=float(np.trace(b[1])),
                                distance=dist(x_s, x_u, K)))
    last = res["path"][-1]
    res["partner"] = bool(last["distance"] < 1e-3 and abs(last["trace_stable"] - 2) < 1e-3
                          and abs(last["trace_unstable"] - 2) < 1e-3)
    return res


def main():
    chk = json.load(open(os.path.join(R2D, "p4_identification_check.json")))
    miss = chk["missed_islets"][0]
    Ki, K0 = miss["Ki"], 13.95
    rows = miss["detection"]["13.95"]["regions"]
    # the islet's two chains (the orbit and its image under S) and the trace-4.41 solutions reached from the seeds;
    # each such solution is paired with the nearer chain (they come in mirror-image pairs)
    chains = [np.array(miss["orbit_points"][0]), np.array(miss["mirror_orbit_points"][0])]
    sols = [r["newton_q"] for r in rows if r.get("newton_q", {}).get("result") == "unstable orbit"
            and abs(r["newton_q"]["trace"] - 4.41) < 0.01]
    out = dict(Ki=Ki, K=K0, pairs=[])
    for n in sols:
        xu = np.array(n["x"])
        xs = min(chains, key=lambda c: dist(c, xu, K0))
        out["pairs"].append(dict(unstable_x=n["x"], stable_x=xs.tolist(), **follow(xs, xu, K0, Ki)))
    out["all_partners"] = bool(out["pairs"]) and all(p["partner"] for p in out["pairs"])
    json.dump(out, open(OUT, "w"), indent=1)
    for p in out["pairs"]:
        last = p["path"][-1]
        print(f"unstable solution {np.round(p['unstable_x'], 4)}: at K = {K0} traces {p['trace_stable']:.3f} / "
              f"{p['trace_unstable']:.3f}, distance {p['distance']:.4f}; at K = {last['K']:.6f} traces "
              f"{last['trace_stable']:.4f} / {last['trace_unstable']:.4f}, distance {last['distance']:.2e} -> "
              f"saddle-node partner: {p['partner']}")
    print(f"{len(out['pairs'])} trace-4.41 solutions, all saddle-node partners of the islet's chains: {out['all_partners']}; wrote {OUT}")


if __name__ == "__main__":
    main()
