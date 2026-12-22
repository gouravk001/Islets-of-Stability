"""Addition to p4_exact_ends.json (run after p4_exact_ends.py): the type II central orbit near the end of its window.

For every type II copy (islets_final.json), the central member detected before the pitchfork is continued to
K = 2 pi n - dK for dK = 1e-3 ... 1e-7 (the smallest dK the continuation reaches is kept). The script records how far
its point then lies from (pi/2, pi) or (3pi/2, pi), and the trace of its monodromy matrix (tr M^2 -> 2); the article
quotes the largest distance at K = 2 pi n - 1e-7. Adds the key "type II central orbit at 2 pi n" to
results/standard_map_2D/p4_exact_ends.json.

    python 04_2D_exact_results_symmetry/p4_exact_ends_pivot.py
"""
import os, sys  # noqa: E401  -- repository paths, see project_paths.py at the repository root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from project_paths import R2D, R4D  # noqa: E402,F401
import json, math, sys
import numpy as np
from fast_quadtree import TWO_PI, find_periodic_orbit, continue_orbit, step, wrap
fin = json.load(open(os.path.join(R2D, "islets_final.json")))
t2 = sorted([r for r in fin if r.get('family') == 'type II (period 2)'], key=lambda r: r['Ki'])
out = []
for r in t2:
    n = int(round(r['Kf'] / TWO_PI)); K2 = TWO_PI * n
    m = min(r['members'], key=lambda m: m['K'])           # a member detected before the pitchfork
    best = None
    for dk in (1e-3, 1e-4, 1e-5, 1e-6, 1e-7):
        K = K2 - dk
        h = min(1e-3, 0.02 / K)
        path = continue_orbit(m['x'], m['K'], 2, h, K)
        if not path: break
        res = find_periodic_orbit(*path[-1][1], K, 2)
        th, p = res[0]
        d = min(np.hypot(*wrap(np.array([th, p]) - np.array([math.pi/2, math.pi]))), np.hypot(*wrap(np.array([th, p]) - np.array([1.5*math.pi, math.pi]))))
        best = (dk, d, float(np.trace(res[1])))
    out.append(dict(Ki=r['Ki'], two_pi_n=K2, dK_below=best[0], dist_to_pi2_pi=best[1], trace_M2=best[2]))
    print(f"type II K_i={r['Ki']:.4f}: at K = 2 pi n - {best[0]:.0e}: distance of the central orbit from (pi/2, pi) or (3pi/2, pi) = {best[1]:.2e}, tr M^2 = {best[2]:.8f}")
d = json.load(open(os.path.join(R2D, "p4_exact_ends.json")))
d['type II central orbit at 2 pi n'] = dict(rows=out, max_dist=max(o['dist_to_pi2_pi'] for o in out), max_dK_below=max(o['dK_below'] for o in out),
                                           note='central member continued to 2 pi n - dK (smallest dK reached by the continuation); its point lies at (pi/2, pi) or (3pi/2, pi) and tr M^2 -> 2')
json.dump(d, open(os.path.join(R2D, "p4_exact_ends.json"), 'w'), indent=1)
print('max distance', max(o['dist_to_pi2_pi'] for o in out))
