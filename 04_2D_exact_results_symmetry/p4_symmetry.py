"""
Phase 4 (pre-submission), item S: symmetry of the census islets under ALL reversing involutions of the standard map.

Why: the census flag `symmetric` (islet_census.on_symmetry_line) tests only the fixed lines of the two classical
reversing involutions
    I_a(theta, p) = (-theta, p + K sin theta)      Fix: theta = 0, theta = pi
    I_b(theta, p) = (p - theta, p)                 Fix: p = 2 theta (mod 2 pi)        (M = I_b o I_a)
The map also commutes with S(theta, p) = (-theta, -p), so S o I_a and S o I_b are reversing involutions as well:
    S o I_a(theta, p) = (theta, -p - K sin theta)  Fix: 2 p = -K sin theta (mod 2 pi)
    S o I_b(theta, p) = (theta - p, -p)            Fix: p = 0 (mod 2 pi)
An orbit with a point on the fixed set of a reversing involution R is R-symmetric (R maps it onto itself). This script
(1) checks the algebra numerically (R^2 = id, R M R = M^-1, S M = M S) at several K, and (2) re-tests every orbit
point of every chain of every census islet (and of the type I / II copies continued to K = 100 and K = 500) against
all four line families, with the census tolerance 1e-6 on the residual of the line equation, and records the
smallest residuals so that the classification can be seen to be far from the tolerance.

    python p4_symmetry.py            # -> results/standard_map_2D/p4_symmetry.json
"""
import os, sys  # noqa: E401  -- repository paths, see project_paths.py at the repository root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from project_paths import R2D, R4D  # noqa: E402,F401
import json
import os

import numpy as np

from fast_quadtree import TWO_PI, step, wrap

OUT = R2D
TOL = 1e-6
LINES = ("Ia: theta = 0, pi", "Ib: p = 2 theta", "SIa: 2p = -K sin theta", "SIb: p = 0")


def residuals(th, p, K):
    """Residuals of the four line equations at one point (0 on the line)."""
    return (min(abs(wrap(th)), abs(wrap(th - np.pi))), abs(wrap(p - 2 * th)), abs(wrap(2 * p + K * np.sin(th))),
            abs(wrap(p)))


def chain_residuals(x, K, q):
    """Smallest residual of each line family over the q points of the orbit through x."""
    th, p = float(x[0]), float(x[1])
    best = [np.inf] * 4
    for _ in range(q):
        best = [min(b, r) for b, r in zip(best, residuals(th, p, K))]
        th, p = step(th, p, K)
    return best


def algebra_check():
    rng = np.random.default_rng(1)

    def M(x, K):
        th, p = x
        p = p + K * np.sin(th)
        return np.array([th + p, p]) % TWO_PI

    def Minv(x, K):
        th, p = x
        th0 = th - p
        return np.array([th0, p - K * np.sin(th0)]) % TWO_PI

    S = lambda x, K: np.array([-x[0], -x[1]]) % TWO_PI                      # noqa: E731
    Ia = lambda x, K: np.array([-x[0], x[1] + K * np.sin(x[0])]) % TWO_PI    # noqa: E731
    Ib = lambda x, K: np.array([x[1] - x[0], x[1]]) % TWO_PI                 # noqa: E731
    revs = {"Ia": Ia, "Ib": Ib, "SIa": lambda x, K: S(Ia(x, K), K), "SIb": lambda x, K: S(Ib(x, K), K)}
    out = {}
    for name, R in revs.items():
        e_inv = e_rev = 0.0
        for K in (7.3, 13.7, 25.2, 97.4, 480.0):
            for _ in range(400):
                x = rng.uniform(0, TWO_PI, 2)
                e_inv = max(e_inv, float(np.abs(wrap(R(R(x, K), K) - x)).max()))
                e_rev = max(e_rev, float(np.abs(wrap(R(M(R(x, K), K), K) - Minv(x, K))).max()))
        out[name] = dict(involution_err=e_inv, reversing_err=e_rev)
    e_com = 0.0
    for K in (7.3, 13.7, 25.2, 97.4, 480.0):
        for _ in range(400):
            x = rng.uniform(0, TWO_PI, 2)
            e_com = max(e_com, float(np.abs(wrap(S(M(x, K), K) - M(S(x, K), K))).max()))
    out["S commutes with M"] = dict(err=e_com)
    # the fixed sets: R(x) = x exactly on the stated lines (checked on random points of each line)
    fx = {}
    for K in (13.7, 97.4):
        th = rng.uniform(0, TWO_PI, 200)
        pts = {"Ia": [(t, rng.uniform(0, TWO_PI)) for t in (0.0, np.pi) for _ in range(50)],
               "Ib": [(t, 2 * t) for t in th],
               "SIa": [(t, -K * np.sin(t) / 2 + k * np.pi) for t in th[:100] for k in (0, 1)],
               "SIb": [(t, 0.0) for t in th]}
        for name, P in pts.items():
            fx[name] = max(fx.get(name, 0.0), max(float(np.abs(wrap(revs[name](np.array(x), K) - np.array(x))).max())
                                                   for x in P))
    out["fixed-set check (max |R x - x| on the stated lines)"] = fx
    return out


def classify(r, label):
    res = [chain_residuals(m["x"], m["K"], r["q"]) for m in r["members"]]
    best = [float(min(c[i] for c in res)) for i in range(4)]
    hit = [bool(b < TOL) for b in best]
    return dict(q=r["q"], Ki=r["Ki"], Kf=r["Kf"], family=label, n_chains=len(r["members"]),
                census_symmetric=r.get("symmetric"), on_paper_lines=r.get("on_paper_lines"),
                min_residual=dict(zip(LINES, best)), on_line=dict(zip(LINES, hit)), symmetric_any=bool(any(hit)))


def main():
    alg = algebra_check()
    for k, v in alg.items():
        print(f"  {k}: {v}")
    fin = json.load(open(os.path.join(OUT, "islets_final.json")))
    ext = json.load(open(os.path.join(OUT, "islets_ext500.json")))
    census = [r for r in fin if not r.get("extended")]
    rows = [classify(r, r.get("family") or "other") for r in sorted(census, key=lambda r: r["Ki"])]
    # every census flag must be reproduced by the Ia / Ib part of the test
    for r, c in zip(sorted(census, key=lambda r: r["Ki"]), rows):
        assert (c["on_line"][LINES[0]] or c["on_line"][LINES[1]]) == bool(r["symmetric"]), (r["q"], r["Ki"])
    cont = [classify(r, r["family"]) for r in sorted([r for r in fin if r.get("extended")], key=lambda r: r["Ki"])]
    cont500 = [classify(r, r["family"]) for r in sorted(ext, key=lambda r: r["Ki"])]

    def summary(rs):
        s = dict(n=len(rs), asymmetric=int(sum(not c["symmetric_any"] for c in rs)),
                 on_scanned_lines=int(sum(bool(c["on_paper_lines"]) for c in rs)))
        for L in LINES:
            s["on " + L] = sum(c["on_line"][L] for c in rs)
        off = [c for c in rs if not c["on_paper_lines"]]
        s["off the scanned lines"] = len(off)
        s["off the scanned lines, on Ia lines"] = sum(c["on_line"][LINES[0]] for c in off)
        s["off the scanned lines and off Ia/Ib lines (census 'asymmetric')"] = sum(
            not (c["on_line"][LINES[0]] or c["on_line"][LINES[1]]) for c in off)
        s["census 'asymmetric', on SIa or SIb lines"] = sum(
            (not (c["on_line"][LINES[0]] or c["on_line"][LINES[1]])) and (c["on_line"][LINES[2]] or c["on_line"][LINES[3]])
            for c in rs)
        hits = [c["min_residual"][L] for c in rs for L in LINES if c["on_line"][L]]
        miss = [c["min_residual"][L] for c in rs for L in LINES if not c["on_line"][L]]
        s["largest residual of a hit"] = max(hits) if hits else None
        s["smallest residual of a miss"] = min(miss) if miss else None
        return s

    fams = sorted({c["family"] for c in rows})
    out = dict(tolerance=TOL, lines=LINES, algebra=alg,
               census=dict(all=summary(rows), by_family={f: summary([c for c in rows if c["family"] == f]) for f in fams},
                           by_period={q: summary([c for c in rows if c["q"] == q]) for q in sorted({c["q"] for c in rows})}),
               continued_to_100=summary(cont), continued_to_500=summary(cont500), islets=rows)
    json.dump(out, open(os.path.join(OUT, "p4_symmetry.json"), "w"), indent=1)
    print("census:", json.dumps(out["census"]["all"], indent=1))
    for f in fams:
        print(f"  {f}: {out['census']['by_family'][f]}")
    print("type I / II copies continued to K = 100:", out["continued_to_100"])
    print("type I / II copies continued to K = 500:", out["continued_to_500"])


if __name__ == "__main__":
    main()
