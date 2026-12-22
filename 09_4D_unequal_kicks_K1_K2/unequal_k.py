"""
Coupled standard maps with different kick strengths K1 != K2:

    p1' = p1 + K1 sin t1 + eps sin(t1 - t2),   p2' = p2 + K2 sin t2 - eps sin(t1 - t2)

Subsystem 1 sits in accelerator mode n1 (K1 at relative position s of its stability window), subsystem 2 in
mode n2. There is no invariant diagonal, so every 4D islet is a coupled pair of 2D accelerator islands
(chains +-n1 x +-n2). Its hypervolume is measured with the same Monte Carlo leak test as before.
Question: does V4 factorize as V4 ~ K1^a K2^b with a = b = -2 (two independent 2D laws), for every coupling?

    python unequal_k.py run
    python unequal_k.py report
"""
import os, sys  # noqa: E401  -- repository paths, see project_paths.py at the repository root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from project_paths import R2D, R4D  # noqa: E402,F401
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

from islets4d import TWO_PI, wrap, island_boxes, box_area_2d
from fast_quadtree import find_periodic_orbit

OUT = R4D
WORKERS = int(os.environ.get("WORKERS", 18))
NS = (1, 2, 3, 4, 6, 8)
S_POS = 0.25
N_MC, T_STEPS = 100000, 10000


def K_of(n, s=S_POS):
    a, b = 2 * np.pi * n, np.sqrt((2 * np.pi * n) ** 2 + 16)
    return a + s * (b - a)


def step4(t1, p1, t2, p2, K1, K2, eps):
    c = eps * np.sin(t1 - t2)
    p1 = p1 + K1 * np.sin(t1) + c
    p2 = p2 + K2 * np.sin(t2) - c
    return t1 + p1, p1, t2 + p2, p2


def jac4(t1, t2, K1, K2, eps):
    """Jacobian of (t1, p1, t2, p2) -> next, unwrapped."""
    c = eps * np.cos(t1 - t2)
    a1, a2 = K1 * np.cos(t1) + c, K2 * np.cos(t2) + c
    # dp1' = dp1 + a1 dt1 - c dt2 ; dp2' = dp2 + a2 dt2 - c dt1 ; dt' = dt + dp'
    Jp = np.array([[a1, 1, -c, 0], [-c, 0, a2, 1]])          # rows: dp1', dp2' in (dt1, dp1, dt2, dp2)
    J = np.zeros((4, 4))
    J[1] = Jp[0]
    J[3] = Jp[1]
    J[0] = np.array([1, 0, 0, 0]) + J[1]
    J[2] = np.array([0, 0, 1, 0]) + J[3]
    return J


def fixed_point(x0, K1, K2, eps):
    """Period-1 orbit (on the torus) continued from x0 at eps = 0 to eps. Returns (x, elliptic) or None."""
    x = np.array(x0, dtype=float)
    for e in np.linspace(0, eps, max(2, int(np.ceil(eps / 0.01))) + 1)[1:] if eps > 0 else [0.0]:
        for _ in range(60):
            y = np.array(step4(*x, K1, K2, e))
            F = wrap(y - x)
            if np.abs(F).max() < 1e-12:
                break
            x = x + np.linalg.solve(jac4(x[0], x[2], K1, K2, e) - np.eye(4), -F)
        else:
            return None
    J = jac4(x[0], x[2], K1, K2, eps)
    return x % TWO_PI, bool(np.all(np.abs(np.abs(np.linalg.eigvals(J)) - 1) < 1e-6))


def leak_volume(c, w1, w2, K1, K2, eps, N=N_MC, T=T_STEPS, seed=0):
    """Fraction-of-box volume of points staying in the (fixed, period-1) box around c for T steps."""
    rng = np.random.default_rng(seed)
    u = rng.uniform(-1, 1, (N, 4))
    t1 = (c[0] + u[:, 0] * w1[0]) % TWO_PI
    p1 = (c[1] + u[:, 1] * w1[1]) % TWO_PI
    t2 = (c[2] + u[:, 2] * w2[0]) % TWO_PI
    p2 = (c[3] + u[:, 3] * w2[1]) % TWO_PI
    for _ in range(T):
        t1, p1, t2, p2 = step4(t1, p1, t2, p2, K1, K2, eps)
        t1, p1, t2, p2 = t1 % TWO_PI, p1 % TWO_PI, t2 % TWO_PI, p2 % TWO_PI
        keep = ((np.abs(wrap(t1 - c[0])) < w1[0]) & (np.abs(wrap(p1 - c[1])) < w1[1])
                & (np.abs(wrap(t2 - c[2])) < w2[0]) & (np.abs(wrap(p2 - c[3])) < w2[1]))
        if not keep.all():
            t1, p1, t2, p2 = t1[keep], p1[keep], t2[keep], p2[keep]
        if t1.size == 0:
            break
    f = t1.size / N
    box = 16 * w1[0] * w1[1] * w2[0] * w2[1]
    return box * f, box * np.sqrt(f * (1 - f) / N)


def chains(n, K):
    tb = np.pi - np.arcsin(2 * np.pi * n / K)
    out = []
    for seed in ([tb, 0.0], [TWO_PI - tb, 0.0]):
        r = find_periodic_orbit(*seed, K, 1)
        x = r[0]
        c, w, _ = island_boxes(x, K, 1)
        out.append((x, c[0], w[0], c, w))
    return out


def task(args):
    n1, n2, eps = args
    K1, K2 = K_of(n1), K_of(n2)
    ch1, ch2 = chains(n1, K1), chains(n2, K2)
    V, var, parts = 0.0, 0.0, []
    # mirror symmetry (t, p) -> (-t, -p) maps (+,+) <-> (-,-) and (+,-) <-> (-,+): measure two classes, x2
    for a, b in ((0, 0), (0, 1)):
        x0 = np.array([*ch1[a][1], *ch2[b][1]])
        res = fixed_point(x0, K1, K2, eps)
        if res is None:
            parts.append(dict(a=a, b=b, V=0.0, found=False))
            continue
        x, ell = res
        v, err = leak_volume(x, ch1[a][2], ch2[b][2], K1, K2, eps, seed=10 * a + b)
        parts.append(dict(a=a, b=b, V=float(v), err=float(err), elliptic=ell, found=True))
        V += 2 * v
        var += (2 * err) ** 2
    out = dict(n1=n1, n2=n2, K1=K1, K2=K2, eps=eps, V=V, err=float(np.sqrt(var)), parts=parts)
    if eps == 0:
        A1 = sum(box_area_2d(c_, w_, K1, 1, T=T_STEPS, n=500) for *_, c_, w_ in ch1)
        A2 = sum(box_area_2d(c_, w_, K2, 1, T=T_STEPS, n=500) for *_, c_, w_ in ch2)
        out["A1A2"] = float(A1 * A2)
    return out


def run():
    tasks = [(n1, n2, e) for n1 in NS for n2 in NS if n2 >= n1 for e in (0.0, 0.01, 0.1, 0.3)]
    res = []
    with ProcessPoolExecutor(WORKERS) as ex:
        futs = [ex.submit(task, t) for t in tasks]
        for k, f in enumerate(as_completed(futs), 1):
            res.append(f.result())
            print(f"    [unequal K] {k}/{len(tasks)}", flush=True)
    json.dump(res, open(os.path.join(OUT, "unequal_k.json"), "w"), indent=1)


def report():
    res = json.load(open(os.path.join(OUT, "unequal_k.json")))
    out = {}
    print("eps = 0 check (V4 = A1 * A2):")
    for r in res:
        if r["eps"] == 0:
            print(f"  n1={r['n1']} n2={r['n2']}: V4/(A1 A2) = {r['V'] / r['A1A2']:.4f}")
    for e in sorted({r["eps"] for r in res}):
        rr = [r for r in res if r["eps"] == e and r["V"] > 0]
        X = np.column_stack([np.ones(len(rr)), np.log10([r["K1"] for r in rr]), np.log10([r["K2"] for r in rr])])
        y = np.log10([r["V"] for r in rr])
        # fit only the n1 <= n2 half; by symmetry a = b, so fit log V = c + a (log K1 + log K2) and also free a, b
        coef, res_, *_ = np.linalg.lstsq(X, y, rcond=None)
        sym = np.polyfit(np.log10([r["K1"] * r["K2"] for r in rr]), y, 1)[0]
        resid = y - X @ coef
        out[str(e)] = dict(a=float(coef[1]), b=float(coef[2]), a_sym=float(sym),
                           rms_resid=float(np.sqrt(np.mean(resid ** 2))), n=len(rr))
        print(f"eps = {e}: log V4 = c + a log K1 + b log K2 -> a = {coef[1]:.3f}, b = {coef[2]:.3f}; "
              f"V4 ~ (K1 K2)^{sym:.3f}; rms residual {out[str(e)]['rms_resid']:.4f} dex  (n = {len(rr)})")
    base = {(r["n1"], r["n2"]): r["V"] for r in res if r["eps"] == 0}
    for e in (0.01, 0.1, 0.3):
        ratios = [r["V"] / base[(r["n1"], r["n2"])] for r in res if r["eps"] == e and base.get((r["n1"], r["n2"]))]
        same = [r["V"] / base[(r["n1"], r["n2"])] for r in res if r["eps"] == e and r["n1"] == r["n2"]]
        diff = [r["V"] / base[(r["n1"], r["n2"])] for r in res if r["eps"] == e and r["n1"] != r["n2"]]
        out[f"ratio_{e}"] = dict(all=[min(ratios), max(ratios)], equal_n=[min(same), max(same)],
                                 unequal_n=[min(diff), max(diff)])
        print(f"V4(eps={e})/V4(0): all {min(ratios):.3f}-{max(ratios):.3f}; n1 = n2: {min(same):.3f}-{max(same):.3f}; "
              f"n1 != n2: {min(diff):.3f}-{max(diff):.3f}")
    json.dump(out, open(os.path.join(OUT, "unequal_k_report.json"), "w"), indent=1)


if __name__ == "__main__":
    {"run": run, "report": report}[sys.argv[1]]()
