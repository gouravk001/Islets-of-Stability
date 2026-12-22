"""
Review item: resonances inside the 4D linear-stability window of synchronized islets (Froeschle map).

    python resonance_analysis.py rotation     # rotation numbers of the two monodromy blocks along every 4D window,
                                              # low-order resonance crossings, 1:1 detuning   -> resonance_rotation.json
    python resonance_analysis.py check_rotation   # independent checks of the rotation part (prints PASS/FAIL)

Definitions. The synchronized orbit of period q has two 2x2 symplectic monodromy blocks (Proposition 2): the
symmetric block (2D standard map) and the antisymmetric block (a_t -> a_t + 2 eps). Where a block is elliptic,
tr = 2 cos(2 pi nu), and nu = arccos(tr/2) / (2 pi) in (0, 1/2) is its rotation number per period q (turns per
application of M^q). Both blocks rotate in the same sense (they coincide at eps = 0, and the sense of an elliptic
2x2 symplectic matrix, sign(M_12), cannot change while it stays elliptic), so a resonance of the central orbit is
m_s nu_s + m_a nu_a = k with integers (m_s, m_a, k), order |m_s| + |m_a|.
"""
import os, sys  # noqa: E401  -- repository paths, see project_paths.py at the repository root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from project_paths import R2D, R4D  # noqa: E402,F401
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from islets4d import TWO_PI, orbit_path, block_traces  # noqa: E402
from phase3_census import islets  # noqa: E402

OUT = R4D
WORKERS = int(os.environ.get("WORKERS", 18))
EPS = 0.01          # coupling of the census (all stored V4 values)
EPS_HI = 0.1        # larger coupling, where the resonances of the two blocks separate in K
MAX_ORDER = 6


def nu_of(tr):
    tr = np.asarray(tr, dtype=float)
    out = np.full(tr.shape, np.nan)
    ok = np.abs(tr) < 2
    out[ok] = np.arccos(tr[ok] / 2) / TWO_PI
    return out


def resonance_list(max_order=MAX_ORDER):
    """(m_s, m_a, k) with m_s >= 0 (a global sign flip gives the same condition), order 1..max_order, gcd 1, and k
    in the range reachable with nu_s, nu_a in [0, 1/2]. Pure-difference conditions m (nu_s - nu_a) = 0 are excluded
    here: they are never crossed (nu_s - nu_a = O(eps) keeps one sign) and are treated as the 1:1 detuning."""
    out = []
    for ms in range(0, max_order + 1):
        for ma in range(-max_order, max_order + 1):
            if ms == 0 and ma <= 0:
                continue
            if ms + abs(ma) == 0 or ms + abs(ma) > max_order:
                continue
            if ms == -ma:            # m (nu_s - nu_a) = k: only k = 0 is reachable, never crossed (see above)
                continue
            lo = 0.5 * (min(ms, 0) + min(ma, 0))
            hi = 0.5 * (max(ms, 0) + max(ma, 0))
            for k in range(int(math.floor(lo)), int(math.ceil(hi)) + 1):
                if math.gcd(math.gcd(ms, abs(ma)), abs(k)) != 1:
                    continue
                if lo < k < hi:
                    out.append((ms, ma, k))
    return out


def crossings(X, g):
    """Positions (in X) where g changes sign between consecutive finite samples (linear interpolation)."""
    out = []
    ok = np.isfinite(g)
    for j in range(len(g) - 1):
        if ok[j] and ok[j + 1] and g[j] * g[j + 1] < 0:
            out.append(float(X[j] - g[j] * (X[j + 1] - X[j]) / (g[j + 1] - g[j])))
    return out


def rotation_task(i):
    isl = islets()[i]
    cen = {(r["family"], r["label"]): r for r in json.load(open(os.path.join(OUT, "census.json")))["islets"]}
    rec = cen[(isl["family"], isl["label"])]
    # repository version: the census peak at the time of this run, i.e. before the re-measurement of 28 Nov
    # (K_peak_v1; differs from K_peak for four islets, see 06_4D_islets_windows_census/README.md)
    Kpk = rec.get("K_peak_v1", rec["K_peak"])
    w = rec["window"]
    t0 = time.time()
    path = orbit_path(isl["member"], isl["q"])
    rows = []
    for K, x, _ in path:
        if w["Ki"] - 1e-12 <= K <= w["Kf"] + 1e-12:
            ts, ta = block_traces(x, K, isl["q"], EPS)
            _, ta_hi = block_traces(x, K, isl["q"], EPS_HI)
            rows.append((K, ts, ta, ta_hi))
    rows = np.array(rows)
    K, ts, ta, ta_hi = rows.T
    Ki = w["Ki"]
    X = (K - Ki) * Ki
    nus, nua, nua_hi = nu_of(ts), nu_of(ta), nu_of(ta_hi)
    res = {}
    for ms, ma, k in resonance_list():
        g = ms * nus + ma * nua - k
        c = crossings(X, g)
        if c:
            res[f"{ms},{ma},{k}"] = c
    res_hi = {}
    for ms, ma, k in resonance_list():
        g = ms * nus + ma * nua_hi - k
        c = crossings(X, g)
        if c:
            res_hi[f"{ms},{ma},{k}"] = c
    dnu = nus - nua
    # interior regions where a block is not elliptic (|tr| >= 2), as fractions of the window and X intervals
    bad = ~(np.abs(ts) < 2) | ~(np.abs(ta) < 2)
    gaps = []
    j = 0
    while j < len(bad):
        if bad[j]:
            j0 = j
            while j < len(bad) and bad[j]:
                j += 1
            gaps.append([float(X[j0]), float(X[j - 1]), "sym" if (~(np.abs(ts[j0:j]) < 2)).any() else "anti"])
        else:
            j += 1
    sub = np.unique(np.linspace(0, len(K) - 1, min(len(K), 1500)).astype(int))
    out = dict(i=i, family=isl["family"], label=isl["label"], q=isl["q"], Ki=Ki, Kf=w["Kf"],
               K_peak=Kpk, X_peak=(Kpk - Ki) * Ki, n_path=len(K),
               crossings=res, crossings_eps_hi=res_hi, gaps=gaps,
               dnu_min=float(np.nanmin(dnu)), dnu_max=float(np.nanmax(dnu)),
               nu_s_peak=float(np.interp(Kpk, K, nus)), nu_a_peak=float(np.interp(Kpk, K, nua)),
               curve=dict(K=K[sub].tolist(), X=X[sub].tolist(), tr_s=ts[sub].tolist(), tr_a=ta[sub].tolist(),
                          tr_a_hi=ta_hi[sub].tolist()),
               seconds=time.time() - t0)
    if isl["family"] == "accelerator":
        n = int(isl["label"][2:])
        keff = np.sqrt(np.maximum(K ** 2 - (TWO_PI * n) ** 2, 0))
        out["accel_check"] = dict(max_err_tr_s=float(np.max(np.abs(ts - (2 - keff)))),
                                  max_err_tr_a=float(np.max(np.abs(ta - (2 - keff + 2 * EPS)))),
                                  max_err_tr_a_hi=float(np.max(np.abs(ta_hi - (2 - keff + 2 * EPS_HI)))))
    return out


def rotation():
    n = len(islets())
    with ProcessPoolExecutor(WORKERS) as ex:
        res = list(ex.map(rotation_task, range(n)))
    json.dump(dict(eps=EPS, eps_hi=EPS_HI, max_order=MAX_ORDER, islets=res),
              open(os.path.join(OUT, "resonance_rotation.json"), "w"))
    print(f"wrote resonance_rotation.json ({len(res)} islets)")


def check_rotation():
    """Independent checks: (1) accelerator traces equal the closed form 2 - K_eff (+ 2 eps) of Proposition 3;
    (2) a direct 4x4 monodromy of the Froeschle map at the synchronized orbit has the eigenvalue phases of the two
    blocks; (3) every path point lies inside the stored 4D window."""
    from coupled_map_4d import _tangent_step
    from fast_quadtree import step
    d = json.load(open(os.path.join(OUT, "resonance_rotation.json")))
    ok = True
    errs = [r["accel_check"] for r in d["islets"] if "accel_check" in r]
    m = max(max(e.values()) for e in errs)
    print(f"(1) accelerator closed form: max |trace error| = {m:.2e}  {'PASS' if m < 1e-9 else 'FAIL'}")
    ok &= m < 1e-9
    # (2) 4x4 monodromy from the tangent map of the full coupled map, at a few points of a few islets
    worst = 0.0
    isl_all = islets()
    for r in d["islets"][::5]:
        isl = isl_all[r["i"]]
        path = orbit_path(isl["member"], isl["q"])
        Ks = np.array([p[0] for p in path])
        for K in np.linspace(r["Ki"], r["Kf"], 5)[1:-1]:
            j = int(np.argmin(np.abs(Ks - K)))
            K, x = path[j][0], path[j][1]
            th, p = x
            M = np.eye(4)              # columns: tangent vectors in (dt1, dp1, dt2, dp2)
            for _ in range(isl["q"]):
                cols = []
                for c in range(4):
                    v = M[:, c]
                    dp1, dt1, dp2, dt2 = _tangent_step(th, th, v[1], v[0], v[3], v[2], K, d["eps"])
                    cols.append([dt1, dp1, dt2, dp2])
                M = np.array(cols).T
                th, p = step(th, p, K)
            ev = np.linalg.eigvals(M)
            ph = np.sort(np.abs(np.angle(ev[np.abs(np.abs(ev) - 1) < 1e-8])) / TWO_PI)
            ts, ta = block_traces(x, K, isl["q"], d["eps"])
            want = np.sort(np.concatenate([nu_of([ts, ta])] * 2))
            if len(ph) == 4 and np.all(np.isfinite(want)):
                worst = max(worst, float(np.max(np.abs(ph - want))))
    print(f"(2) 4x4 monodromy eigenphases vs block rotation numbers: max diff = {worst:.2e}  "
          f"{'PASS' if worst < 1e-9 else 'FAIL'}")
    ok &= worst < 1e-9
    # (3) window consistency
    bad = 0
    for r in d["islets"]:
        K = np.array(r["curve"]["K"])
        tr = np.array(r["curve"]["tr_s"])
        bad += int(K.min() < r["Ki"] - 1e-9 or K.max() > r["Kf"] + 1e-9)
    print(f"(3) path points inside stored windows: {len(d['islets']) - bad}/{len(d['islets'])}  "
          f"{'PASS' if bad == 0 else 'FAIL'}")
    ok &= bad == 0
    print("ALL PASS" if ok else "SOME CHECKS FAILED")


# ---------------------------------------------------------------- R(K) = V4(eps) / V4(0) along the window
def _setup(i, K):
    """Exactly the construction of phase3_census.volume_at: orbit, boxes, other islands' points."""
    from phase3_census import islet_others
    from islets4d import orbit_at, island_boxes
    isl = islets()[i]
    path = orbit_path(isl["member"], isl["q"])
    x = orbit_at(path, K, isl["q"])
    if x is None:
        return isl, path, None
    b = island_boxes(x, K, isl["q"])
    if b is None:
        return isl, path, None
    c, w, _ = b
    return isl, path, (c, w, islet_others(isl, K, c))


def ref_task(args):
    """Exact eps = 0 reference of the synchronized hypervolume at K (Proposition 1): q * a^2, with a the 2D box
    area (same boxes, same island assignment, same T) on an n x n grid -- the construction of checks.json."""
    from islets4d import box_area_2d
    i, K, n = args
    t0 = time.time()
    isl, _, s = _setup(i, K)
    if s is None:
        return dict(i=i, K=K, qa2=None, seconds=time.time() - t0)
    c, w, oth = s
    a = box_area_2d(c, w, K, isl["q"], T=10000, n=n, others=oth)
    return dict(i=i, K=K, qa2=float(isl["q"] * a ** 2), a=float(a), seconds=time.time() - t0)


def vol_task(args):
    """V4 at (K, eps) with the census settings (N = 1e5, T = 1e4, seed 0) -- phase3_census.volume_at."""
    from phase3_census import volume_at
    i, K, eps, T = args
    t0 = time.time()
    isl = islets()[i]
    path = orbit_path(isl["member"], isl["q"])
    r = volume_at(isl, path, K, eps, T=T)
    return dict(i=i, K=K, eps=eps, T=T, **r, seconds=time.time() - t0)


def reproduce():
    """Re-measure stored census values (eps = 0.01) at a few K: must agree exactly (same seed and code); also times
    the eps = 0 reference."""
    cen = json.load(open(os.path.join(OUT, "census.json")))["islets"]
    isl = islets()
    pick = []
    for fam in ("accelerator", "type II", "type I"):
        js = [j for j, s in enumerate(isl) if s["family"] == fam]
        for j in (js[1], js[len(js) // 2]):
            rec = [r for r in cen if (r["family"], r["label"]) == (isl[j]["family"], isl[j]["label"])][0]
            curve = rec["curve"][1:-1]
            for k in (curve[len(curve) // 3][0], rec["K_peak"]):
                pick.append((j, float(k), [v for kk, v in curve if kk == k][0]))
    with ProcessPoolExecutor(WORKERS) as ex:
        vols = list(ex.map(vol_task, [(j, k, EPS, 10000) for j, k, _ in pick]))
        refs = list(ex.map(ref_task, [(j, k, 600) for j, k, _ in pick]))
    worst = 0.0
    for (j, k, v_st), v, r in zip(pick, vols, refs):
        rel = abs(v["V"] - v_st) / v_st
        worst = max(worst, rel)
        print(f"  {isl[j]['family']:11s} {isl[j]['label']:10s} K={k:.6f}: stored V4 {v_st:.6e}, re-measured "
              f"{v['V']:.6e} (rel. diff {rel:.1e}; {v['seconds']:.0f} s); q a^2 = {r['qa2']:.6e} -> R = "
              f"{v_st / r['qa2']:.4f} +- {v['err'] / r['qa2']:.4f} ({r['seconds']:.0f} s)")
    print(f"max relative difference stored vs re-measured: {worst:.1e}  {'PASS' if worst < 1e-12 else 'FAIL'}")


RATIO_ISLETS = {"accelerator": ("n=1", "n=2", "n=4", "n=8", "n=12"),
                "type II": ("K_i=11.89", "K_i=24.81", "K_i=50.11", "K_i=94.16"),
                "type I": ("K_i=9.21", "K_i=21.90", "K_i=53.37", "K_i=97.37")}
RATIO_FILE = os.path.join(OUT, "resonance_ratio.jsonl")


def ratio_task(args):
    """At one K: the exact eps = 0 reference q a^2 and V4 at eps = 0.01 and 0.1, all with the same orbit, boxes and
    island assignment (current code, census settings N = 1e5, T = 1e4, seed 0)."""
    from islets4d import box_area_2d
    i, K, v_stored = args
    t0 = time.time()
    isl, _, s = _setup(i, K)
    out = dict(i=i, family=isl["family"], label=isl["label"], q=isl["q"], K=K, V_stored=v_stored)
    if s is None:
        out.update(ok=False)
        return out
    c, w, oth = s
    a = box_area_2d(c, w, K, isl["q"], T=10000, n=600, others=oth)
    out.update(ok=True, qa2=float(isl["q"] * a ** 2), half_widths=w.tolist())
    for eps in (EPS, EPS_HI):
        r = escape_volume_4d(c, w, K, isl["q"], eps, N=100000, T=10000, seed=0, others=oth)
        out[f"V_{eps}"] = float(r["V"])
        out[f"err_{eps}"] = float(r["err"])
        out[f"edge_{eps}"] = float(r["edge"])
    out["seconds"] = time.time() - t0
    return out


def ratio():
    from concurrent.futures import as_completed
    cen = {(r["family"], r["label"]): r for r in json.load(open(os.path.join(OUT, "census.json")))["islets"]}
    isl = islets()
    done = set()
    if os.path.exists(RATIO_FILE):
        for line in open(RATIO_FILE):
            r = json.loads(line)
            done.add((r["i"], round(r["K"], 12)))
    tasks = []
    for j, s in enumerate(isl):
        if s["label"] not in RATIO_ISLETS.get(s["family"], ()):
            continue
        for K, v in cen[(s["family"], s["label"])]["curve"][1:-1]:
            if (j, round(K, 12)) not in done:
                tasks.append((j, float(K), float(v)))
    tasks.sort(key=lambda t: -isl[t[0]]["q"])
    print(f"{len(tasks)} points to measure ({len(done)} already done)", flush=True)
    with ProcessPoolExecutor(WORKERS) as ex, open(RATIO_FILE, "a") as f:
        futs = [ex.submit(ratio_task, t) for t in tasks]
        for n, fu in enumerate(as_completed(futs), 1):
            f.write(json.dumps(fu.result()) + "\n")
            f.flush()
            if n % 25 == 0 or n == len(tasks):
                print(f"  {n}/{len(tasks)}", flush=True)


from islets4d import escape_volume_4d, _inside, _Centroid, wrap  # noqa: E402


def check_gaps():
    """Sign and extent of the interior non-elliptic parts of the eps = 0.01 windows of types I and II (full
    continuation path): is the antisymmetric trace above +2 or below -2 there?"""
    cen = {(r["family"], r["label"]): r for r in json.load(open(os.path.join(OUT, "census.json")))["islets"]}
    for isl in islets():
        if isl["family"] not in ("type II", "type I"):
            continue
        w = cen[(isl["family"], isl["label"])]["window"]
        path = [p for p in orbit_path(isl["member"], isl["q"]) if w["Ki"] <= p[0] <= w["Kf"]]
        K = np.array([p[0] for p in path])
        tr = np.array([block_traces(p[1], p[0], isl["q"], EPS) for p in path])
        ts, ta = tr[:, 0], tr[:, 1]
        above, below = ta >= 2, ta <= -2
        dK = np.gradient(K)
        X = (K - w["Ki"]) * w["Ki"]
        xa = f"X {X[above].min():.3f}-{X[above].max():.3f}" if above.any() else "none"
        print(f"{isl['family']:8s} {isl['label']:10s} tr_a in [{ta.min():+.5f}, {ta.max():+.5f}], tr_s in "
              f"[{ts.min():+.5f}, {ts.max():+.5f}]; tr_a >= 2 over {100 * dK[above].sum() / (w['Kf'] - w['Ki']):.2f}% "
              f"({xa}); tr_a <= -2 over {100 * dK[below].sum() / (w['Kf'] - w['Ki']):.2f}%; stored gap "
              f"{100 * w['gap']:.2f}%")


# ---------------------------------------------------------------- exchange test (1:1 resonance between subsystems)
EX_ISLETS = (("accelerator", "n=2"), ("accelerator", "n=8"), ("type II", "K_i=24.81"), ("type II", "K_i=50.11"),
             ("type I", "K_i=21.90"))
EX_EPS = (0.001, 0.003, 0.01, 0.03, 0.1, 0.3)
EX_FILE = os.path.join(OUT, "resonance_exchange.json")


def survive_2d(th, p, c, w, K, q, T, others):
    """Box-sequence test of the 2D standard map for given initial points: the loop of islets4d.box_area_2d, which
    applies it to a grid. Returns a boolean array (stayed in the boxes for T steps and, with `others`, assigned to
    this island by the centroid rule)."""
    n = th.size
    idx = np.arange(n)
    use = others is not None and len(others) > 0
    acc = _Centroid(c[0], th, p) if use else None
    for s in range(1, T + 1):
        p = (p + K * np.sin(th)) % TWO_PI
        th = (th + p) % TWO_PI
        k = s % q
        keep = _inside(th, p, c[k], w[k])
        if not keep.all():
            idx, th, p = idx[keep], th[keep], p[keep]
            if use:
                acc.keep(keep)
        if use and k == 0:
            acc.add(th, p)
        if idx.size == 0:
            break
    ok = np.zeros(n, dtype=bool)
    if idx.size:
        ok[idx[acc.assigned(others, w[0]) if use else np.ones(idx.size, dtype=bool)]] = True
    return ok


def escape_steps_4d(t1, p1, t2, p2, c, w, K, q, eps, T, others):
    """The loop of islets4d.escape_volume_4d for given initial points, recording for every point the step at which
    it left the box sequence (T + 1 if it stayed) and whether a survivor is assigned to this island combination."""
    n = t1.size
    idx = np.arange(n)
    esc = np.full(n, T + 1, dtype=np.int64)
    use = others is not None and len(others) > 0
    if use:
        a1, a2 = _Centroid(c[0], t1, p1), _Centroid(c[0], t2, p2)
    for s in range(1, T + 1):
        cp = eps * np.sin(t1 - t2)
        p1 = (p1 + K * np.sin(t1) + cp) % TWO_PI
        p2 = (p2 + K * np.sin(t2) - cp) % TWO_PI
        t1 = (t1 + p1) % TWO_PI
        t2 = (t2 + p2) % TWO_PI
        k = s % q
        keep = _inside(t1, p1, c[k], w[k]) & _inside(t2, p2, c[k], w[k])
        if not keep.all():
            esc[idx[~keep]] = s
            idx, t1, p1, t2, p2 = idx[keep], t1[keep], p1[keep], t2[keep], p2[keep]
            if use:
                a1.keep(keep)
                a2.keep(keep)
        if use and k == 0:
            a1.add(t1, p1)
            a2.add(t2, p2)
        if idx.size == 0:
            break
    assigned = np.zeros(n, dtype=bool)
    if idx.size:
        assigned[idx[a1.assigned(others, w[0]) & a2.assigned(others, w[0]) if use else np.ones(idx.size, bool)]] = True
    return esc, assigned


def curve_area(th, p, c0, w0, K, q, n_it=1024, batch=4000):
    """Area enclosed by the invariant curve through each 2D point (iterates of M^q around the island centre c0),
    from the polar-sorted shoelace formula (exact for curves star-shaped about c0), and the mean of the scaled
    squared radius rho^2 = (dtheta/w_th)^2 + (dp/w_p)^2 along the orbit (a second, independent proxy of the action)."""
    area = np.empty(th.size)
    rho2 = np.empty(th.size)
    for b in range(0, th.size, batch):
        x, y = th[b:b + batch].copy(), p[b:b + batch].copy()
        X = np.empty((n_it, x.size))
        Y = np.empty((n_it, x.size))
        for k in range(n_it):
            X[k], Y[k] = wrap(x - c0[0]), wrap(y - c0[1])
            for _ in range(q):
                y = (y + K * np.sin(x)) % TWO_PI
                x = (x + y) % TWO_PI
        order = np.argsort(np.arctan2(Y / w0[1], X / w0[0]), axis=0)
        Xs, Ys = np.take_along_axis(X, order, 0), np.take_along_axis(Y, order, 0)
        area[b:b + batch] = 0.5 * np.abs(np.sum(Xs * np.roll(Ys, -1, 0) - np.roll(Xs, -1, 0) * Ys, axis=0))
        rho2[b:b + batch] = np.mean((X / w0[0]) ** 2 + (Y / w0[1]) ** 2, axis=0)
    return area, rho2


def exchange_task(args):
    """For one islet at its census peak: N points uniform in box_0 x box_0 (same draw as escape_volume_4d with this
    seed); eps = 0 regularity of each subsystem (2D test); the action proxies of both subsystems of every point
    that is regular at eps = 0; escape steps at every eps of EX_EPS (same points)."""
    fam, lab, N, T, seed = args
    t0 = time.time()
    isl_all = islets()
    i = [j for j, s in enumerate(isl_all) if (s["family"], s["label"]) == (fam, lab)][0]
    rec = [r for r in json.load(open(os.path.join(OUT, "census.json")))["islets"]
           if (r["family"], r["label"]) == (fam, lab)][0]
    # repository version: the census peak at the time of this run, i.e. before the re-measurement of 28 Nov
    # (K_peak_v1; differs from K_peak for four islets, see 06_4D_islets_windows_census/README.md)
    K = rec.get("K_peak_v1", rec["K_peak"])
    isl, _, (c, w, oth) = _setup(i, K)
    q = isl["q"]
    rng = np.random.default_rng(seed)
    u = rng.uniform(-1, 1, (N, 4))
    c0, w0 = c[0], w[0]
    t1 = (c0[0] + u[:, 0] * w0[0]) % TWO_PI
    p1 = (c0[1] + u[:, 1] * w0[1]) % TWO_PI
    t2 = (c0[0] + u[:, 2] * w0[0]) % TWO_PI
    p2 = (c0[1] + u[:, 3] * w0[1]) % TWO_PI
    r1 = survive_2d(t1, p1, c, w, K, q, T, oth)
    r2 = survive_2d(t2, p2, c, w, K, q, T, oth)
    reg0 = r1 & r2
    a_island = r1.mean() * 4 * w0[0] * w0[1]       # Monte Carlo 2D island area in box 0 (with assignment)
    esc0, ass0 = escape_steps_4d(t1, p1, t2, p2, c, w, K, q, 0.0, T, oth)
    surv0 = (esc0 > T) & ass0
    sel = np.nonzero(reg0)[0]
    A1, R1 = curve_area(t1[sel], p1[sel], c0, w0, K, q)
    A2, R2 = curve_area(t2[sel], p2[sel], c0, w0, K, q)
    out = dict(family=fam, label=lab, q=q, K=K, X=(K - rec["Ki"]) * rec["Ki"], N=N, T=T, seed=seed,
               half_widths=w.tolist(), a_island=float(a_island), n_reg1=int(r1.sum()), n_reg2=int(r2.sum()),
               n_reg0=int(reg0.sum()), n_surv_eps0_4d=int(surv0.sum()),
               product_check=bool(np.array_equal(surv0, reg0)),
               A1=A1.tolist(), A2=A2.tolist(), rho1=R1.tolist(), rho2=R2.tolist(), esc={})
    for eps in EX_EPS:
        esc, ass = escape_steps_4d(t1, p1, t2, p2, c, w, K, q, eps, T, oth)
        surv = (esc > T) & ass
        out["esc"][str(eps)] = np.where(surv[sel], T + 1, np.minimum(esc[sel], T)).tolist()
        out[f"n_surv_{eps}"] = int(surv.sum())
        out[f"n_surv_{eps}_from_reg0"] = int(surv[sel].sum())
    out["seconds"] = time.time() - t0
    return out


def exchange_validate():
    """(V1) escape_steps_4d reproduces escape_volume_4d exactly (same points, eps = 0.01); (V2) at eps = 0 the
    4D survivors are exactly the points regular in both 2D projections (product structure, Prop. 1)."""
    isl_all = islets()
    ok = True
    for fam, lab in (("accelerator", "n=4"), ("type II", "K_i=24.81"), ("type I", "K_i=21.90")):
        i = [j for j, s in enumerate(isl_all) if (s["family"], s["label"]) == (fam, lab)][0]
        rec = [r for r in json.load(open(os.path.join(OUT, "census.json")))["islets"]
               if (r["family"], r["label"]) == (fam, lab)][0]
        K = rec["K_peak"]
        isl, _, (c, w, oth) = _setup(i, K)
        q, N, T = isl["q"], 20000, 3000
        ref = escape_volume_4d(c, w, K, q, 0.01, N=N, T=T, seed=5, others=oth)
        rng = np.random.default_rng(5)
        u = rng.uniform(-1, 1, (N, 4))
        t1 = (c[0][0] + u[:, 0] * w[0][0]) % TWO_PI
        p1 = (c[0][1] + u[:, 1] * w[0][1]) % TWO_PI
        t2 = (c[0][0] + u[:, 2] * w[0][0]) % TWO_PI
        p2 = (c[0][1] + u[:, 3] * w[0][1]) % TWO_PI
        esc, ass = escape_steps_4d(t1, p1, t2, p2, c, w, K, q, 0.01, T, oth)
        n_mine = int(((esc > T) & ass).sum())
        v1 = n_mine == round(ref["frac"] * N)
        esc0, ass0 = escape_steps_4d(t1, p1, t2, p2, c, w, K, q, 0.0, T, oth)
        reg0 = survive_2d(t1, p1, c, w, K, q, T, oth) & survive_2d(t2, p2, c, w, K, q, T, oth)
        v2 = np.array_equal((esc0 > T) & ass0, reg0)
        print(f"{fam} {lab}: (V1) survivors {n_mine} vs escape_volume_4d {round(ref['frac'] * N)} "
              f"{'PASS' if v1 else 'FAIL'}; (V2) eps=0 4D survivors == product of 2D survivors: "
              f"{'PASS' if v2 else 'FAIL'} ({reg0.sum()} points)")
        ok &= v1 and v2
    print("ALL PASS" if ok else "SOME CHECKS FAILED")


def exchange(N=400000, T=10000):
    tasks = [(f, l, N, T, 11) for f, l in EX_ISLETS]
    with ProcessPoolExecutor(min(WORKERS, len(tasks))) as ex:
        res = list(ex.map(exchange_task, tasks))
    json.dump(dict(eps=EX_EPS, islets=res), open(EX_FILE, "w"))
    print(f"wrote {EX_FILE}")


# ---------------------------------------------------------------- reports
def _load_ratio():
    rows = [json.loads(l) for l in open(RATIO_FILE)]
    by = {}
    for r in rows:
        by.setdefault((r["family"], r["label"]), []).append(r)
    for k in by:
        by[k].sort(key=lambda r: r["K"])
    return rows, by


def ratio_report(plot=True):
    rows, by = _load_ratio()
    cen = {(r["family"], r["label"]): r for r in json.load(open(os.path.join(OUT, "census.json")))["islets"]}
    rot = {(r["family"], r["label"]): r for r in json.load(open(os.path.join(OUT, "resonance_rotation.json")))["islets"]}
    summary = {}
    print("== stored census V4 vs re-measured (current code), in units of the Monte Carlo error")
    for fam in ("accelerator", "type II", "type I"):
        z = [(r["V_stored"] - r[f"V_{EPS}"]) / r[f"err_{EPS}"] for r in rows
             if r["family"] == fam and r["ok"] and r[f"V_{EPS}"] > 0 and r[f"err_{EPS}"] > 0]
        rel = [r["V_stored"] / r[f"V_{EPS}"] - 1 for r in rows if r["family"] == fam and r["ok"] and r[f"V_{EPS}"] > 0]
        exact = sum(1 for r in rows if r["family"] == fam and r["ok"] and r["V_stored"] == r[f"V_{EPS}"])
        n = len(rel)
        print(f"  {fam:11s}: {n} points, identical {exact}; mean rel. diff {np.mean(rel):+.4f}; "
              f"rms of (stored - new)/sigma {np.sqrt(np.mean(np.square(z))):.2f} (two independent samples: ~1.41)")
        summary[fam] = dict(n=n, identical=exact, mean_rel=float(np.mean(rel)), rms_z=float(np.sqrt(np.mean(np.square(z)))))
    print("== R(K) = V4(eps)/V4(0) along the window (current code; V4(0) = q a^2 exact)")
    per = {}
    for (fam, lab), rr in by.items():
        rr = [r for r in rr if r["ok"] and r["qa2"] > 0]
        X = np.array([(r["K"] - cen[(fam, lab)]["Ki"]) * cen[(fam, lab)]["Ki"] for r in rr])
        qa2 = np.array([r["qa2"] for r in rr])
        R1, e1 = np.array([r[f"V_{EPS}"] for r in rr]) / qa2, np.array([r[f"err_{EPS}"] for r in rr]) / qa2
        R2, e2 = np.array([r[f"V_{EPS_HI}"] for r in rr]) / qa2, np.array([r[f"err_{EPS_HI}"] for r in rr]) / qa2
        V0 = qa2
        Ks = np.array([r["K"] for r in rr])
        w01 = np.trapezoid(np.array([r[f"V_{EPS}"] for r in rr]), Ks) / np.trapezoid(V0, Ks)
        w1 = np.trapezoid(np.array([r[f"V_{EPS_HI}"] for r in rr]), Ks) / np.trapezoid(V0, Ks)
        edge_hi = max(r[f"edge_{EPS_HI}"] for r in rr)
        edge_lo = max(r[f"edge_{EPS}"] for r in rr)
        per[(fam, lab)] = dict(X=X, R1=R1, e1=e1, R2=R2, e2=e2)
        jp = int(np.argmax(qa2))
        print(f"  {fam:11s} {lab:10s} n={len(rr):2d}  R(0.01): min {R1.min():.3f} max {R1.max():.3f}, at eps=0 peak "
              f"{R1[jp]:.3f}+-{e1[jp]:.3f}; integrated (V5 ratio) {w01:.3f} | R(0.1): min {R2.min():.3f} max "
              f"{R2.max():.3f}, integrated {w1:.3f} | max edge frac {edge_lo:.3f} / {edge_hi:.3f}")
    # copy-independence along the window: interpolate each family on a common X grid
    print("== copy-independence of R(X): spread across copies at common X (eps = 0.01, then 0.1)")
    for fam in ("accelerator", "type II", "type I"):
        keys = [k for k in per if k[0] == fam]
        lo = max(per[k]["X"].min() for k in keys)
        hi = min(per[k]["X"].max() for k in keys)
        grid = np.linspace(lo, hi, 40)
        for tag in ("R1", "R2"):
            M = np.array([np.interp(grid, per[k]["X"], per[k][tag]) for k in keys])
            sp = M.max(0) - M.min(0)
            print(f"  {fam:11s} {tag}: X in [{lo:.2f}, {hi:.2f}]: median spread {np.median(sp):.3f}, max {sp.max():.3f} "
                  f"(typical 1-sigma per point {np.median(np.concatenate([per[k]['e1' if tag == 'R1' else 'e2'] for k in keys])):.3f})")
    # local minima of R(X) against resonance crossings of the central orbit
    print("== local minima of R(0.01) deeper than 2 sigma below both neighbours, and the nearest resonance (order <= 4)")
    for (fam, lab), d in per.items():
        X, R, e = d["X"], d["R1"], d["e1"]
        cr = rot[(fam, lab)]["crossings"]
        res = [(k, x) for k, xs in cr.items() for x in xs if sum(abs(int(v)) for v in k.split(",")[:2]) <= 4]
        for j in range(1, len(X) - 1):
            if R[j] < R[j - 1] - 2 * e[j] and R[j] < R[j + 1] - 2 * e[j]:
                near = min(res, key=lambda kx: abs(kx[1] - X[j])) if res else None
                print(f"  {fam:11s} {lab:10s} dip at X = {X[j]:.3f}: R = {R[j]:.3f} (neighbours {R[j-1]:.3f}, "
                      f"{R[j+1]:.3f}); nearest resonance {near[0] if near else '-'} at X = "
                      f"{near[1] if near else float('nan'):.3f}")
    # R(K) against the detuning from the order-2 sum resonance nu_s + nu_a = 1 and from the 1:1 resonance
    from scipy.stats import spearmanr
    print("== R(eps) along the window against the central orbit's detuning from nu_s + nu_a = 1 (sum) and from "
          "nu_s = nu_a (1:1), both at the same eps")
    corr = {}
    for (fam, lab), d in per.items():
        c = rot[(fam, lab)]["curve"]
        Xc = np.array(c["X"])
        ns = nu_of(np.interp(d["X"], Xc, c["tr_s"]))
        for tag, key, e in (("R1", "tr_a", EPS), ("R2", "tr_a_hi", EPS_HI)):
            na = nu_of(np.interp(d["X"], Xc, c[key]))
            sumdet = 1 - ns - na
            ok = np.isfinite(sumdet) & np.isfinite(d[tag])
            if ok.sum() < 5:
                continue
            rho = float(spearmanr(d[tag][ok], sumdet[ok]).correlation)
            j = int(np.nanargmin(np.where(ok, sumdet, np.nan)))
            corr[f"{fam}|{lab}|{e}"] = dict(spearman_R_vs_sumdet=rho, min_sumdet=float(sumdet[j]), X_at_min=float(d["X"][j]),
                                           R_at_min=float(d[tag][j]), R_median=float(np.median(d[tag][ok])))
            print(f"  {fam:11s} {lab:10s} eps={e:<5}: Spearman(R, 1 - nu_s - nu_a) = {rho:+.2f}; closest approach "
                  f"{sumdet[j]:.3f} at X = {d['X'][j]:.2f}, where R = {d[tag][j]:.3f} (median R over the window "
                  f"{np.median(d[tag][ok]):.3f})")
    json.dump(dict(stored_vs_new=summary, sum_resonance=corr,
                   per={f"{k[0]}|{k[1]}": {kk: np.asarray(v).tolist() for kk, v in d.items()} for k, d in per.items()}),
              open(os.path.join(OUT, "resonance_ratio_summary.json"), "w"), indent=1)
    if plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axs = plt.subplots(2, 3, figsize=(15, 8), sharey="row")
        mk = ["o", "s", "^", "v", "D"]
        for col, fam in enumerate(("accelerator", "type II", "type I")):
            keys = [k for k in per if k[0] == fam]
            for row, (tag, et, e) in enumerate((("R1", "e1", EPS), ("R2", "e2", EPS_HI))):
                ax = axs[row, col]
                for j, k in enumerate(keys):
                    ax.errorbar(per[k]["X"], per[k][tag], yerr=per[k][et], fmt=mk[j % 5] + "-", ms=3, lw=0.8,
                                capsize=0, label=k[1])
                rr = rot[keys[0]]
                for key, xs in rr["crossings"].items():
                    o = sum(abs(int(v)) for v in key.split(",")[:2])
                    if o <= 4:
                        for x in xs:
                            ax.axvline(x, color="0.6" if o > 3 else "0.3", ls=":" if o > 3 else "--", lw=0.6)
                ax.axvline(rr["X_peak"], color="r", lw=0.8)
                ax.set_title(f"{fam}, eps = {e}")
                ax.set_xlabel("(K - K_i) K_i")
                if col == 0:
                    ax.set_ylabel("V4(eps) / V4(0)")
                ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(os.path.join(OUT, "resonance_ratio.png"), dpi=110)
        print("wrote resonance_ratio.png and resonance_ratio_summary.json")


def exchange_report(plot=True):
    d = json.load(open(EX_FILE))
    out = {}
    for r in d["islets"]:
        A1, A2 = np.array(r["A1"]), np.array(r["A2"])
        rho1, rho2 = np.array(r["rho1"]), np.array(r["rho2"])
        a = r["a_island"]
        u1, u2 = A1 / a, A2 / a
        # rank-based action fraction (needs only monotonicity of the proxy): pooled empirical CDF of both subsystems
        allA = np.sort(np.concatenate([A1, A2]))
        ru1 = np.searchsorted(allA, A1, side="right") / allA.size
        ru2 = np.searchsorted(allA, A2, side="right") / allA.size
        # validation: u should be ~uniform on [0, 1] (area measure); proxies should agree in rank
        uu = np.sort(np.concatenate([u1, u2]))
        ks = float(np.max(np.abs(uu - (np.arange(uu.size) + 0.5) / uu.size)))
        from scipy.stats import spearmanr
        rho_rank = float(spearmanr(np.concatenate([A1, A2]), np.concatenate([rho1, rho2])).correlation)
        S, D = ru1 + ru2, np.abs(ru1 - ru2)
        line = dict(K=r["K"], X=r["X"], n_reg0=r["n_reg0"], product_check=r["product_check"], ks_u=ks,
                    u_max=float(uu[-1]), u_q99=float(uu[int(0.99 * uu.size)]), spearman_area_rho=rho_rank, eps={})
        print(f"== {r['family']} {r['label']} (q={r['q']}) at K = {r['K']:.6f} (X = {r['X']:.3f}): "
              f"{r['n_reg0']} points regular at eps = 0 (4D check {'PASS' if r['product_check'] else 'FAIL'})")
        print(f"   action proxy: max |CDF(u) - u| = {ks:.3f} (u = enclosed area / island area; max u {uu[-1]:.3f}, "
              f"99% quantile {uu[int(0.99 * uu.size)]:.3f}); Spearman(area, <rho^2>) = {rho_rank:.4f}")
        for eps in d["eps"]:
            esc = np.array(r["esc"][str(eps)])
            s = esc > r["T"]
            Rr = s.mean()
            lowS, highS = S < 1, S >= 1
            p_lo, p_hi = s[lowS].mean(), s[highS].mean()
            # survival probability in bins of S = u1 + u2
            bins = np.linspace(0, 2, 11)
            pb = [float(s[(S >= bins[j]) & (S < bins[j + 1])].mean()) if ((S >= bins[j]) & (S < bins[j + 1])).any()
                  else float("nan") for j in range(10)]
            # loss near the diagonal vs away from it, among S >= 1
            near = highS & (D < 0.2)
            far = highS & (D >= 0.2)
            lost = ~s
            med_t = float(np.median(esc[lost])) if lost.any() else float("nan")
            line["eps"][str(eps)] = dict(R=float(Rr), p_surv_S_lt_1=float(p_lo), p_surv_S_ge_1=float(p_hi),
                                         p_surv_S_bins=pb, p_surv_S_ge_1_near_diag=float(s[near].mean()),
                                         p_surv_S_ge_1_far_diag=float(s[far].mean()), median_escape_step=med_t,
                                         n_surv_total=r[f"n_surv_{eps}"])
            print(f"   eps={eps:<6}: R = {Rr:.3f} (all points incl. newly regular: {r[f'n_surv_{eps}'] / r['n_reg0']:.3f}); "
                  f"P(surv | u1+u2<1) = {p_lo:.3f}, P(surv | u1+u2>=1) = {p_hi:.3f} [near diag {s[near].mean():.3f}, "
                  f"far {s[far].mean():.3f}]; median escape step {med_t:.0f}")
            print("      P(surv) in bins of u1+u2 (0-0.2,...,1.8-2): " + " ".join(f"{x:.2f}" for x in pb))
        out[f"{r['family']}|{r['label']}"] = line
    json.dump(out, open(os.path.join(OUT, "resonance_exchange_summary.json"), "w"), indent=1)
    if plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        n = len(d["islets"])
        sel_eps = (0.003, 0.01, 0.1, 0.3)
        fig, axs = plt.subplots(n, len(sel_eps), figsize=(3.2 * len(sel_eps), 3.0 * n))
        for i, r in enumerate(d["islets"]):
            A1, A2 = np.array(r["A1"]), np.array(r["A2"])
            allA = np.sort(np.concatenate([A1, A2]))
            ru1 = np.searchsorted(allA, A1, side="right") / allA.size
            ru2 = np.searchsorted(allA, A2, side="right") / allA.size
            for j, eps in enumerate(sel_eps):
                ax = axs[i, j]
                s = np.array(r["esc"][str(eps)]) > r["T"]
                H, xe, ye = np.histogram2d(ru1, ru2, bins=20, range=[[0, 1], [0, 1]])
                Hs, _, _ = np.histogram2d(ru1[s], ru2[s], bins=20, range=[[0, 1], [0, 1]])
                im = ax.imshow((Hs / np.maximum(H, 1)).T, origin="lower", extent=[0, 1, 0, 1], vmin=0, vmax=1,
                               cmap="gray")
                ax.plot([0, 1], [1, 0], "r--", lw=0.8)
                ax.set_title(f"{r['family']} {r['label']}, eps={eps}", fontsize=8)
                ax.set_xlabel("u1 (action rank)", fontsize=7)
                ax.set_ylabel("u2", fontsize=7)
        fig.tight_layout()
        fig.savefig(os.path.join(OUT, "resonance_exchange.png"), dpi=100)
        print("wrote resonance_exchange.png and resonance_exchange_summary.json")


def exchange_tests():
    """Two decisive tests of the exchange mechanism on resonance_exchange.json.
    (1) Sum rule against an edge rule: group A = one subsystem close to its edge but small total action
        (max u > 0.8, u1 + u2 < 1); group B = both subsystems well inside but large total action
        (max u < 0.65, u1 + u2 > 1). Exchange predicts A survives and B is lost; independent edge effects predict
        the opposite.
    (2) Time scale: median escape step of the lost points against the beat period 1 / |nu_s - nu_a| of the two
        monodromy blocks of the central orbit at the same K and eps (half a beat period moves all the action of one
        subsystem into the other for linearly coupled identical oscillators)."""
    from islets4d import orbit_at
    d = json.load(open(EX_FILE))
    isl_all = islets()
    out = {}
    for r in d["islets"]:
        A1, A2 = np.array(r["A1"]), np.array(r["A2"])
        allA = np.sort(np.concatenate([A1, A2]))
        u1 = np.searchsorted(allA, A1, side="right") / allA.size
        u2 = np.searchsorted(allA, A2, side="right") / allA.size
        S, M = u1 + u2, np.maximum(u1, u2)
        gA = (M > 0.8) & (S < 1)
        gB = (M < 0.65) & (S > 1)
        i = [j for j, s in enumerate(isl_all) if (s["family"], s["label"]) == (r["family"], r["label"])][0]
        isl = isl_all[i]
        path = orbit_path(isl["member"], isl["q"])
        x = orbit_at(path, r["K"], isl["q"])
        print(f"== {r['family']} {r['label']} (K = {r['K']:.5f}): group A {gA.sum()} points (max u > 0.8, "
              f"u1+u2 < 1), group B {gB.sum()} points (max u < 0.65, u1+u2 > 1)")
        line = {}
        for eps in d["eps"]:
            esc = np.array(r["esc"][str(eps)])
            s = esc > r["T"]
            ts, ta = block_traces(x, r["K"], isl["q"], eps)
            dnu = abs(float(nu_of(ts)) - float(nu_of(ta)))
            Tb = isl["q"] / dnu if dnu > 0 else float("inf")      # in map steps (nu is per period q)
            lost = ~s
            med = float(np.median(esc[lost])) if lost.any() else float("nan")
            line[str(eps)] = dict(p_surv_A=float(s[gA].mean()), p_surv_B=float(s[gB].mean()), beat_period=Tb,
                                  median_escape=med, ratio=med / Tb)
            print(f"   eps={eps:<6}: P(surv | A) = {s[gA].mean():.3f}   P(surv | B) = {s[gB].mean():.3f}   | "
                  f"beat period {Tb:8.0f} steps, median escape {med:6.0f} -> {med / Tb:.2f} beat periods")
        out[f"{r['family']}|{r['label']}"] = line
    json.dump(out, open(os.path.join(OUT, "resonance_exchange_tests.json"), "w"), indent=1)
    print("wrote resonance_exchange_tests.json")


def exchange_shape():
    """Shape of the surviving region in the (u1, u2) plane. Survival is fitted by a logistic function of the
    p-norm N_p = (u1^p + u2^p)^(1/p): P = 1 / (1 + exp((N_p - c) / w)). p = 1: survival set by the total action
    u1 + u2 (complete exchange of action between the subsystems); p -> infinity: set by max(u1, u2) (each
    subsystem lost independently at its own edge). The best p (maximum likelihood over a grid) measures how
    complete the exchange is. Also: the largest u1 + u2 below which survival is >= 0.99 (the untouched core)."""
    from scipy.optimize import minimize
    d = json.load(open(EX_FILE))
    P_GRID = (1.0, 1.25, 1.5, 2.0, 3.0, 4.0, 6.0, 10.0, 30.0)
    out = {}
    for r in d["islets"]:
        A1, A2 = np.array(r["A1"]), np.array(r["A2"])
        allA = np.sort(np.concatenate([A1, A2]))
        u1 = np.searchsorted(allA, A1, side="right") / allA.size
        u2 = np.searchsorted(allA, A2, side="right") / allA.size
        S = u1 + u2
        print(f"== {r['family']} {r['label']}")
        line = {}
        for eps in d["eps"]:
            s = (np.array(r["esc"][str(eps)]) > r["T"]).astype(float)
            best = None
            ll_by_p = {}
            for p in P_GRID:
                Np = (u1 ** p + u2 ** p) ** (1 / p)

                def nll(th):
                    c, lw = th
                    z = np.clip((Np - c) / np.exp(lw), -50, 50)
                    pr = np.clip(1 / (1 + np.exp(z)), 1e-12, 1 - 1e-12)
                    return -np.sum(s * np.log(pr) + (1 - s) * np.log(1 - pr))
                res = minimize(nll, x0=[np.quantile(Np, 1 - s.mean()), np.log(0.05)], method="Nelder-Mead",
                               options=dict(xatol=1e-5, fatol=1e-6, maxiter=4000))
                ll_by_p[p] = -res.fun
                if best is None or -res.fun > best[1]:
                    best = (p, -res.fun, res.x[0], float(np.exp(res.x[1])))
            # core: largest S such that survival >= 0.99 for all points with u1 + u2 below it (bins of 0.05)
            core = 0.0
            for e in np.arange(0.05, 2.0001, 0.05):
                m = S < e
                if m.sum() >= 50 and s[m].mean() >= 0.99:
                    core = float(e)
            dll_sum = best[1] - ll_by_p[1.0]
            dll_max = best[1] - ll_by_p[30.0]
            line[str(eps)] = dict(p_best=best[0], c=best[2], width=best[3], core_S=core,
                                  dlogL_vs_sum=float(dll_sum), dlogL_vs_max=float(dll_max))
            print(f"   eps={eps:<6}: best p = {best[0]:5.2f}  boundary N_p = {best[2]:.3f}, width {best[3]:.3f}; "
                  f"log-likelihood gain over p=1: {dll_sum:7.1f}, over p=30 (max rule): {dll_max:7.1f}; "
                  f"survival >= 0.99 for u1+u2 < {core:.2f}")
        out[f"{r['family']}|{r['label']}"] = line
    json.dump(out, open(os.path.join(OUT, "resonance_exchange_shape.json"), "w"), indent=1)
    print("wrote resonance_exchange_shape.json")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "rotation"
    {"rotation": rotation, "check_rotation": check_rotation, "reproduce": reproduce, "ratio": ratio,
     "check_gaps": check_gaps, "exchange_validate": exchange_validate, "exchange": exchange,
     "ratio_report": ratio_report, "exchange_report": exchange_report, "exchange_tests": exchange_tests,
     "exchange_shape": exchange_shape}[cmd]()
