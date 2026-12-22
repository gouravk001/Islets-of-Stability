"""
Phase 3 of the plan of 2026-11-28 (RESULTS_REGISTRY.md B8), item 4: does the type II loss feature near the peak
follow the sum resonance nu_s + nu_a = 1 when eps changes? (Paper Sect. 5.3: "at their census peaks both block
frequencies lie near 1/2, and nu_s + nu_a within 0.03 of the order-2 resonance nu_s + nu_a = 1, which may explain
the stronger loss but was not established"; registry B1.3: R(0.1) dips to 0.04-0.33 at X ~ 1.8-1.9.)

Unfolded rotation numbers. On the type II central orbit (q = 2) the two orbit points satisfy theta_2 = -theta_1,
p_2 = -p_1 (mod 2 pi) for X = (K - K_i) K_i below the pitchfork at X ~ 8 (checked here: |a_1 - a_2| < 1e-9 with
a_t = K cos theta_t), so both monodromy blocks are squares of a one-step matrix, M_s = M(a)^2 and M_a = M(a + 2 eps)^2
with M(b) = [[1 + b, 1], [b, 1]], whose (1,2) element is 1: M(b) always turns in the same sense, with rotation
number arccos(1 + b/2) / (2 pi) in (0, 1/2). The rotation numbers of the blocks are therefore, continuously and with
one common sense,
    nu_s = arccos(1 + a/2) / pi,   nu_a = arccos(1 + a/2 + eps) / pi,   both in (0, 1).
The folded values arccos(tr/2) / (2 pi) in (0, 1/2) of resonance_analysis.py equal nu for nu < 1/2 and 1 - nu for
nu > 1/2 (checked here to 1e-12); a block's folded value turns back where nu passes 1/2 (M = -I; there the sign of
M_12 = (2 + b) flips, so the folded values of the two blocks have opposite senses between the two passages, and a
condition written with folded values changes its meaning there: the folded "nu_s + nu_a = 1" of B1.3 is the
difference nu_s - nu_a = 0 in that interval, and the folded nu_s = nu_a is the sum resonance nu_s + nu_a = 1).
Along the window a increases from -4 (birth) through -2 (nu_s = 1/2, at X_s ~ 2.0-2.15) towards 0 (pitchfork), so
nu_s falls from 1 through 1/2; nu_a passes 1/2 earlier, where a = -2 - 2 eps (X_a(eps)), and the sum resonance
nu_s + nu_a = 1 is crossed between the two, at X_sum(eps). The three conditions move differently with eps:
X_s does not move, X_a moves fastest, X_sum in between -- that is the test.

Measurement: R(X; eps) = V4(eps) / V4(0) with the census settings (synchronized islet, census box and island
assignment, N = 1e5 points of default_rng(0), T = 1e4), the same points at eps = 0 and at eps, on X = 0.60, 0.62,
..., 2.80, for type II K_i = 11.89, 24.81, 50.11, 94.16 (the copies of B1.3), eps = 0.01, 0.03, 0.05, 0.1, 0.15,
0.2, 0.3. Kernel kernels_p3.survive_kernel in mode "exact" (= kernels4d.leak_kernel orbit by orbit, so the counts
equal those of measure4d.measure / phase3_census.volume_at; checked against resonance_ratio.jsonl at the census K).
For each point the paired counts A (survives at eps = 0 and at eps), B (only at eps), C (only at 0) are stored;
R = (A + B) / (A + C).

    python phase3_sumres.py freq     # unfolded nu_s, nu_a and X_s, X_a(eps), X_sum(eps) -> p3_sumres_freq.json
    python phase3_sumres.py ratio    # R(X; eps)                                         -> p3_sumres_ratio.jsonl
    python phase3_sumres.py report   # dip positions against the three predictions        -> p3_sumres_report.json, .png
    python phase3_sumres.py twist    # rotation number against amplitude (eps = 0)       -> p3_sumres_twist.json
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
FREQ = os.path.join(OUT, "p3_sumres_freq.json")
RATIO = os.path.join(OUT, "p3_sumres_ratio.jsonl")
REPORT = os.path.join(OUT, "p3_sumres_report.json")
LABELS = ["type II K_i=11.89", "type II K_i=24.81", "type II K_i=50.11", "type II K_i=94.16"]
EPS = [0.01, 0.03, 0.05, 0.1, 0.15, 0.2, 0.3]
XGRID = np.round(np.arange(0.60, 2.8001, 0.02), 4)
N, T, SEED = 100_000, 10_000, 0
X_MAX_SYM = 7.5        # below the pitchfork (X ~ 8), where the orbit is the symmetric one


def _islet(label):
    from phase3_census import islets
    isl = islets()
    i = next(j for j, s in enumerate(isl) if s["family"] + " " + s["label"] == label)
    cen = {c["family"] + " " + c["label"]: c for c in json.load(open(os.path.join(OUT, "census.json")))["islets"]}
    return i, isl[i], cen[label]


def unfolded(a, eps):
    return np.arccos(np.clip(1 + a / 2, -1, 1)) / np.pi, np.arccos(np.clip(1 + a / 2 + eps, -1, 1)) / np.pi


def _cross(X, g):
    out = []
    for m in range(len(g) - 1):
        if np.isfinite(g[m]) and np.isfinite(g[m + 1]) and g[m] * g[m + 1] < 0:
            out.append(float(X[m] - g[m] * (X[m + 1] - X[m]) / (g[m + 1] - g[m])))
    return out


def freq():
    from islets4d import orbit_path, orbit_points, block_traces
    from resonance_analysis import nu_of
    res = {}
    for lab in LABELS:
        i, isl, rec = _islet(lab)
        Ki = rec["Ki"]
        path = orbit_path(isl["member"], isl["q"])
        rows = [(K, x) for K, x, _ in path if Ki <= K and (K - Ki) * Ki <= X_MAX_SYM]
        K = np.array([r[0] for r in rows])
        X = (K - Ki) * Ki
        A = np.array([[k * np.cos(pt[0]) for pt in orbit_points(x, k, 2)] for k, x in rows])
        sym_err = float(np.abs(A[:, 0] - A[:, 1]).max())
        a = A.mean(axis=1)
        fold = lambda v: np.where(v <= 0.5, v, 1 - v)  # noqa: E731
        per = {}
        fold_err = 0.0
        for e in [0.0] + EPS:
            tr = np.array([block_traces(x, k, 2, e) for k, x in rows])
            ns, na = unfolded(a, e)
            fold_err = max(fold_err, float(np.nanmax(np.abs(fold(ns) - nu_of(tr[:, 0])))),
                           float(np.nanmax(np.abs(fold(na) - nu_of(tr[:, 1])))))
            per[f"{e:g}"] = dict(X_s=_cross(X, ns - 0.5), X_a=_cross(X, na - 0.5), X_sum=_cross(X, ns + na - 1),
                                 X_diff_folded_sum=_cross(X, fold(ns) + fold(na) - 1),
                                 nu_s_minus_nu_a=[float(np.min(ns - na)), float(np.max(ns - na))],
                                 at_peak=dict(nu_s=float(np.interp(rec["K_peak"], K, ns)),
                                              nu_a=float(np.interp(rec["K_peak"], K, na))))
        sub = np.unique(np.linspace(0, len(K) - 1, 800).astype(int))
        res[lab] = dict(Ki=Ki, K_peak=rec["K_peak"], X_peak=(rec["K_peak"] - Ki) * Ki, n_path=len(K),
                        max_abs_a1_minus_a2=sym_err, max_fold_error=fold_err, eps=per,
                        curve=dict(X=X[sub].tolist(), a=a[sub].tolist()))
        print(f"{lab}: |a1 - a2| <= {sym_err:.1e}, fold check {fold_err:.1e}, X_peak {res[lab]['X_peak']:.3f}", flush=True)
        for e, d in per.items():
            print(f"   eps {e:>5}: X_s {d['X_s']}, X_a {[round(x, 3) for x in d['X_a']]}, X_sum {[round(x, 3) for x in d['X_sum']]}, "
                  f"nu_s - nu_a in [{d['nu_s_minus_nu_a'][0]:.4f}, {d['nu_s_minus_nu_a'][1]:.4f}]", flush=True)
    ok = all(r["max_abs_a1_minus_a2"] < 1e-9 and r["max_fold_error"] < 1e-9 for r in res.values())
    json.dump(dict(labels=LABELS, eps=EPS, X_max=X_MAX_SYM, checks_pass=ok, islets=res), open(FREQ, "w"), indent=1)
    print("freq checks:", "PASS" if ok else "FAIL", flush=True)
    if not ok:
        sys.exit(1)


def ratio():
    from measure4d import sync_boxes, initial_points
    from kernels_p3 import survive_kernel
    done = set()
    if os.path.exists(RATIO):
        done = {(json.loads(l)["label"], json.loads(l)["X"]) for l in open(RATIO)}
    u = np.random.default_rng(SEED).uniform(-1, 1, (N, 4))
    cps = np.array([T], dtype=np.int64)
    t_start = time.time()
    census = {}
    for l in open(os.path.join(OUT, "resonance_ratio.jsonl")):
        r = json.loads(l)
        census.setdefault(r["family"] + " " + r["label"], []).append(r["K"])
    for lab in LABELS:
        i, isl, rec = _islet(lab)
        Ki = rec["Ki"]
        # the grid, plus the census K of B1.3 inside it (validation at exactly the same K)
        pts = [(float(X), Ki + X / Ki, False) for X in XGRID]
        pts += [(float((K - Ki) * Ki), K, True) for K in census.get(lab, []) if XGRID[0] <= (K - Ki) * Ki <= XGRID[-1]]
        for X, K, is_census in pts:
            if (lab, X) in done:
                continue
            t0 = time.time()
            _, C, w, oth = sync_boxes(i, K)
            if C is None:
                row = dict(label=lab, X=X, K=K, census_point=is_census, ok=False)
            else:
                C = np.ascontiguousarray(C, dtype=float)
                w = np.ascontiguousarray(w, dtype=float)
                O = np.ascontiguousarray(np.asarray(oth, dtype=float).reshape(-1, 2)) if oth is not None and len(oth) else np.zeros((0, 2))
                use = O.shape[0] > 0
                t1, p1, t2, p2 = initial_points(u, C, w, w)
                surv = {}
                for e in [0.0] + EPS:
                    esc, asg, *_ = survive_kernel(t1, p1, t2, p2, C, w, w, float(K), float(e), 2, T, cps, O, O, use, False)
                    surv[e] = (esc > T) & asg[:, 0]
                s0 = surv[0.0]
                box = (4 * w[0, 0] * w[0, 1]) ** 2
                row = dict(label=lab, X=X, K=float(K), census_point=is_census, ok=True, n0=int(s0.sum()),
                           box_vol=float(box), q=2, V0=float(2 * box * s0.mean()), assignment=bool(use),
                           V={f"{e:g}": float(2 * box * surv[e].mean()) for e in EPS},
                           paired={f"{e:g}": dict(A=int((s0 & surv[e]).sum()), B=int((~s0 & surv[e]).sum()),
                                                  C=int((s0 & ~surv[e]).sum())) for e in EPS},
                           seconds=time.time() - t0)
            with open(RATIO, "a") as fo:
                fo.write(json.dumps(row) + "\n")
            if row["ok"]:
                Rs = ", ".join(f"{e}: {(p['A'] + p['B']) / max(p['A'] + p['C'], 1):.3f}" for e, p in row["paired"].items())
                print(f"  [{(time.time() - t_start) / 60:.0f} min] {lab} X = {X:.2f}: n0 = {row['n0']}, R = {Rs} ({row['seconds']:.0f}s)", flush=True)


def _load_ratio():
    rows = [json.loads(l) for l in open(RATIO)]
    out = {}
    for r in rows:
        if not r["ok"] or r.get("census_point"):
            continue
        d = out.setdefault(r["label"], dict(X=[], n0=[], R={f"{e:g}": [] for e in EPS}, se={f"{e:g}": [] for e in EPS}))
        d["X"].append(r["X"])
        d["n0"].append(r["n0"])
        for e, p in r["paired"].items():
            n0 = p["A"] + p["C"]
            R = (p["A"] + p["B"]) / n0 if n0 else np.nan
            # paired error: B and C are the discordant counts; var(R) ~ (B + C R^2) / n0^2 (Poisson discordants)
            d["R"][e].append(R)
            d["se"][e].append(np.sqrt(p["B"] + p["C"] * R ** 2) / n0 if n0 else np.nan)
    for d in out.values():
        o = np.argsort(d["X"])
        d["X"] = np.array(d["X"])[o]
        d["n0"] = np.array(d["n0"])[o]
        for e in d["R"]:
            d["R"][e] = np.array(d["R"][e])[o]
            d["se"][e] = np.array(d["se"][e])[o]
    return out


def _pred(fq, lab, e):
    """Predicted X of the three conditions at coupling e (continuous in e, from the unfolded frequencies along the
    stored curve a(X))."""
    c = fq["islets"][lab]["curve"]
    X, a = np.array(c["X"]), np.array(c["a"])
    ns, na = unfolded(a, e)
    return dict(X_sum=_cross(X, ns + na - 1), X_a=_cross(X, na - 0.5), X_s=_cross(X, ns - 0.5))


def report():
    """Three views of R(X; eps) against the three conditions nu_s + nu_a = 1 (X_sum), nu_a = 1/2 (X_a), nu_s = 1/2
    (X_s): (1) R averaged over |X - X_pred| <= 0.03 against the median of R over 0.8 <= X <= 2.6, at every eps;
    (2) the dip of B1.3 (the local minimum of the 3-point running mean nearest to X = 1.85 at eps = 0.1) followed to
    the other eps values as the local minimum nearest to its position at the neighbouring eps; (3) heat map of
    R(X, eps) with the predicted curves (p3_sumres.png). Validation at the census K of B1.3 (exact equality)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fq = json.load(open(FREQ))
    data = _load_ratio()
    stored = {}
    for l in open(os.path.join(OUT, "resonance_ratio.jsonl")):
        r = json.loads(l)
        stored[(r["family"] + " " + r["label"], r["K"])] = r
    val = []
    for l in open(RATIO):
        r = json.loads(l)
        if not r.get("census_point") or not r["ok"]:
            continue
        s = stored[(r["label"], r["K"])]
        val.append(dict(label=r["label"], X=r["X"], V001=r["V"]["0.01"], V001_B1=s["V_0.01"], V01=r["V"]["0.1"],
                        V01_B1=s["V_0.1"], V0=r["V0"], qa2=s["qa2"], se_V0=r["V0"] / np.sqrt(max(r["n0"], 1))))
    out = dict(validation_vs_B13=dict(n=len(val), max_rel_V001=max((abs(v["V001"] / v["V001_B1"] - 1) for v in val), default=None),
                                      max_rel_V01=max((abs(v["V01"] / v["V01_B1"] - 1) for v in val if v["V01_B1"] > 0), default=None),
                                      max_V0_minus_qa2_in_se=max((abs(v["V0"] - v["qa2"]) / v["se_V0"] for v in val), default=None)),
               islets={})
    fig, axes = plt.subplots(2, len(LABELS), figsize=(4.6 * len(LABELS), 8.5), squeeze=False)
    efine = np.linspace(0.005, 0.32, 120)
    for j, lab in enumerate(LABELS):
        if lab not in data:
            continue
        d = data[lab]
        X = d["X"]
        win = (X >= 0.8) & (X <= 2.6)
        res = {}
        Rs = {}
        for e in EPS:
            es = f"{e:g}"
            R = d["R"][es]
            Rs[es] = np.convolve(np.r_[R[0], R, R[-1]], np.ones(3) / 3, mode="valid")
            med = float(np.nanmedian(R[win]))
            p = _pred(fq, lab, e)
            row = dict(median=med)
            for key in ("X_sum", "X_a", "X_s"):
                xs = [x for x in p[key] if X[0] <= x <= X[-1]]
                if xs:
                    m = np.abs(X - xs[0]) <= 0.0301
                    row[key] = dict(X=float(xs[0]), R=float(np.nanmean(R[m])), R_over_median=float(np.nanmean(R[m]) / med))
            res[es] = row
        # (2) the deepest point of the loss valley at each eps: minimum of the 3-point running mean of R over
        # 1.0 <= X <= 2.3, excluding X where the uncoupled island nearly vanishes (n0 < half the median n0: there
        # V4(0) -> 0 and R is meaningless); onset = first X left of the minimum, scanning from the minimum towards
        # smaller X, at which the running mean rises above the midpoint between the window median and the minimum
        n0 = d["n0"].astype(float)
        good = (X >= 1.0) & (X <= 2.3) & (n0 >= 0.5 * np.median(n0))
        track = {}
        for e in EPS:
            es = f"{e:g}"
            y = Rs[es]
            k = np.flatnonzero(good)[np.argmin(y[good])]
            mid = 0.5 * (res[es]["median"] + y[k])
            kk = k
            while kk > 0 and good[kk - 1] and y[kk - 1] < mid:
                kk -= 1
            track[es] = dict(X=float(X[k]), R=float(y[k]), X_onset=float(X[kk]))
            res[es]["dip"] = track[es]
        out["islets"][lab] = res
        # heat map
        ax = axes[0, j]
        Z = np.array([d["R"][f"{e:g}"] for e in EPS])
        ax.pcolormesh(X, np.arange(len(EPS)), Z, shading="nearest", cmap="viridis", vmin=0, vmax=1.2)
        for key, ls, col in (("X_sum", "-", "w"), ("X_a", "--", "r"), ("X_s", ":", "k")):
            xs = [(_pred(fq, lab, e)[key] or [np.nan])[0] for e in efine]
            ax.plot(xs, np.interp(efine, EPS, np.arange(len(EPS))), ls=ls, color=col, lw=1.2,
                    label={"X_sum": "ν_s+ν_a=1", "X_a": "ν_a=1/2", "X_s": "ν_s=1/2"}[key])
        tx = [(track[f"{e:g}"]["X"], k) for k, e in enumerate(EPS) if f"{e:g}" in track]
        if tx:
            ax.plot(*zip(*tx), "o", mfc="none", mec="m", ms=6, label="deepest point")
        ax.set_yticks(range(len(EPS)))
        ax.set_yticklabels([f"{e:g}" for e in EPS])
        ax.set_xlim(X[0], X[-1])
        ax.set_xlabel("X = (K - K_i) K_i")
        ax.set_ylabel("ε")
        ax.set_title(f"{lab}: R = V4(ε)/V4(0)", fontsize=9)
        ax.legend(fontsize=6, loc="lower left")
        ax2 = axes[1, j]
        for k, e in enumerate(EPS):
            ax2.plot(X, d["R"][f"{e:g}"], lw=0.9, ls=["-", "--", "-.", ":"][k % 4], label=f"ε = {e:g}")
        ax2.set_xlabel("X")
        ax2.set_ylabel("R")
        ax2.set_ylim(0, 1.4)
        ax2.grid(alpha=0.3)
        ax2.legend(fontsize=6, ncol=2)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "p3_sumres.png"), dpi=130)
    json.dump(out, open(REPORT, "w"), indent=1)
    print("validation:", out["validation_vs_B13"])
    for lab, res in out["islets"].items():
        print(lab)
        for es, row in res.items():
            parts = [f"{k}: X {row[k]['X']:.3f} R {row[k]['R']:.3f} ({row[k]['R_over_median']:.2f} x median)" for k in ("X_sum", "X_a", "X_s") if k in row]
            t = row.get("dip")
            print(f"   eps {es:>5} (median R {row['median']:.3f}): " + "; ".join(parts)
                  + (f" | deepest X {t['X']:.2f} (R {t['R']:.3f}), onset X {t['X_onset']:.2f}" if t else ""))
    # offsets of the deepest point and of the onset from each prediction, eps >= 0.03 (at 0.01 the valley is shallow)
    summ = {}
    for key in ("X_sum", "X_a", "X_s"):
        for what in ("X", "X_onset"):
            dv = [row["dip"][what] - row[key]["X"] for res in out["islets"].values() for es, row in res.items()
                  if float(es) >= 0.03 and key in row and "dip" in row]
            summ[f"{what}_minus_{key}"] = dict(mean=float(np.mean(dv)), rms_about_mean=float(np.std(dv)),
                                              min=float(np.min(dv)), max=float(np.max(dv)), n=len(dv))
    out["offsets_eps_ge_0.03"] = summ
    json.dump(out, open(REPORT, "w"), indent=1)
    for k, v in summ.items():
        print(f"{k:22s}: mean {v['mean']:+.3f}, rms about mean {v['rms_about_mean']:.3f}, range {v['min']:+.3f} ... {v['max']:+.3f} (n = {v['n']})")


def twist():
    """Amplitude dependence of the rotation number on the uncoupled type II island (eps = 0, both subsystems at the
    same point, i.e. the 2D map): orbits started at the island centre displaced along theta by u times the island
    half-extent (box half-width / 1.3), u = 0.05 ... 0.45 (well inside the island), at X = 1.6 ... 2.2. The main
    frequency of the M^2 signal (strobe_p3, 8192 samples) is the true rotation number up to sign and mod 1; it is
    mapped to the unfolded convention of this script (nu in (0, 1), continuous through 1/2) by choosing the branch
    that matches the central value nu_s = arccos(1 + a/2)/pi at u -> 0 (checked: difference < 2e-3 at u = 0.05).
    Result: d nu / d u, i.e. whether orbits of finite amplitude meet nu_s + nu_a = 1 above or below X_sum."""
    from measure4d import sync_boxes
    from kernels_p3 import strobe_p3
    from kernels4d import main_frequency
    from islets4d import orbit_points
    out = {}
    for lab in LABELS:
        i, isl, rec = _islet(lab)
        Ki = rec["Ki"]
        rows = []
        for X in (1.6, 1.7, 1.8, 1.9, 2.0, 2.1, 2.2):
            K = Ki + X / Ki
            _, C, w, _ = sync_boxes(i, K)
            if C is None:
                continue
            c = np.ascontiguousarray(C[0, :2])
            a = float(np.mean([K * np.cos(pt[0]) for pt in orbit_points(c, K, 2)]))
            nu_c = float(unfolded(np.array([a]), 0.0)[0][0])
            u = np.round(np.arange(0.05, 0.451, 0.05), 3)
            t1 = (c[0] + u * w[0, 0] / 1.3) % (2 * np.pi)
            p1 = np.full_like(u, c[1])
            Z1, *_ = strobe_p3(t1, p1, t1.copy(), p1.copy(), float(K), 0.0, 2, 8192, c, c, True)
            m = main_frequency(Z1) % 1.0
            cand = [m, 1 - m]
            nu = min(cand, key=lambda v: abs(v[0] - nu_c))
            rows.append(dict(X=X, K=K, nu_center=nu_c, u=u.tolist(), nu=nu.round(5).tolist(),
                             match_at_u005=float(abs(nu[0] - nu_c)), dnu_u045_minus_u005=float(nu[-1] - nu[0])))
        out[lab] = rows
        print(lab, [(r["X"], round(r["nu_center"], 4), round(r["dnu_u045_minus_u005"], 4), round(r["match_at_u005"], 4)) for r in rows], flush=True)
    json.dump(out, open(os.path.join(OUT, "p3_sumres_twist.json"), "w"), indent=1)


if __name__ == "__main__":
    {"freq": freq, "ratio": ratio, "report": report, "twist": twist}[sys.argv[1]]()
