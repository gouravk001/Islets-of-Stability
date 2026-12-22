"""
Report of the Phase 3 leakage runs (phase3_leak.py; RESULTS_REGISTRY.md B8). Works on whatever groups are finished.

Definitions are those of the paper (Sect. 6) and of the scripts that produced its numbers:
  L(T)   = [S_eps(T) / S_eps(1e3)] / [S_0(T) / S_0(1e3)], linear interpolation in T between checkpoints
           (leakage_report.py, leakage_vs_T.py)
  ell(T) = 1 - S_eps(T) / S_0(T), raw counts from T = 10 (leakage_mechanism.py timescale / collapse2)
  per-decade decrease between T and 10 T: 1 - L(10 T) / L(T) (paper: 1 - L(1e6)^(1/3) for 1e3 -> 1e6)
  alpha(T): common slope of log10(1 - L(T)) against log10(eps), one intercept per copy, unweighted, eps <= 3e-3,
           only positive losses; error = standard error of the slope from the residuals (leakage_vs_T.py)
  copy spread: (max L - min L) / mean L over the copies of a family at given eps and T (paper Sect. 6 (ii))
  collapse: ell = eps^a G(T eps^b), a and b minimizing the mean relative spread of eps^-a ell at equal T eps^b
           (leakage_mechanism.collapse2, eps <= 3.16e-3)
Sections:
  R1 reproduction: group D against leakage.json / leakage_small_eps.json (same points, same K); per orbit, B against
     D and C against A (the runs share their first points; escape steps must be identical)
  R2 L(T) at T = 1e3 ... T_max for every run; per-decade decreases
  R3 copy independence (group D, all 41 copies) and dependence on K_i
  R4 alpha(T) per family: the paper's copies (reproduction), all copies, all but the first copy; T = 1e7 (B),
     T = 1e6 ... 1e8 (A)
  R5 late loss rate per decade against eps (A, C): power law against the Nekhoroshev form A exp(-(eps0/eps)^c)
  R6 time scale: T_half (ell reaches half of its value at T_max) against eps; two-factor collapse with T to 1e8
  R7 survivors at T_max (A, C): regular fraction by FTLE/SALI after 1e4, 1e5, 1e6 further steps

    python phase3_leak_report.py      # -> results/coupled_maps_4D/p3_leak_report.json, p3_leak_*.png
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
RUN = os.path.join(OUT, "p3_leak.jsonl")
REPORT = os.path.join(OUT, "p3_leak_report.json")
FAMS = ("accelerator", "type II", "type I")
PAPER_ALPHA_COPIES = {"accelerator": ["accelerator n=1", "accelerator n=2", "accelerator n=4", "accelerator n=8"],
                      "type II": ["type II K_i=11.89", "type II K_i=18.41"]}
FIRST = {"accelerator": "accelerator n=1", "type II": "type II K_i=11.89", "type I": "type I K_i=9.21"}


def ki(label):
    if label.startswith("accelerator"):
        return 2 * np.pi * int(label.split("=")[1])
    return float(label.split("=")[1])


def load():
    rows = [json.loads(l) for l in open(RUN)]
    by = {}
    for r in rows:
        r["T"] = np.array(r["checkpoints"], dtype=float)
        r["S"] = np.array(r["counts"], dtype=float)
        by[(r["label"], r["eps"], r["T_max"], r["N"])] = r
    return rows, by


def ctrl(by, r):
    return by.get((r["label"], 0.0, r["T_max"], r["N"]))


def Lcurve(r, c, T0=1000):
    """L(T) on the run's checkpoints T >= T0."""
    s = r["S"] / np.interp(T0, r["T"], r["S"])
    s0 = c["S"] / np.interp(T0, c["T"], c["S"])
    sel = r["T"] >= T0
    return r["T"][sel], s[sel] / s0[sel]


def L_at(r, c, T, T0=1000):
    Tg, L = Lcurve(r, c, T0)
    return float(np.interp(T, Tg, L))


def npz(r):
    from phase3_leak import fname
    return np.load(fname(r["key"]))


# ---------------------------------------------------------------------------------------------------------- R1
def r1(rows, by):
    out = {}
    old = json.load(open(os.path.join(OUT, "leakage.json"))) + [
        x for x in json.load(open(os.path.join(OUT, "leakage_small_eps.json"))) if x["T_max"] == 1000000 and x["N"] == 100000]
    d = []
    for o in old:
        r = by.get((o["label"], o["eps"], 1_000_000, 100_000))
        if r is None:
            continue
        oc = {int(k): v for k, v in o["counts"].items()}
        common = sorted(set(oc) & set(r["T"].astype(int).tolist()))
        diffs = [abs(oc[t] - r["S"][list(r["T"].astype(int)).index(t)]) for t in common]
        se = [np.sqrt(max(oc[t], 1)) for t in common]
        d.append(dict(label=o["label"], eps=o["eps"], common_T=common, max_abs_diff=float(max(diffs)),
                      max_diff_over_se=float(max(a / b for a, b in zip(diffs, se)))))
    out["D_vs_leakage_json"] = dict(n_runs=len(d), max_abs_diff=max((x["max_abs_diff"] for x in d), default=None),
                                    max_diff_over_se=max((x["max_diff_over_se"] for x in d), default=None),
                                    common_T=d[0]["common_T"] if d else None)

    def per_orbit(long_key_rows, short_T, short_N, long_T):
        res = []
        for r in long_key_rows:
            s = by.get((r["label"], r["eps"], short_T, short_N))
            if s is None:
                continue
            a = npz(r)["esc"][:short_N].astype(np.int64)
            b = npz(s)["esc"].astype(np.int64)
            n = min(len(a), len(b))
            a, b = a[:n], b[:n]
            same = np.where(b <= short_T, a == b, a > short_T)
            res.append(dict(label=r["label"], eps=r["eps"], n=int(n), mismatches=int((~same).sum())))
        return res
    out["B_vs_D_per_orbit"] = per_orbit([r for r in rows if r["T_max"] == 10_000_000 and r["N"] == 100_000],
                                        1_000_000, 100_000, 10_000_000)
    # C (N = 1e4, T = 1e9) against A (N = 5e4, T = 1e8): the first 1e4 orbits
    res = []
    for r in [x for x in rows if x["T_max"] == 1_000_000_000]:
        a_run = by.get((r["label"], r["eps"], 100_000_000, 50_000))
        if a_run is None:
            continue
        a = npz(a_run)["esc"][:r["N"]].astype(np.int64)
        c = npz(r)["esc"].astype(np.int64)
        same = np.where(c <= 100_000_000, a == c, a > 100_000_000)
        res.append(dict(label=r["label"], eps=r["eps"], n=int(r["N"]), mismatches=int((~same).sum())))
    out["C_vs_A_per_orbit"] = res
    # A (N = 5e4, T = 1e8) against D (N = 1e5, T = 1e6) at the eps common to both grids: the first 5e4 orbits up to
    # 1e6 (escape steps; for type I also the island assignment at T = 1e3, 1e4, 1e5, 1e6)
    res = []
    for r in [x for x in rows if x["T_max"] == 100_000_000]:
        d_run = by.get((r["label"], r["eps"], 1_000_000, 100_000))
        if d_run is None:
            continue
        za, zd = npz(r), npz(d_run)
        a = za["esc"].astype(np.int64)
        d = zd["esc"][:a.size].astype(np.int64)
        same = np.where(d <= 1_000_000, a == d, a > 1_000_000)
        if "assigned" in za.files:
            ca, cd = list(za["checkpoints"]), list(zd["checkpoints"])
            for T in (1_000, 10_000, 100_000, 1_000_000):
                same &= za["assigned"][:, ca.index(T)] == zd["assigned"][:a.size, cd.index(T)]
        res.append(dict(label=r["label"], eps=r["eps"], n=int(a.size), mismatches=int((~same).sum())))
    out["A_vs_D_per_orbit"] = res
    return out


# ---------------------------------------------------------------------------------------------------------- R2
def r2(rows, by):
    out = []
    for r in rows:
        if r["eps"] == 0:
            continue
        c = ctrl(by, r)
        if c is None:
            continue
        Ts = [t for t in (1e4, 1e5, 1e6, 1e7, 1e8, 1e9) if t <= r["T_max"]]
        Lv = {f"{t:.0e}": L_at(r, c, t) for t in Ts}
        dec = {}
        for t in Ts:
            if t >= 1e4:
                dec[f"{t / 10:.0e}->{t:.0e}"] = 1 - Lv[f"{t:.0e}"] / (L_at(r, c, t / 10) if t / 10 >= 1e3 else 1.0)
        out.append(dict(label=r["label"], family=r["family"], eps=r["eps"], T_max=r["T_max"], N=r["N"],
                        S_1e3=float(np.interp(1e3, r["T"], r["S"])), S0_1e3=float(np.interp(1e3, c["T"], c["S"])),
                        L=Lv, per_decade=dec, per_decade_1e3_1e6=1 - Lv["1e+06"] ** (1 / 3) if "1e+06" in Lv else None))
    return out


# ---------------------------------------------------------------------------------------------------------- R3
def _X(label, K, _cache={}):
    if not _cache:
        for c in json.load(open(os.path.join(OUT, "census.json")))["islets"]:
            _cache[c["family"] + " " + c["label"]] = c["Ki"]
    return (K - _cache[label]) * _cache[label]


def r3(rows, by):
    out = {}
    D = [r for r in rows if r["T_max"] == 1_000_000 and r["N"] == 100_000 and r["eps"] > 0]
    for fam in FAMS:
        out[fam] = {}
        for e in sorted({r["eps"] for r in D}):
            rr = [r for r in D if r["family"] == fam and r["eps"] == e and ctrl(by, r) is not None]
            if len(rr) < 2:
                continue
            res = {}
            for T in (1e4, 1e5, 1e6):
                L = np.array([L_at(r, ctrl(by, r), T) for r in rr])
                K = np.array([ki(r["label"]) for r in rr])
                no1 = np.array([r["label"] != FIRST[fam] for r in rr])
                from scipy.stats import spearmanr
                rho = spearmanr(K, L).correlation if len(L) >= 4 else None
                Xs = np.array([_X(r["label"], r["K"]) for r in rr])
                rho_X = spearmanr(Xs, L).correlation if len(L) >= 4 and np.ptp(Xs) > 0 else None
                hi = K > 40
                S0 = np.array([np.interp(1e3, ctrl(by, r)["T"], ctrl(by, r)["S"]) for r in rr])
                res[f"{T:.0e}"] = dict(n=int(len(L)), mean=float(L.mean()), spread=float((L.max() - L.min()) / L.mean()),
                                       spread_wo_first=float((L[no1].max() - L[no1].min()) / L[no1].mean()),
                                       spread_Ki_gt_40=float((L[hi].max() - L[hi].min()) / L[hi].mean()) if hi.sum() >= 2 else None,
                                       n_Ki_gt_40=int(hi.sum()),
                                       median_binomial_se=float(np.median(np.sqrt(np.clip(L * (1 - L), 0, None) / S0))),
                                       L_by_copy={r["label"]: round(float(x), 4) for r, x in zip(rr, L)},
                                       spearman_vs_Ki=None if rho is None else float(rho),
                                       spearman_vs_X=None if rho_X is None else float(rho_X),
                                       X_range=[float(Xs.min()), float(Xs.max())],
                                       first_copy=float(L[~no1][0]) if (~no1).any() else None)
            out[fam][f"{e:g}"] = res
        # per-decade decrease 1e3 -> 1e6 at eps = 0.003 ... 0.3 (paper: accelerator 8-13%, median 11%; type II up to 21%)
        dd = [1 - L_at(r, ctrl(by, r), 1e6) ** (1 / 3) for r in D if r["family"] == fam and r["eps"] >= 3e-3 and ctrl(by, r)]
        if dd:
            out[fam]["per_decade_eps_3e-3_to_0.3"] = dict(n=len(dd), min=float(min(dd)), median=float(np.median(dd)),
                                                          max=float(max(dd)))
    return out


# ---------------------------------------------------------------------------------------------------------- R4
def pooled_alpha(runs, by, T, eps_max=3.2e-3):
    labs = sorted({r["label"] for r in runs})
    pts = []
    for j, lab in enumerate(labs):
        for r in runs:
            if r["label"] != lab or not (0 < r["eps"] <= eps_max):
                continue
            c = ctrl(by, r)
            if c is None or T > r["T_max"]:
                continue
            loss = 1 - L_at(r, c, T)
            if loss > 0:
                pts.append((j, np.log10(r["eps"]), np.log10(loss)))
    J = len(labs)
    if len(pts) < J + 2:
        return None
    X = np.zeros((len(pts), J + 1))
    y = np.zeros(len(pts))
    for k, (j, le, lv) in enumerate(pts):
        X[k, j] = 1
        X[k, J] = le
        y[k] = lv
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    res = y - X @ coef
    dof = max(1, len(y) - J - 1)
    cov = (res @ res / dof) * np.linalg.pinv(X.T @ X)
    return dict(alpha=float(coef[J]), se=float(np.sqrt(cov[J, J])), n=len(y), n_copies=J)


def r4(rows, by):
    out = {}
    D = [r for r in rows if r["T_max"] == 1_000_000 and r["N"] == 100_000]
    for fam in FAMS:
        f = {}
        fr = [r for r in D if r["family"] == fam]
        sets = dict(all=fr, without_first=[r for r in fr if r["label"] != FIRST[fam]])
        if fam in PAPER_ALPHA_COPIES:
            sets["paper_copies"] = [r for r in fr if r["label"] in PAPER_ALPHA_COPIES[fam]]
        for name, rr in sets.items():
            f[name] = {f"{T:.0e}": pooled_alpha(rr, by, T) for T in (1e4, 3e4, 1e5, 3e5, 1e6)}
        Bf = [r for r in rows if r["T_max"] == 10_000_000 and r["N"] == 100_000 and r["family"] == fam]
        if Bf:
            f["B_copies"] = dict(labels=sorted({r["label"] for r in Bf}),
                                 **{f"{T:.0e}": pooled_alpha(Bf, by, T) for T in (1e5, 1e6, 3e6, 1e7)})
        Af = [r for r in rows if r["T_max"] == 100_000_000 and r["family"] == fam]
        if Af:
            f["A_copies"] = dict(labels=sorted({r["label"] for r in Af}),
                                 **{f"{T:.0e}": pooled_alpha(Af, by, T) for T in (1e5, 1e6, 1e7, 3e7, 1e8)})
        out[fam] = f
    return out


# ---------------------------------------------------------------------------------------------------------- R5
def late_rate(r, c, T1, T2):
    """1 - L(T2)/L(T1) and its binomial standard error (conditional survival of eps run and control)."""
    s1, s2 = np.interp(T1, r["T"], r["S"]), np.interp(T2, r["T"], r["S"])
    c1, c2 = np.interp(T1, c["T"], c["S"]), np.interp(T2, c["T"], c["S"])
    if s1 <= 0 or c1 <= 0 or s2 <= 0 or c2 <= 0:
        return None
    p, p0 = s2 / s1, c2 / c1
    rate = 1 - p / p0
    se = (p / p0) * np.sqrt((1 - p) / (p * s1) + (1 - p0) / (p0 * c1))
    return float(rate), float(se), float(s1 - s2)


def fit_models(eps, rate, se):
    """Weighted fits in log(rate): constant log r = A (1 parameter; the late rate does not depend on eps), power law
    log r = A + beta log eps (2 parameters; beta with its formal standard error from the weights) and the
    Nekhoroshev form log r = A - (eps0/eps)^c (3 parameters, c in [0.05, 2]); chi^2 and AIC = chi^2 + 2 k."""
    from scipy.optimize import least_squares
    e, r, s = np.asarray(eps), np.asarray(rate), np.asarray(se)
    ok = (r > 0) & (s > 0)
    e, r, s = e[ok], r[ok], s[ok]
    if len(e) < 4:
        return None
    y = np.log(r)
    sy = s / r
    X = np.stack([np.ones_like(e), np.log(e)], axis=1)
    W = 1 / sy ** 2
    c0_ = float(np.sum(W * y) / np.sum(W))
    chi_c = float(np.sum(W * (y - c0_) ** 2))
    cov = np.linalg.inv(X.T @ (W[:, None] * X))
    cp = cov @ (X.T @ (W * y))
    chi_p = float(np.sum(W * (y - X @ cp) ** 2))
    best = None
    for c0 in (0.2, 0.5, 1.0):
        for le0 in (-6, -4, -2):
            f = least_squares(lambda p: (y - (p[0] - (np.exp(p[1]) / e) ** p[2])) / sy, [y.max(), le0, c0],
                              bounds=([-50, -30, 0.05], [50, 5, 2.0]))
            if best is None or f.cost < best.cost:
                best = f
    chi_n = float(2 * best.cost)
    return dict(n=int(len(e)), eps_range=[float(e.min()), float(e.max())],
                constant=dict(rate=float(np.exp(c0_)), chi2=chi_c, aic=chi_c + 2),
                power=dict(beta=float(cp[1]), beta_se=float(np.sqrt(cov[1, 1])), chi2=chi_p, aic=chi_p + 4),
                nekhoroshev=dict(A=float(np.exp(best.x[0])), eps0=float(np.exp(best.x[1])), c=float(best.x[2]),
                                 chi2=chi_n, aic=chi_n + 6))


_TB = {}


def beat_period(label, K, eps):
    """Central beat period q / |nu_s - nu_a| (steps) at (K, eps) -- phase3_freq.central_beat."""
    key = (label, round(K, 12), eps)
    if key not in _TB:
        from phase3_census import islets
        from phase3_freq import central_beat
        isl = next(s for s in islets() if s["family"] + " " + s["label"] == label)
        _TB[key] = isl["q"] / central_beat(isl, K, eps)[2]
    return _TB[key]


def r5(rows, by):
    """Late loss per decade, (a) at fixed T (1e5 -> 1e6 -> ... -> T_max) and (b) at fixed T / T_b (decades
    [10, 100], [100, 1000], [1000, 1e4] T_b inside [1e3, T_max]): at fixed T a small eps is still in the main
    exchange phase (T_b ~ 6/eps steps) while a large eps is deep in the tail, so (b) compares like with like."""
    out = {}
    for r in rows:
        if r["T_max"] < 100_000_000 or r["eps"] == 0:
            continue
        c = ctrl(by, r)
        if c is None:
            continue
        d = out.setdefault(r["label"] + f"|{r['T_max']}", dict(label=r["label"], T_max=r["T_max"], N=r["N"], rows=[]))
        Tb = beat_period(r["label"], r["K"], r["eps"])
        rec = dict(eps=r["eps"], T_b=Tb)
        T1 = 1e5
        while T1 * 10 <= r["T_max"]:
            lr = late_rate(r, c, T1, 10 * T1)
            if lr is not None:
                rec[f"{T1:.0e}->{10 * T1:.0e}"] = dict(rate=lr[0], se=lr[1], n_lost=lr[2])
            T1 *= 10
        for k in (1, 2, 3):
            T1, T2 = 10 ** k * Tb, 10 ** (k + 1) * Tb
            if T1 >= 1e3 and T2 <= r["T_max"]:
                lr = late_rate(r, c, T1, T2)
                if lr is not None:
                    rec[f"Tb1e{k}->Tb1e{k + 1}"] = dict(rate=lr[0], se=lr[1], n_lost=lr[2], T1=T1, T2=T2)
        d["rows"].append(rec)
    for d in out.values():
        d["rows"].sort(key=lambda x: x["eps"])
        d["fits"] = {}
        for key in {k for x in d["rows"] for k in x if "->" in k}:
            sel = [x for x in d["rows"] if key in x and x["eps"] <= 0.0101]
            fm = fit_models([x["eps"] for x in sel], [x[key]["rate"] for x in sel], [x[key]["se"] for x in sel])
            if fm:
                d["fits"][key] = fm
    return out


# ---------------------------------------------------------------------------------------------------------- R6
def r6(rows, by):
    from leakage_mechanism import _spread
    out = {}
    A = [r for r in rows if r["T_max"] == 100_000_000 and r["eps"] > 0]
    for lab in sorted({r["label"] for r in A}):
        rr = []
        for r in sorted([x for x in A if x["label"] == lab], key=lambda x: x["eps"]):
            c = ctrl(by, r)
            if c is None:
                continue
            ell = 1 - r["S"] / c["S"]
            rr.append(dict(eps=r["eps"], T=r["T"], ell=ell))
        def half_time(x, T_ref):
            """first T at which ell reaches half of ell(T_ref) (interpolated linearly in ln T)"""
            e_ref = float(np.interp(T_ref, x["T"], x["ell"]))
            if e_ref <= 0:
                return None
            k = np.flatnonzero(x["ell"] >= 0.5 * e_ref)
            if not k.size:
                return None
            j = k[0]
            if j == 0:
                return float(x["T"][0])
            a, b = x["ell"][j - 1], x["ell"][j]
            return float(np.exp(np.log(x["T"][j - 1]) + (0.5 * e_ref - a) / (b - a) * np.log(x["T"][j] / x["T"][j - 1])))

        K_run = next(r["K"] for r in A if r["label"] == lab)
        th, th6 = [], []
        for x in rr:
            t, t6 = half_time(x, x["T"][-1]), half_time(x, 1e6)
            Tb = beat_period(lab, K_run, x["eps"])
            if t is not None:
                th.append((x["eps"], t, t / Tb))
            if t6 is not None:
                th6.append((x["eps"], t6, t6 / Tb))
        small = [(e, t) for e, t, _ in th if e <= 3.2e-3]
        slope = float(np.polyfit(np.log10([e for e, _ in small]), np.log10([t for _, t in small]), 1)[0]) if len(small) >= 3 else None
        small6 = [(e, t) for e, t, _ in th6 if e <= 3.2e-3]
        slope6 = float(np.polyfit(np.log10([e for e, _ in small6]), np.log10([t for _, t in small6]), 1)[0]) if len(small6) >= 3 else None
        # share of the loss up to T_ref that occurs after T = 1e3: 1 - ell(1e3) / ell(T_ref), T_ref = 1e6 and 1e8
        share = [(x["eps"], float(1 - np.interp(1e3, x["T"], x["ell"]) / np.interp(1e6, x["T"], x["ell"])),
                  float(1 - np.interp(1e3, x["T"], x["ell"]) / x["ell"][-1])) for x in rr]
        # two-factor collapse on eps <= 3.16e-3 with T from 10 to 1e8; b up to 3 (with b <= 1.6 the range of good b
        # reached the edge of the grid for two islets)
        rows_c = [dict(eps=x["eps"], T=x["T"], ell=np.maximum(x["ell"], 1e-12)) for x in rr if x["eps"] <= 3.2e-3]
        best, table = None, {}
        if len(rows_c) >= 4:
            for b in np.round(np.arange(0.3, 3.01, 0.05), 2):
                lo = max(x["T"][0] * x["eps"] ** b for x in rows_c)
                hi = min(x["T"][-1] * x["eps"] ** b for x in rows_c)
                if hi <= lo:
                    continue
                grid = np.logspace(np.log10(lo), np.log10(hi), 16)
                for a in np.round(np.arange(0.0, 1.21, 0.05), 2):
                    s, n = _spread(rows_c, a, b, grid)
                    table[(float(a), float(b))] = s
                    if best is None or s < best[0]:
                        best = (s, float(a), float(b))
        # T_half: half of ell(T_max = 1e8); T_half_1e6: half of ell(1e6) (the paper's earlier definition, runs to
        # 1e6); entries (eps, T_half in steps, T_half / T_b)
        res = dict(T_half=th, T_half_slope_eps_le_3e3=slope, T_half_1e6=th6, T_half_1e6_slope_eps_le_3e3=slope6,
                   share_after_1e3=share)
        if best:
            near = [k for k, s in table.items() if s <= 1.1 * best[0]]
            res.update(collapse_best=dict(a=best[1], b=best[2], spread=best[0]),
                       a_range_10pct=[min(k[0] for k in near), max(k[0] for k in near)],
                       b_range_10pct=[min(k[1] for k in near), max(k[1] for k in near)],
                       spread_a05_b1=table.get((0.5, 1.0)))
        out[lab] = res
    return out


# ---------------------------------------------------------------------------------------------------------- R7
def r7(rows):
    return [dict(label=r["label"], eps=r["eps"], T_max=r["T_max"], n=r.get("n_classified"),
                 frac_regular=r.get("frac_regular"), steps=r.get("classify_steps"))
            for r in rows if "frac_regular" in r]


def figures(rows, by, rep):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    MARK = ["o", "s", "^", "D", "v", "P", "X", "*", "h", "<", ">", "p", "H", "d", "8", "1"]
    A = [r for r in rows if r["T_max"] >= 100_000_000 and r["eps"] > 0]
    labs = sorted({r["label"] for r in A})
    if labs:
        fig, axes = plt.subplots(1, len(labs), figsize=(4.6 * len(labs), 4.2), squeeze=False)
        cmap = plt.get_cmap("viridis")
        for ax, lab in zip(axes[0], labs):
            rr = sorted([r for r in A if r["label"] == lab], key=lambda x: (x["eps"], x["T_max"]))
            es = sorted({r["eps"] for r in rr})
            for r in rr:
                c = ctrl(by, r)
                if c is None:
                    continue
                T, L = Lcurve(r, c)
                k = es.index(r["eps"])
                ax.semilogx(T, L, lw=1.4 if r["T_max"] > 1e8 else 0.9, color=cmap(k / max(1, len(es) - 1)),
                            ls="-" if r["T_max"] == 100_000_000 else "--",
                            label=f"ε = {r['eps']:g}" + (" (1e9)" if r["T_max"] > 1e8 else ""))
            ax.set_title(lab, fontsize=9)
            ax.set_xlabel("T (steps)")
            ax.set_ylabel("L(T)")
            ax.grid(alpha=0.3, which="both")
            ax.legend(fontsize=5, ncol=2)
        plt.tight_layout()
        plt.savefig(os.path.join(OUT, "p3_leak_long.png"), dpi=130)
        plt.close(fig)
    if rep.get("R5"):
        fig, axes = plt.subplots(1, max(1, len(rep["R5"])), figsize=(4.6 * max(1, len(rep["R5"])), 4.2), squeeze=False)
        for ax, (key, d) in zip(axes[0], sorted(rep["R5"].items())):
            for k, iv in enumerate(sorted({kk for x in d["rows"] for kk in x if "->" in kk})):
                pts = [(x["eps"], x[iv]["rate"], x[iv]["se"]) for x in d["rows"] if iv in x and x[iv]["rate"] > 0]
                if not pts:
                    continue
                e, r_, s = map(np.array, zip(*pts))
                ax.errorbar(e, r_, yerr=s, fmt=MARK[k] + "-", ms=4, lw=0.8, capsize=2, label=iv)
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_title(f"{d['label']} (T_max = {d['T_max']:.0e})", fontsize=9)
            ax.set_xlabel("ε")
            ax.set_ylabel("loss per decade 1 - L(10T)/L(T)")
            ax.grid(alpha=0.3, which="both")
            ax.legend(fontsize=7)
        plt.tight_layout()
        plt.savefig(os.path.join(OUT, "p3_leak_rate.png"), dpi=130)
        plt.close(fig)
    D = [r for r in rows if r["T_max"] == 1_000_000 and r["N"] == 100_000 and r["eps"] > 0]
    if D:
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
        for ax, fam in zip(axes, FAMS):
            es = sorted({r["eps"] for r in D if r["family"] == fam})
            for k, e in enumerate(es):
                rr = sorted([r for r in D if r["family"] == fam and r["eps"] == e and ctrl(by, r)], key=lambda r: ki(r["label"]))
                if not rr:
                    continue
                ax.plot([ki(r["label"]) for r in rr], [L_at(r, ctrl(by, r), 1e6) for r in rr], MARK[k] + "-", ms=4, lw=0.8,
                        label=f"ε = {e:g}")
            ax.set_title(f"{fam}: L(10⁶) of every copy", fontsize=9)
            ax.set_xlabel("K_i")
            ax.set_ylabel("L(10⁶)")
            ax.grid(alpha=0.3)
            ax.legend(fontsize=7, ncol=2)
        plt.tight_layout()
        plt.savefig(os.path.join(OUT, "p3_leak_copies.png"), dpi=130)
        plt.close(fig)


def main():
    rows, by = load()
    rep = dict(n_runs=len(rows), groups={g: sum(1 for r in rows if (r["T_max"], r["N"]) == k) for g, k in
                                         (("D", (1_000_000, 100_000)), ("B", (10_000_000, 100_000)),
                                          ("A", (100_000_000, 50_000)), ("C", (1_000_000_000, 10_000)))})
    rep["R1"] = r1(rows, by)
    rep["R2"] = r2(rows, by)
    rep["R3"] = r3(rows, by)
    rep["R4"] = r4(rows, by)
    rep["R5"] = r5(rows, by)
    rep["R6"] = r6(rows, by)
    rep["R7"] = r7(rows)
    json.dump(rep, open(REPORT, "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    figures(rows, by, rep)
    print(json.dumps(dict(groups=rep["groups"], R1={k: (v if not isinstance(v, list) else
                                                         dict(n=len(v), mismatches=sum(x["mismatches"] for x in v)))
                                                     for k, v in rep["R1"].items()}), indent=1))
    for fam, f in rep["R3"].items():
        print(fam, "per decade (1e3->1e6, eps 3e-3..0.3):", f.get("per_decade_eps_3e-3_to_0.3"))
        for e, v in f.items():
            if e.startswith("per_"):
                continue
            print(f"   eps {e:>6}: " + "; ".join(f"T={T}: L mean {x['mean']:.3f}, spread {x['spread']:.3f} "
                                                f"(w/o first {x['spread_wo_first']:.3f}), rho(K_i) {x['spearman_vs_Ki']}"
                                                for T, x in v.items()))
    for fam, f in rep["R4"].items():
        for name, v in f.items():
            print(f"alpha {fam:12s} {name:14s}: " + "  ".join(
                f"{T}: {x['alpha']:.3f}±{x['se']:.3f} ({x['n_copies']})" for T, x in v.items() if isinstance(x, dict) and x))
    for key, d in rep["R5"].items():
        print("late rate", key, json.dumps(d["fits"]))
    for lab, d in rep["R6"].items():
        print("time scale", lab, {k: v for k, v in d.items() if k not in ("T_half", "T_half_1e6", "share_after_1e3")})
    for x in rep["R7"]:
        print("survivors", x)


if __name__ == "__main__":
    main()
