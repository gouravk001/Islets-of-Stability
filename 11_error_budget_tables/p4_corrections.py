"""
Phase 4 (pre-submission), item C: power-law exponents with the leading finite-K correction.

Why: the plain fits of Tables 2 and 3 (log Y = b log K_i + c) give exponents that deviate from the predicted integers by
more than their own (stat + syst) errors in most 4D cases; the text attributes this to the smallest copies. The scaling
argument (Sect. 7) says more: near each family's central orbit the map is a rescaled copy whose higher-order terms are
of relative order n^-2 ~ K^-2 (accelerator modes: p' = p + 2 pi n (cos phi - 1) - K_eff sin phi with phi ~ 1/n; the
exact accelerator window K_i dK = 16 K_i / (K_i + K_f) = 8 (1 - 4/K_i^2 + ...); type I K_i dK = 2.008, 2.003, 2.001
for K_i = 9.2, 15.6, 21.9, i.e. a correction ~0.7 / K_i^2). The natural model is therefore
        log10 Y = b log10 K_i + c + d / K_i^2,
fitted by unweighted least squares (as the plain fits); b is the exponent, its statistical error the standard error
from the residuals (N - 3 degrees of freedom). The systematic contributions are recomputed with the same model from
the same alternative data sets as the plain ones:
  2D  settings: spread over base / 3e4 leak-test iterations / 800^2 grid (systematics_v2_2d.jsonl, report subsets);
      sampling: every second K sample dropped (V, 1%-area length) or the largest sample on the two interleaved
      half-grids (max A), as in systematics_budget.py;
  4D  phase1_final.py with its fit replaced by this model (sampling: interleaved half-grids / every second sample;
      time: T = 3e4 against 1e4), so every definition is the one of Table 3.
Window exponents are exact (no systematic part). Output: results/coupled_maps_4D/p4_corrections.json.

    python p4_corrections.py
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
import islet_census as ic  # noqa: E402
import phase1_final as P  # noqa: E402
import systematics_budget as SB  # noqa: E402
import systematics_v2 as SV  # noqa: E402

OUT = R4D
P1 = R2D
TYPE1 = "type I (period 4)"
FAM2D = (TYPE1, "type II (period 2)", "accelerator (period 1)", "accelerator doubled (period 2)")


def fitc(K, Y):
    """b, se(b) of log10 Y = b log10 K + c + d K^-2 (unweighted; se from the residuals with N - 3 dof)."""
    K, Y = np.asarray(K, float), np.asarray(Y, float)
    A = np.c_[np.log10(K), np.ones_like(K), K ** -2.0]
    y = np.log10(Y)
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    r = y - A @ coef
    dof = len(K) - 3
    s2 = float(r @ r) / dof
    cov = s2 * np.linalg.inv(A.T @ A)
    return float(coef[0]), float(np.sqrt(cov[0, 0]))


def fitc_full(K, Y):
    K, Y = np.asarray(K, float), np.asarray(Y, float)
    A = np.c_[np.log10(K), np.ones_like(K), K ** -2.0]
    coef, *_ = np.linalg.lstsq(A, np.log10(Y), rcond=None)
    return [float(c) for c in coef]


def fit0(K, Y):
    K, Y = np.asarray(K, float), np.asarray(Y, float)
    (s, _), cov = np.polyfit(np.log10(K), np.log10(Y), 1, cov=True)
    return float(s), float(np.sqrt(cov[0, 0]))


def entry(b, se, theory, settings=None, sampling=None, time=None, d=None, plain=None):
    syst = float(np.hypot(np.hypot(settings or 0.0, sampling or 0.0), time or 0.0))
    comb = float(np.hypot(se, syst))
    return dict(value=b, stat=se, settings=settings, sampling=sampling, time=time, syst=syst, theory=theory,
                dev=b - theory, dev_over_err=(abs(b - theory) / comb) if comb > 0 else None, d_coef=d, plain=plain)


# --------------------------------------------------------------------------------------------------- 2D
def settings_2d():
    """systematics_v2.report (2D part) with the corrected fit: per-setting exponents and their spread."""
    d = {f"{r['family']}|{r['Ki']:.6f}": r for r in json.load(open(os.path.join(P1, "islets_final.json")))
         if r.get("family") in FAM2D and r.get("A_curve")}
    meas = {}
    for line in open(SV.F2D):
        x = json.loads(line)
        meas.setdefault((x["key"], x["max_iter"], x["n_grid"]), {})[round(x["K"], 12)] = x["A"]
    names = {(10000, 400): "base", (30000, 400): "3e4 it.", (10000, 800): "800^2"}
    out = {}
    for fam in FAM2D:
        keys = [k for k in d if k.startswith(fam + "|")]
        res = {}
        for st, nm in names.items():
            Ki, mA, V, L = [], [], [], []
            for key in keys:
                r = d[key]
                pts = meas.get((key, *st), {})
                sub = SV.subset_2d(r)
                if not all(round(k, 12) in pts for k in sub):
                    continue
                Ks = np.array([r["Ki"]] + sub + [r["Kf"]])
                As = np.array([0.0] + [pts[round(k, 12)] for k in sub] + [0.0])
                Ki.append(r["Ki"]); mA.append(As.max()); V.append(np.trapezoid(As, Ks))
                L.append(ic.length_from_area(np.c_[Ks, As]))
            if len(Ki) >= 4:
                res[nm] = dict(n=len(Ki), maxA=fitc(Ki, mA)[0], V=fitc(Ki, V)[0], dK1pct=fitc(Ki, L)[0])
        out[fam] = {q: float(max(v[q] for v in res.values()) - min(v[q] for v in res.values())) for q in ("maxA", "V", "dK1pct")} \
            if len(res) == 3 else None
    return out


def half_grid_max_c(rows, slope):
    Ki = [r["Ki"] for r in rows]
    ev, od = [], []
    for r in rows:
        A = [a for _, a in sorted(r["A_curve"])[1:-1]]
        ev.append(max(A[0::2])); od.append(max(A[1::2]))
    return max(abs(fitc(Ki, ev)[0] - slope), abs(fitc(Ki, od)[0] - slope))


def rows_2d(fam):
    fin = json.load(open(os.path.join(P1, "islets_final.json")))
    return sorted([r for r in fin if r.get("family") == fam and r.get("maxA", 0) > 0], key=lambda r: r["Ki"])


def block_2d(rows, sett):
    Ki = [r["Ki"] for r in rows]
    thinned = [SB.thin(sorted(r["A_curve"]), lambda k, r=r: SB.grid_index(r, k)) for r in rows]
    V_t = [np.trapezoid([a for _, a in c], [k for k, _ in c]) for c in thinned]
    L_t = [ic.length_from_area(np.array(c)) for c in thinned]
    res = {}
    for q, key, Yt, th in (("dK_1pct", "dK_1pct", L_t, -1), ("maxA", "maxA", None, -2), ("V", "V", V_t, -3)):
        Y = [r[key] for r in rows]
        b, se = fitc(Ki, Y)
        samp = abs(fitc(Ki, Yt)[0] - b) if Yt is not None else half_grid_max_c(rows, b)
        st = (sett or {}).get({"dK_1pct": "dK1pct", "maxA": "maxA", "V": "V"}[q])
        res[q] = entry(b, se, th, settings=st, sampling=float(samp), d=fitc_full(Ki, Y)[2], plain=fit0(Ki, Y)[0])
    return res


def two_d():
    sett = settings_2d()
    out = {}
    for fam in FAM2D:
        rows = rows_2d(fam)
        res = block_2d(rows, sett[fam])
        Ki = [r["Ki"] for r in rows]
        if fam == TYPE1:
            dk = [(2 * np.floor((k / np.pi - 1) / 2) + 3) * np.pi - k for k in Ki]
            b, se = fitc(Ki, dk)
            res["dK_main"] = entry(b, se, -1, d=fitc_full(Ki, dk)[2], plain=fit0(Ki, dk)[0])
        if fam == "type II (period 2)":
            dk = [r["Kf"] - r["Ki"] for r in rows]
            b, se = fitc(Ki, dk)
            res["dK_window"] = entry(b, se, -1, d=fitc_full(Ki, dk)[2], plain=fit0(Ki, dk)[0])
        res["n"] = len(rows)
        res["Ki_range"] = [min(Ki), max(Ki)]
        out[f"2D {fam}"] = res
    # K_i <= 500: the paper's copies and the measured new copies (every fourth beyond K = 100)
    fin = json.load(open(os.path.join(P1, "islets_final.json")))
    new = [r for r in json.load(open(os.path.join(P1, "islets_ext500_measured.json"))) if not r.get("paper")]
    ext = json.load(open(os.path.join(P1, "islets_ext500.json")))
    for fam in (TYPE1, "type II (period 2)"):
        rows = sorted([r for r in fin if r.get("family") == fam and r.get("maxA", 0) > 0]
                      + [r for r in new if r["family"] == fam], key=lambda r: r["Ki"])
        res = block_2d(rows, sett[fam])
        # windows of all copies 9 <= K_i <= 500 (census copies + continuation)
        allc = sorted([r for r in fin if r.get("family") == fam] + [r for r in ext if r["family"] == fam and r["Ki"] > 100],
                      key=lambda r: r["Ki"])
        Kw = np.array([r["Ki"] for r in allc])
        if fam == TYPE1:
            dk = np.array([(2 * np.floor((k / np.pi - 1) / 2) + 3) * np.pi - k for k in Kw])
        else:
            dk = np.array([r["Kf"] - r["Ki"] for r in allc])
        sel = (Kw >= 9) & (Kw <= 500)
        b, se = fitc(Kw[sel], dk[sel])
        res["window"] = entry(b, se, -1, d=fitc_full(Kw[sel], dk[sel])[2], plain=fit0(Kw[sel], dk[sel])[0])
        res["window"]["n"] = int(sel.sum())
        res["n"] = len(rows)
        out[f"2D ext500 {fam}"] = res
    return out


# --------------------------------------------------------------------------------------------------- 4D
def four_d():
    plain = {"sync": P.sync(), "full": P.full()}
    P.fit = fitc                        # phase1_final looks up `fit` at call time
    corr = {"sync": P.sync(), "full": P.full()}
    cen = [c for c in json.load(open(os.path.join(OUT, "census.json")))["islets"] if c.get("window")]
    out = {}
    for kind in ("sync", "full"):
        for fam in ("accelerator", "type II", "type I"):
            c, p = corr[kind][fam], plain[kind][fam]
            Ki = np.array(c["Ki"])
            res = {}
            m = c["maxV4"]
            res["maxV4"] = entry(m["value"], m["stat"], -4, sampling=m["sampling"], time=m["time"],
                                 d=fitc_full(Ki, c["tenx"])[2] if kind == "sync" else None, plain=p["maxV4"]["value"])
            v = c["V5"]
            res["V5"] = entry(v["value"], v["stat"], -5, sampling=v["sampling"], time=v["time"], plain=p["V5"]["value"])
            if kind == "sync":
                res["maxV4_regular_1e6"] = entry(c["Vreg_1e6"]["slope"], c["Vreg_1e6"]["se"], -4,
                                                 plain=p["Vreg_1e6"]["slope"])
                rows = sorted([x for x in cen if x["family"] == fam], key=lambda x: x["Ki"])
                Kw = [x["Ki"] for x in rows]
                dk = [x["window"]["Kf"] - x["window"]["Ki"] for x in rows]
                b, se = fitc(Kw, dk)
                res["dK"] = entry(b, se, -1, d=fitc_full(Kw, dk)[2], plain=fit0(Kw, dk)[0])
            res["n"] = len(Ki)
            out[f"4D {kind} {fam}"] = res
    return out


def main():
    out = dict(model="log10 Y = b log10 K_i + c + d K_i^-2 (unweighted least squares)")
    out.update(two_d())
    out.update(four_d())
    worst = []
    print(f"{'exponent':52s} {'plain':>8s} {'corrected':>10s} {'stat':>7s} {'syst':>7s} {'theory':>6s} {'|dev|/err':>9s}")
    for k, v in out.items():
        if not isinstance(v, dict):
            continue
        for q, e in v.items():
            if not isinstance(e, dict) or "value" not in e:
                continue
            print(f"{k + ' ' + q:52s} {e['plain']:8.4f} {e['value']:10.4f} {e['stat']:7.4f} {e['syst']:7.4f} {e['theory']:6d} "
                  f"{(e['dev_over_err'] if e['dev_over_err'] is not None else float('nan')):9.2f}")
            worst.append((e["dev_over_err"] or 0.0, k + " " + q))
    out["largest dev_over_err"] = sorted(worst)[-5:]
    json.dump(out, open(os.path.join(OUT, "p4_corrections.json"), "w"), indent=1)
    print("wrote results/coupled_maps_4D/p4_corrections.json")


if __name__ == "__main__":
    main()
