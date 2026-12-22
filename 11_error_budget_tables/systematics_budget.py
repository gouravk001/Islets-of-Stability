"""
Error budget of every exponent in the paper's Tables 2 (2D) and 3 (4D): statistical error of the fit and two measured
systematic contributions,
  settings : spread (largest minus smallest exponent) over the base leak-test settings and two alternatives
             (systematics_v2_report.json: 2D 3e4 iterations / 800^2 grid; 4D box 2.0 / T = 3e4),
  sampling : change of the exponent when every second K sample is dropped (refinement points near the peak kept),
             an estimate of the discretization error of the trapezoid V = int A dK (or V5 = int V4 dK) and of the
             interpolated 1%-area length; maxima are not affected (they come from the refined samples).
             Since 2026-11-29 (Phase 1, RESULTS_REGISTRY.md B7) the 2D maxima get the test used for the 4D maxima:
             the larger change of the max A exponent when the largest sample is taken on either of the two
             interleaved half-grids of all samples (refinement points included) -- `half_grid_max`.
The systematic uncertainty quoted is the quadrature sum of the two contributions.

    python systematics_budget.py        # -> phase3_results/systematics_budget.json
"""
import os, sys  # noqa: E401  -- repository paths, see project_paths.py at the repository root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from project_paths import R2D, R4D  # noqa: E402,F401
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
import islet_census as ic  # noqa: E402

P1 = R2D
OUT = R4D
TYPE1 = "type I (period 4)"


def fit(x, y):
    x, y = np.log10(np.asarray(x, float)), np.log10(np.asarray(y, float))
    (s, _), cov = np.polyfit(x, y, 1, cov=True)
    return float(s), float(np.sqrt(cov[0, 0]))


def grid_index(r, k):
    """Index of K on the record's sampling grid, or None for a refinement point."""
    if r["family"] == TYPE1 and (r.get("A_grid") or r.get("grid") or "").startswith("X = j/60"):
        j = (k - r["Ki"]) * r["Ki"] * 60
    else:
        j = (k - r["Ki"]) / (r["Kf"] - r["Ki"]) * 120
    return int(round(j)) if abs(j - round(j)) < 1e-6 else None


def thin(curve, idx_of):
    """Keep the ends, every refinement point and the even-index grid points."""
    keep = [n for n, (k, _) in enumerate(curve) if n in (0, len(curve) - 1) or idx_of(k) is None or idx_of(k) % 2 == 0]
    return [curve[n] for n in keep]


def half_grid_max(rows, slope):
    """larger change of the max A exponent when the largest sample is taken on the even or the odd interleaved
    half-grid of all interior samples (refinement points included)"""
    Ki = [r["Ki"] for r in rows]
    ev, od = [], []
    for r in rows:
        A = [a for _, a in sorted(r["A_curve"])[1:-1]]
        ev.append(max(A[0::2])); od.append(max(A[1::2]))
    return max(abs(fit(Ki, ev)[0] - slope), abs(fit(Ki, od)[0] - slope))


def budget_2d(settings):
    fin = json.load(open(os.path.join(P1, "islets_final.json")))
    fits = json.load(open(os.path.join(P1, "fits.json")))
    out = {}
    for fam in (TYPE1, "type II (period 2)", "accelerator (period 1)", "accelerator doubled (period 2)"):
        rows = sorted([r for r in fin if r.get("family") == fam and r.get("maxA", 0) > 0], key=lambda r: r["Ki"])
        Ki = [r["Ki"] for r in rows]
        thinned = [thin(sorted(r["A_curve"]), lambda k, r=r: grid_index(r, k)) for r in rows]
        V_t = [np.trapezoid([a for _, a in c], [k for k, _ in c]) for c in thinned]
        L_t = [ic.length_from_area(np.array(c)) for c in thinned]
        sp = (settings.get(f"2D {fam}") or {}).get("spread") or {}
        res = {}
        for q, key, Yt in (("dK_1pct", "dK_1pct", L_t), ("maxA", "maxA", None), ("V", "V", V_t)):
            f = fits[fam][key]
            samp = abs(fit(Ki, Yt)[0] - f["slope"]) if Yt is not None else half_grid_max(rows, f["slope"])
            sett = sp.get({"dK_1pct": "dK1pct", "maxA": "maxA", "V": "V"}[q])
            res[q] = dict(value=f["slope"], stat=f["se"], settings=sett, sampling=float(samp),
                          syst=float(np.hypot(sett or 0.0, samp)))
        if fam == TYPE1:
            res["dK_main"] = dict(value=fits[fam]["dK_main"]["slope"], stat=fits[fam]["dK_main"]["se"], settings=0.0,
                                  sampling=0.0, syst=0.0, note="central-orbit window (exact)")
        out[f"2D {fam}"] = res
    return out


def budget_4d(settings):
    cen = [c for c in json.load(open(os.path.join(OUT, "census.json")))["islets"] if c.get("window")]
    fr = json.load(open(os.path.join(OUT, "full_report.json")))["islets"]
    out = {}
    for fam in ("accelerator", "type II", "type I"):
        rows = sorted([c for c in cen if c["family"] == fam], key=lambda c: c["Ki"])
        Ki, V5, V5t, mV, dK = [], [], [], [], []
        for c in rows:
            cur = sorted(c["curve"])
            Ks = np.array([c["window"]["Ki"]] + [k for k, _ in cur] + [c["window"]["Kf"]])
            Vs = np.array([0.0] + [v for _, v in cur] + [0.0])
            kp = int(np.argmin(np.abs(Ks - c["K_peak"])))
            keep = [n for n in range(len(Ks)) if n in (0, len(Ks) - 1, kp) or n % 2 == 0]
            Ki.append(c["Ki"]); V5.append(np.trapezoid(Vs, Ks)); V5t.append(np.trapezoid(Vs[keep], Ks[keep]))
            mV.append(c["maxV"]); dK.append(c["window"]["Kf"] - c["window"]["Ki"])
        sp = (settings.get(f"4D sync {fam}") or {}).get("spread") or {}
        s5, e5 = fit(Ki, V5)
        sm, em = fit(Ki, mV)
        sd, ed = fit(Ki, dK)
        samp5 = abs(fit(Ki, V5t)[0] - s5)
        out[f"4D sync {fam}"] = dict(
            dK=dict(value=sd, stat=ed, settings=0.0, sampling=0.0, syst=0.0, note="exact 4D window"),
            maxV4=dict(value=sm, stat=em, settings=sp.get("maxV"), sampling=0.0, syst=float(sp.get("maxV") or 0.0)),
            V5=dict(value=s5, stat=e5, settings=sp.get("V5"), sampling=float(samp5),
                    syst=float(np.hypot(sp.get("V5") or 0.0, samp5))))
        # full islets
        frows = sorted([r for r in fr.values() if r["family"] == fam], key=lambda r: r["Ki"])
        Kf_ = [r["Ki"] for r in frows]
        V5f, V5ft = [], []
        for r in frows:
            cu = np.array(r["curve"])
            kp = int(np.argmax(cu[:, 1]))
            keep = [n for n in range(len(cu)) if n in (0, len(cu) - 1, kp) or n % 2 == 0]
            V5f.append(np.trapezoid(cu[:, 1], cu[:, 0])); V5ft.append(np.trapezoid(cu[keep, 1], cu[keep, 0]))
        fs = (settings.get(f"full {fam}") or {}).get("slopes") or {}
        sl = [fs[k]["maxV"] for k in ("base", "box2", "T3e4") if k in fs]
        sett_full = float(max(sl) - min(sl)) if len(sl) == 3 else None
        smf, emf = fit(Kf_, [r["maxV_curve"] for r in frows])
        s5f, e5f = fit(Kf_, V5f)
        samp5f = abs(fit(Kf_, V5ft)[0] - s5f)
        out[f"4D full {fam}"] = dict(
            maxV4=dict(value=smf, stat=emf, settings=sett_full, sampling=0.0, syst=float(sett_full or 0.0),
                       note="settings spread from the base re-run, box 2.0 and T = 3e4 at each islet's maximum"),
            V5=dict(value=s5f, stat=e5f, settings=None, sampling=float(samp5f), syst=float(samp5f),
                    note="leak-test settings not varied along the full-islet curves; sampling part only"))
    return out


def budget_ext500(settings):
    """Types I and II over 9 <= K_i <= 500: the paper's copies (islets_final.json; type I on the common grid) and the
    measured new copies (every fourth beyond K = 100; 03_2D_types_I_II_up_to_K500/extend_to_500.py measure). The settings contribution is
    the one measured for K_i <= 97; the sampling contribution is recomputed for the extended set. Window exponents
    (all copies, exact windows) from ext500_windows_report.json."""
    fin = json.load(open(os.path.join(P1, "islets_final.json")))
    new = [r for r in json.load(open(os.path.join(P1, "islets_ext500_measured.json"))) if not r.get("paper")]
    win = json.load(open(os.path.join(P1, "ext500_windows_report.json")))
    out = {}
    for fam, wkey in ((TYPE1, "type I central window | 9 <= K_i <= 500"),
                      ("type II (period 2)", "type II window | 9 <= K_i <= 500")):
        rows = sorted([r for r in fin if r.get("family") == fam and r.get("maxA", 0) > 0]
                      + [r for r in new if r["family"] == fam], key=lambda r: r["Ki"])
        Ki = [r["Ki"] for r in rows]
        thinned = [thin(sorted(r["A_curve"]), lambda k, r=r: grid_index(r, k)) for r in rows]
        sp = (settings.get(f"2D {fam}") or {}).get("spread") or {}
        res = {}
        for q, Y, Yt in (("dK_1pct", [r["dK_1pct"] for r in rows], [ic.length_from_area(np.array(c)) for c in thinned]),
                         ("maxA", [r["maxA"] for r in rows], None),
                         ("V", [r["V"] for r in rows], [np.trapezoid([a for _, a in c], [k for k, _ in c]) for c in thinned])):
            s, e = fit(Ki, Y)
            samp = abs(fit(Ki, Yt)[0] - s) if Yt is not None else half_grid_max(rows, s)
            sett = sp.get({"dK_1pct": "dK1pct", "maxA": "maxA", "V": "V"}[q])
            res[q] = dict(value=s, stat=e, settings=sett, sampling=float(samp), syst=float(np.hypot(sett or 0.0, samp)),
                          n=len(rows), note="settings contribution measured for K_i <= 97")
        w = win[wkey]
        res["window"] = dict(value=w["slope"], stat=w["se"], settings=0.0, sampling=0.0, syst=0.0, n=w["n"],
                             note="exact windows, all copies")
        out[f"2D ext500 {fam}"] = res
    return out


def main():
    settings = json.load(open(os.path.join(OUT, "systematics_v2_report.json")))
    out = dict(budget_2d(settings), **budget_4d(settings), **budget_ext500(settings))
    out["_definition"] = __doc__.strip()
    json.dump(out, open(os.path.join(OUT, "systematics_budget.json"), "w"), indent=1)
    fmt = lambda x: "  --  " if x is None else f"{x:.4f}"  # noqa: E731
    print(f"{'exponent':44s} {'value':>8s} {'stat':>7s} {'settings':>8s} {'sampling':>8s} {'syst':>7s}")
    for k, v in out.items():
        if k.startswith("_"):
            continue
        for q, e in v.items():
            print(f"{k + ' ' + q:44s} {e['value']:8.4f} {e['stat']:7.4f} {fmt(e['settings']):>8s} {fmt(e['sampling']):>8s} "
                  f"{e['syst']:7.4f}" + (f"   ({e['note']})" if e.get("note") else ""))
    print("wrote results/coupled_maps_4D/systematics_budget.json")


if __name__ == "__main__":
    main()
