"""
Phase 5 (presentation revision of 2026-12-21), item 2: how deep are the resonance features of R = V4(eps)/V4(0)
along the 4D window, and where is R reliable?

Why: the article (Sect. 5.3) said that at the 1:4 and 1:3 crossings R shows "dips to about 0.4", but Fig. 6a shows R
below 0.2 just after the 1:3 crossing of the accelerator modes. This script reads only stored results
(resonance_ratio.jsonl: V4 at eps = 0.01 with its binomial error and the exact reference V4(0) = q a^2 at every sampled
K of 13 islets; resonance_rotation.json: the X = (K - K_i)K_i of the resonance crossings m_s nu_s + m_a nu_a = k of the
central orbit at eps = 0.01; census.json: K_i) and reports, for every islet:

  * at each crossing of the 1:4 and 1:3 resonances of the synchronized block (keys "4,0,1" and "3,0,1"; nu_s is the
    rotation number of the uncoupled 2D orbit, so these are also the crossings at eps = 0): the two sampled K nearest
    to the crossing on each side, with R, its statistical error, and V4(0) as a fraction of the largest V4(0) of the
    islet ("V0_rel"); the smallest and largest R among these four samples; and the X range covered by all third-
    (fourth-) order crossings m_s + m_a = 3 (4), k = 1, of the coupled orbit around that crossing (within 0.2 in X);
  * for type II islets the dip near X = 2.1, where both block traces approach -2 (the 1:2 resonance, which they do not
    cross, Proposition 5b): the smallest R for 1.9 <= X <= 2.3 and V0_rel there;
    "V0_max_jump_orders" is the largest |log10| ratio of V4(0) between consecutive samples among these four;
  * all samples with R < 0.2 or R > 1, with V0_rel; in "summary", the largest V0_rel among them outside the type II
    interval below, and the samples among them with V0_rel >= 0.03;
  * R "between the features": samples with V0_rel >= 0.1 that are not among the four samples around a 1:4 or 1:3
    crossing and (type II) not in 1.9 <= X <= 2.3: percentiles 10, 25, 50, 75, 90 and the range;
  * the weight in the 5D volume of samples with V0_rel below 1e-2 and below 1e-3: their share of the trapezoid
    integrals int V4(0) dK and int V4(eps) dK (the trapezoid weight of sample i is (K_{i+1} - K_{i-1})/2, ends halved),
    which bounds their effect on the surviving 5D fraction int V4(eps) dK / int V4(0) dK quoted in Sect. 5.3.

The choices (two samples per side, V0_rel thresholds 0.1, 1e-2, 1e-3, the type II X interval) are those of this report
and are stored with its output.

    python 08_4D_coupling_resonances/p5_resonance_dips.py      # -> results/coupled_maps_4D/p5_resonance_dips.json
"""
import os, sys  # noqa: E401  -- repository paths, see project_paths.py at the repository root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from project_paths import R2D, R4D  # noqa: E402,F401
import json
import os

import numpy as np

R = R4D
EPS = "0.01"
NSIDE = 2
SMOOTH_MIN = 0.1
T2_X = (1.9, 2.3)


def trap_weights(K):
    w = np.zeros_like(K)
    d = np.diff(K)
    w[:-1] += d / 2
    w[1:] += d / 2
    return w


def analyse():
    rows = [json.loads(l) for l in open(os.path.join(R, "resonance_ratio.jsonl"))]
    cen = {(r["family"], r["label"]): r for r in json.load(open(os.path.join(R, "census.json")))["islets"]}
    rot = {(r["family"], r["label"]): r for r in json.load(open(os.path.join(R, "resonance_rotation.json")))["islets"]}
    keys = sorted({(r["family"], r["label"]) for r in rows}, key=lambda k: (k[0], cen[k]["Ki"]))
    out = {}
    for k in keys:
        rr = sorted([r for r in rows if (r["family"], r["label"]) == k and r["ok"] and r["qa2"] > 0], key=lambda r: r["K"])
        Ki = cen[k]["Ki"]
        K = np.array([r["K"] for r in rr])
        X = (K - Ki) * Ki
        V0 = np.array([r["qa2"] for r in rr])
        V = np.array([r[f"V_{EPS}"] for r in rr])
        E = np.array([r[f"err_{EPS}"] for r in rr])
        Rv, Re = V / V0, E / V0
        rel0 = V0 / V0.max()
        cr = rot[k]["crossings"]
        d = dict(Ki=Ki, n_samples=len(rr), crossings={})
        near = np.zeros(len(X), bool)
        for key, name, order in (("4,0,1", "1:4", 4), ("3,0,1", "1:3", 3)):
            for xc in cr.get(key, []):
                lo = np.nonzero(X < xc)[0][-NSIDE:]
                hi = np.nonzero(X > xc)[0][:NSIDE]
                if len(lo) == 0 or len(hi) == 0:
                    continue
                j = np.concatenate([lo, hi])
                near[j] = True
                same = [x for kk, xs in cr.items() for x in xs
                        if int(kk.split(",")[2]) == 1 and int(kk.split(",")[0]) >= 0 and int(kk.split(",")[1]) >= 0
                        and int(kk.split(",")[0]) + int(kk.split(",")[1]) == order and abs(x - xc) <= 0.2]
                jmin, jmax = j[np.argmin(Rv[j])], j[np.argmax(Rv[j])]
                d["crossings"][f"{name} at X={xc:.3f}"] = dict(
                    resonance=name, X_c=float(xc), X_range_same_order=[float(min(same)), float(max(same))],
                    X=X[j].tolist(), R=Rv[j].tolist(), R_err=Re[j].tolist(), V0_rel=rel0[j].tolist(),
                    R_min=float(Rv[jmin]), R_min_err=float(Re[jmin]), X_min=float(X[jmin]), V0_rel_at_min=float(rel0[jmin]),
                    R_max=float(Rv[jmax]), R_max_err=float(Re[jmax]), X_max=float(X[jmax]), V0_rel_at_max=float(rel0[jmax]),
                    V0_rel_nearest=[float(rel0[lo[-1]]), float(rel0[hi[0]])],
                    V0_max_jump_orders=float(np.max(np.abs(np.diff(np.log10(V0[j]))))))
        t2 = np.zeros(len(X), bool)
        if k[0] == "type II":
            t2 = (X >= T2_X[0]) & (X <= T2_X[1])
            j = np.nonzero(t2)[0]
            jm = j[np.argmin(Rv[j])]
            d["type_II_near_1to2"] = dict(R_min=float(Rv[jm]), R_min_err=float(Re[jm]), X_min=float(X[jm]),
                                          V0_rel_at_min=float(rel0[jm]))
        d["extreme_samples"] = [dict(X=float(X[i]), R=float(Rv[i]), R_err=float(Re[i]), V0_rel=float(rel0[i]))
                                for i in range(len(X)) if Rv[i] < 0.2 or Rv[i] > 1]
        sm = (rel0 >= SMOOTH_MIN) & ~near & ~t2
        d["between_features"] = dict(n=int(sm.sum()), min=float(Rv[sm].min()), max=float(Rv[sm].max()),
                                     **{f"p{p}": float(np.percentile(Rv[sm], p)) for p in (10, 25, 50, 75, 90)})
        w = trap_weights(K)
        d["weight"] = {}
        for thr in (1e-2, 1e-3):
            t = rel0 < thr
            d["weight"][f"V0_rel<{thr:g}"] = dict(
                n=int(t.sum()), share_int_V0=float((w * V0)[t].sum() / (w * V0).sum()),
                share_int_Veps=float((w * V)[t].sum() / (w * V).sum()))
        d["V5_fraction"] = float((w * V).sum() / (w * V0).sum())
        d["V5_fraction_np_trapezoid"] = float(np.trapezoid(V, K) / np.trapezoid(V0, K))
        out[f"{k[0]}|{k[1]}"] = d
    return out


def summary(isl):
    ext = [(k, e) for k, d in isl.items() for e in d["extreme_samples"]
           if not (k.startswith("type II") and T2_X[0] <= e["X"] <= T2_X[1])]
    return dict(
        max_V0_rel_where_R_gt_1=max(e["V0_rel"] for _, e in ext if e["R"] > 1),
        max_V0_rel_where_R_gt_1_incl_typeII_interval=max(e["V0_rel"] for d in isl.values() for e in d["extreme_samples"] if e["R"] > 1),
        R_lt_02_or_gt_1_with_V0_rel_ge_003=[dict(islet=k, **e) for k, e in ext if e["V0_rel"] >= 0.03],
        max_V0_rel_nearest_accelerator_1to3=max(max(c["V0_rel_nearest"]) for k, d in isl.items() if k.startswith("accel")
                                                for c in d["crossings"].values() if c["resonance"] == "1:3"),
        max_share_int_V0_below_1em2=max(d["weight"]["V0_rel<0.01"]["share_int_V0"] for d in isl.values()),
        max_share_int_Veps_below_1em2=max(d["weight"]["V0_rel<0.01"]["share_int_Veps"] for d in isl.values()))


def main():
    isl = analyse()
    res = dict(method=__doc__.strip().split("\n\n")[1], eps=float(EPS), n_side=NSIDE, smooth_min_V0_rel=SMOOTH_MIN,
               type_II_X_interval=list(T2_X), summary=summary(isl), islets=isl)
    json.dump(res, open(os.path.join(R, "p5_resonance_dips.json"), "w"), indent=1)
    for k, d in res["islets"].items():
        b = d["between_features"]
        print(f"{k:22s} between: p10-p90 {b['p10']:.2f}-{b['p90']:.2f}, IQR {b['p25']:.2f}-{b['p75']:.2f}, median {b['p50']:.2f}"
              f" (n={b['n']}) | weight V0<1e-2: {d['weight']['V0_rel<0.01']['share_int_V0']:.1e} / "
              f"{d['weight']['V0_rel<0.01']['share_int_Veps']:.1e}; V0<1e-3: {d['weight']['V0_rel<0.001']['share_int_V0']:.1e}"
              f" | V5 {d['V5_fraction']:.4f} ({d['V5_fraction_np_trapezoid']:.4f})")
        for n, c in d["crossings"].items():
            print(f"     {n}: R {c['R_min']:.3f}+-{c['R_min_err']:.3f} at X {c['X_min']:.2f} (V0 {c['V0_rel_at_min']:.0e}) .. "
                  f"{c['R_max']:.3f}+-{c['R_max_err']:.3f} at X {c['X_max']:.2f} (V0 {c['V0_rel_at_max']:.0e}); nearest V0 "
                  f"{c['V0_rel_nearest'][0]:.0e}, {c['V0_rel_nearest'][1]:.0e}; same-order X {c['X_range_same_order'][0]:.2f}-"
                  f"{c['X_range_same_order'][1]:.2f}; V0 jump {c['V0_max_jump_orders']:.2f} orders")
        if "type_II_near_1to2" in d:
            t = d["type_II_near_1to2"]
            print(f"     near 1:2: R {t['R_min']:.3f}+-{t['R_min_err']:.3f} at X {t['X_min']:.2f} (V0 {t['V0_rel_at_min']:.2f})")
        print("     extremes:", ", ".join(f"{e['X']:.2f}:{e['R']:.2f}({e['V0_rel']:.0e})" for e in d["extreme_samples"]))
    print(json.dumps(res["summary"], indent=1))
    print("wrote results/coupled_maps_4D/p5_resonance_dips.json")


if __name__ == "__main__":
    main()
