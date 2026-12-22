"""
Phase 1 final numbers for the article (decisions of 2026-11-29, RESULTS_REGISTRY.md B7): every 4D value the article
quotes, computed from the Phase 1 result files with the definitions below, so that the text is generated from the
data and checked against the article text (by the authors' claim checker, which reads p1_final.json).

Definitions (eps = 0.01, T = 1e4, box F = 1.3 -- the base boxes -- unless stated):
  max V4    the largest sample of the curve, re-measured at its K with an independent sample of ten times the size
            (N0 = 1e6, "10x"; the largest of noisy samples is biased upward, an independent re-measurement is not).
            Samples: synchronized -- census samples + 101-point grid on the exact 4D window + fine scan
            (Delta X = 0.001) of the regions above 0.85 of the maximum (accelerators, type II; type I peaks are
            resolved by the dense grid); full -- old samples + 51-point grid + fine scan (accelerators, type II;
            union with the synchronized fine regions) + odd points of the 101-point grid (phase1_full_dense2.py).
  V5        trapezoid over all samples, V4 = 0 at the ends of the exact 4D window; type II samples past the pitchfork
            with the corrected treatment (phase1_pitchfork.py).
  exponent  slope of an unweighted least-squares fit of log10 against log10 K_i (K_i = lower end of the exact 4D
            window), with its standard error (stat).
  syst      quadrature sum of
            sampling  max V4: the larger change of the largest-sample exponent when every second sample is dropped
                      (even / odd interleaved half-grids); V5: every second sample dropped (the largest kept);
            time      exponent at T = 3e4 minus at T = 1e4 -- max V4 at the maxima over K at each T (synchronized:
                      10x at the per-T maxima; full: the larger of the per-T largest samples on the dense + fine
                      grids and the 10x at the T = 1e4 maximum), V5 on the same samples (full: dense + fine grids,
                      where every sample has T = 3e4).
            The box is not a contribution: on the same orbits boxes 1.6-3.0 change V4 at the census peaks by
            <= 0.14% (T = 1e4) and the max V4 exponents by <= 2e-4; along the curves satellite chains straddling the
            1.3 box make V5 with box 1.6 larger by up to 1%, which is part of the islet definition (stated in App. A).

    python phase1_final.py      # -> results/coupled_maps_4D/p1_final.json and a printed summary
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
from phase1_curves_report import fit, halve, trap  # noqa: E402

OUT = R4D
FAMS = ("accelerator", "type II", "type I")
L = lambda f: [json.loads(l) for l in open(os.path.join(OUT, f))] if os.path.exists(os.path.join(OUT, f)) else []  # noqa: E731
J = lambda f: json.load(open(os.path.join(OUT, f)))  # noqa: E731


def F(x):
    s, e = fit(*x) if isinstance(x, tuple) else x
    return dict(slope=s, se=e)


def lf(K, Y):
    return dict(zip(("slope", "se"), fit(K, Y)))


def rng(v):
    v = np.asarray(v, float)
    return [float(v.min()), float(v.max())]


def halfspread(v):
    v = np.asarray(v, float)
    return float((v.max() - v.min()) / (v.max() + v.min()))


def max_halves(Vs):
    """largest sample on all samples and on the two interleaved half-grids (samples sorted by K)"""
    return max(Vs), max(Vs[0::2]), max(Vs[1::2])


# ------------------------------------------------------------------------------------------------ synchronized
def sync():
    cen = {(c["family"], c["label"]): c for c in J("census.json")["islets"] if c.get("window")}
    corr = {(r["i"], round(r["K"], 12)): r for r in L("p1_pitchfork_sync.jsonl")}
    rows = {}
    for grid, f in (("dense", "p1_curves.jsonl"), ("fine", "p1_finepeak.jsonl")):
        for r in L(f):
            if grid == "dense":
                r = corr.get((r["i"], round(r["K"], 12)), r)
            V = np.array(r["V"]) if r["ok"] else np.zeros((3, 4))
            E = np.array(r["edge"]) if r["ok"] else np.zeros((3, 4))
            rows.setdefault((r["family"], r["label"]), []).append(dict(K=r["K"], V=V, edge=E, grid=grid))
    t4 = {(r["family"], r["label"]): r for r in L("p1_curves_peak.jsonl")}
    t4.update({(r["family"], r["label"]): r for r in L("p1_finepeak_peak.jsonl")})
    pt = {(r["family"], r["label"], r["T"]): r for r in L("p1_finepeak_peakT.jsonl")}
    out = {}
    for fam in FAMS:
        keys = sorted([k for k in rows if k[0] == fam], key=lambda k: cen[k]["Ki"])
        Ki = np.array([cen[k]["Ki"] for k in keys])
        d = dict(n=len(keys), Ki=Ki.tolist(), labels=[k[1] for k in keys])
        smax, seven, sodd, v5, v5h, v5_3e4, v5_16, X10 = [], [], [], [], [], [], [], []
        v5T = {T: [] for T in (1000, 3000, 10000, 30000)}
        for k in keys:
            w = cen[k]["window"]
            rr = sorted(rows[k], key=lambda r: r["K"])
            g = [float(r["V"][1][2]) for r in rr]
            a, e, o = max_halves(g)
            smax.append(a); seven.append(e); sodd.append(o)
            Ks = [w["Ki"]] + [r["K"] for r in rr] + [w["Kf"]]
            for lst, fi, ti in ((v5, 1, 2), (v5_3e4, 1, 3), (v5_16, 2, 2)):
                lst.append(trap(Ks, [0.0] + [float(r["V"][fi][ti]) for r in rr] + [0.0]))
            for ti, T in enumerate((1000, 3000, 10000, 30000)):
                v5T[T].append(trap(Ks, [0.0] + [float(r["V"][1][ti]) for r in rr] + [0.0]))
            Vs = [0.0] + g + [0.0]
            hk, hv = halve(Ks, Vs, int(np.argmax(Vs)))
            v5h.append(trap(hk, hv))
            X10.append((t4[k]["K"] - w["Ki"]) / (w["Kf"] - w["Ki"]))
        tenx = np.array([t4[k]["V"][2] for k in keys])
        tenx_T = {T: np.array([pt[(fam, k[1], T)]["V"][ti] for k in keys]) for T, ti in ((1000, 0), (3000, 1), (30000, 3))}
        tenx_T[10000] = tenx
        fr = np.array([t4[k]["frac_regular"] for k in keys])  # SALI after 1e4, 3e4, 1e5, 3e5, 1e6 steps
        e_all, e_even, e_odd = fit(Ki, smax)[0], fit(Ki, seven)[0], fit(Ki, sodd)[0]
        m = dict(value=fit(Ki, tenx)[0], stat=fit(Ki, tenx)[1], sample_all=e_all, sample_even=e_even, sample_odd=e_odd)
        m["sampling"] = max(abs(e_even - e_all), abs(e_odd - e_all))
        perT = {str(T): F((Ki, v)) for T, v in sorted(tenx_T.items())}
        m["time"] = perT["30000"]["slope"] - perT["10000"]["slope"]
        m["syst"] = float(np.hypot(m["sampling"], m["time"]))
        v = dict(value=fit(Ki, v5)[0], stat=fit(Ki, v5)[1], halved=fit(Ki, v5h)[0], T3e4=fit(Ki, v5_3e4)[0], F16=fit(Ki, v5_16)[0])
        v["sampling"] = abs(v["halved"] - v["value"]); v["time"] = v["T3e4"] - v["value"]; v["box16"] = v["F16"] - v["value"]
        v["syst"] = float(np.hypot(v["sampling"], v["time"]))
        d.update(maxV4=m, V5=v, perT=perT, tenx=tenx.tolist(), V5_values=v5, X_10x=X10)
        d["V5_perT"] = {str(T): F((Ki, x)) for T, x in v5T.items()}
        d["V5_T_spread"] = max(x["slope"] for x in d["V5_perT"].values()) - min(x["slope"] for x in d["V5_perT"].values())
        d["rescaled_maxV4"] = (Ki ** 4 * tenx).tolist(); d["rescaled_V5"] = (Ki ** 5 * np.array(v5)).tolist()
        d["tenx_over_sample"] = [t4[k]["V"][2] / t4[k]["V_sample"][2] for k in keys]
        d["frac_regular_1e4"] = fr[:, 0].tolist(); d["frac_regular_1e6"] = fr[:, 4].tolist()
        d["Vreg_1e6"] = F((Ki, tenx * fr[:, 4])); d["Vreg_1e4"] = F((Ki, tenx * fr[:, 0]))
        d["Vreg_1e6_Ki12"] = F((Ki[Ki > 12], (tenx * fr[:, 4])[Ki > 12]))
        d["Vreg_1e6_from3"] = F((Ki[2:], (tenx * fr[:, 4])[2:]))
        d["sample_max_minus_10x"] = e_all - fit(Ki, tenx)[0]
        d["Xr_10x"] = [(t4[k]["K"] - cen[k]["Ki"]) * cen[k]["Ki"] for k in keys]  # rescaled position (K - K_i) K_i
        d["tenx_at_largest_sample"] = [abs(t4[k]["K"] - max(rows[k], key=lambda r: r["V"][1][2])["K"]) < 1e-9 for k in keys]
        # drops of the maximum over K between the times (per-T maxima, 10x) and at the K of the T = 1e4 maximum
        d["drop_perT_1e4_3e4"] = rng(1 - tenx_T[30000] / tenx); d["drop_perT_1e3_1e4"] = rng(1 - tenx / tenx_T[1000])
        same = np.array([t4[k]["V"] for k in keys])
        d["drop_sameK_1e4_3e4"] = rng(1 - same[:, 3] / same[:, 2]); d["drop_sameK_1e3_1e4"] = rng(1 - same[:, 2] / same[:, 0])
        def X_of(k, K):
            w_ = cen[k]["window"]
            return (K - w_["Ki"]) / (w_["Kf"] - w_["Ki"])

        d["X_perT_median"] = {str(T): float(np.median([X_of(k, pt[(fam, k[1], T)]["K"] if T != 10000 else t4[k]["K"])
                                                       for k in keys])) for T in (1000, 3000, 10000, 30000)}
        # box along the curves (samples with V4 > 1% of the curve's maximum, T = 1e4)
        rat, edge, pos5 = [], [], []
        for k in keys:
            vmax = max(float(r["V"][1][2]) for r in rows[k])
            for r in rows[k]:
                if r["V"][1][2] > 0.01 * vmax:
                    rat.append(r["V"][2][2] / r["V"][1][2]); edge.append(r["edge"][1][2])
                    if rat[-1] > 1.05:
                        pos5.append(round((r["K"] - cen[k]["Ki"]) * cen[k]["Ki"], 2))
        rat = np.array(rat)
        d["box16_gt5pct_positions_rescaled"] = sorted(set(pos5))
        d["box16_along"] = dict(n=int(len(rat)), frac_gt_1pct=float((rat > 1.01).mean()), frac_gt_5pct=float((rat > 1.05).mean()),
                                max=float(rat.max()), V5_ratio=rng(np.array(v5_16) / np.array(v5)), max_edge=float(max(edge)))
        # small-copy effects
        d["V5_Ki12"] = F((Ki[Ki > 12], np.array(v5)[Ki > 12])); d["maxV4_Ki12"] = F((Ki[Ki > 12], tenx[Ki > 12]))
        d["V5_local"] = (np.diff(np.log(v5)) / np.diff(np.log(Ki))).tolist()
        d["maxV4_local"] = (np.diff(np.log(tenx)) / np.diff(np.log(Ki))).tolist()
        out[fam] = d
    return out


# ------------------------------------------------------------------------------------------------ full islets
def full():
    cen = {c["family"] + " " + c["label"]: c for c in J("census.json")["islets"] if c.get("window")}
    corr = {(r["key"], round(r["K"], 12)): r for r in L("p1_pitchfork_full.jsonl")}
    rows = {}
    for grid, f in (("dense", "p1_full.jsonl"), ("fine", "p1_finepeak_full.jsonl"), ("dense2", "p1_full_dense2.jsonl")):
        for r in L(f):
            if grid == "dense":
                r = corr.get((r["key"], round(r["K"], 12)), r)
            V = np.array(r["V"])
            rows.setdefault(r["key"], []).append(dict(K=r["K"], V13=float(V[0][1]), V13_3e4=float(V[0][2]) if grid != "dense2" else None,
                                                      V16=float(V[1][1]) if grid != "dense2" else None, grid=grid, fam=r["fam"], Ki=r["Ki"]))
    pk = {r["key"]: r for r in L("p1_finepeak_full_peak.jsonl")}
    # where a densified sample (phase1_full_dense2.py) is the largest one, its own 10x replaces the earlier one
    pk.update({r["key"]: r for r in L("p1_full_dense2_peak.jsonl")})
    n_dense2 = sum(1 for k in rows for r in rows[k] if r["grid"] == "dense2")
    out = dict(n_dense2_samples=n_dense2)
    for fam in FAMS:
        keys = sorted([k for k in rows if rows[k][0]["fam"] == fam], key=lambda k: rows[k][0]["Ki"])
        Ki = np.array([rows[k][0]["Ki"] for k in keys])
        d = dict(n=len(keys), Ki=Ki.tolist(), keys=keys)
        smax, seven, sodd, smax3, v5, v5h, v5df, v5df3, v5df16, above, nsamp = [], [], [], [], [], [], [], [], [], [], []
        for k in keys:
            w = cen[k]["window"]
            rr = sorted(rows[k], key=lambda r: r["K"])
            g = [r["V13"] for r in rr]
            a, e, o = max_halves(g)
            smax.append(a); seven.append(e); sodd.append(o)
            df = [r for r in rr if r["grid"] != "dense2"]
            smax3.append(max(r["V13_3e4"] for r in df))
            Ks = [w["Ki"]] + [r["K"] for r in rr] + [w["Kf"]]
            Vs = [0.0] + g + [0.0]
            v5.append(trap(Ks, Vs))
            hk, hv = halve(Ks, Vs, int(np.argmax(Vs)))
            v5h.append(trap(hk, hv))
            Kd = [w["Ki"]] + [r["K"] for r in df] + [w["Kf"]]
            v5df.append(trap(Kd, [0.0] + [r["V13"] for r in df] + [0.0]))
            v5df3.append(trap(Kd, [0.0] + [r["V13_3e4"] for r in df] + [0.0]))
            v5df16.append(trap(Kd, [0.0] + [r["V16"] for r in df] + [0.0]))
            mdf = max(r["V13"] for r in df)
            above.append([dict(K=r["K"], ratio=r["V13"] / mdf) for r in rr if r["grid"] == "dense2" and r["V13"] > mdf])
            nsamp.append(len(rr))
        tenx = np.array([pk[k]["V"][1] for k in keys]); tenx3 = np.array([pk[k]["V"][2] for k in keys])
        e_all, e_even, e_odd = fit(Ki, smax)[0], fit(Ki, seven)[0], fit(Ki, sodd)[0]
        m = dict(value=fit(Ki, tenx)[0], stat=fit(Ki, tenx)[1], sample_all=e_all, sample_even=e_even, sample_odd=e_odd)
        m["sampling"] = max(abs(e_even - e_all), abs(e_odd - e_all))
        tA = fit(Ki, smax3)[0] - fit(Ki, [max(r["V13"] for r in rows[k] if r["grid"] != "dense2") for k in keys])[0]
        tB = fit(Ki, tenx3)[0] - fit(Ki, tenx)[0]
        m["time_perT_samples"], m["time_10x_sameK"] = tA, tB
        m["time"] = tA if abs(tA) >= abs(tB) else tB
        m["syst"] = float(np.hypot(m["sampling"], m["time"]))
        m["T"] = {str(T): F((Ki, [pk[k]["V"][j] for k in keys])) for j, T in enumerate((1000, 10000, 30000))}
        v = dict(value=fit(Ki, v5)[0], stat=fit(Ki, v5)[1], halved=fit(Ki, v5h)[0], dense_fine=fit(Ki, v5df)[0],
                 dense_fine_T3e4=fit(Ki, v5df3)[0], dense_fine_F16=fit(Ki, v5df16)[0])
        v["sampling"] = abs(v["halved"] - v["value"]); v["time"] = v["dense_fine_T3e4"] - v["dense_fine"]
        v["box16"] = v["dense_fine_F16"] - v["dense_fine"]
        v["syst"] = float(np.hypot(v["sampling"], v["time"]))
        d.update(maxV4=m, V5=v, tenx=tenx.tolist(), V5_values=v5, samples_per_islet=[min(nsamp), max(nsamp)],
                 dense2_above_previous_max=[(k, a) for k, a in zip(keys, above) if a])
        # the 10x must be at the largest sample over all grids
        d["tenx_at_largest_sample"] = [abs(pk[k]["K"] - max(rows[k], key=lambda r: r["V13"])["K"]) < 1e-9 for k in keys]
        d["tenx_over_sample"] = [pk[k]["V"][1] / pk[k]["V_sample"][1] for k in keys]
        d["X_10x"] = [(pk[k]["K"] - cen[k]["window"]["Ki"]) / (cen[k]["window"]["Kf"] - cen[k]["window"]["Ki"]) for k in keys]
        d["Xr_10x"] = [(pk[k]["K"] - cen[k]["Ki"]) * cen[k]["Ki"] for k in keys]
        d["sample_max_minus_10x"] = e_all - fit(Ki, tenx)[0]
        d["n_samples_by_grid"] = {g: [min(sum(1 for r in rows[k] if r["grid"] == g) for k in keys),
                                      max(sum(1 for r in rows[k] if r["grid"] == g) for k in keys)] for g in ("dense", "fine", "dense2")}
        d["rescaled_maxV4"] = (Ki ** 4 * tenx).tolist()
        # classes at the 10x maxima: off-diagonal share, share of non-elliptic class orbits
        off, nonell = [], []
        for k in keys:
            tot = dia = ne = 0.0
            for c in pk[k]["classes"]:
                if not c.get("found"):
                    continue
                x = c["mult"] * c["V"][0][1]
                tot += x
                dia += x if (c["a"] == c["b"] and c["k"] == 0) else 0.0
                ne += x if not c["elliptic"] else 0.0
            off.append(1 - dia / tot); nonell.append(ne / tot)
        d["off_share"] = off; d["nonelliptic_share"] = nonell
        d["V5_Ki12"] = F((Ki[Ki > 12], np.array(v5)[Ki > 12])); d["maxV4_Ki12"] = F((Ki[Ki > 12], tenx[Ki > 12]))
        d["V5_local"] = (np.diff(np.log(v5)) / np.diff(np.log(Ki))).tolist()
        r4 = Ki ** 4 * tenx
        d["first_copy"] = dict(rescaled_first=float(r4[0]), others=rng(r4[1:]), others_Ki20=rng(r4[Ki > 20]),
                               excess_over_median=float(r4[0] / np.median(r4[1:]) - 1))
        out[fam] = d
    return out


# ------------------------------------------------------------------------------------------------ eps = 0 references
def eps0():
    s, f = J("p1_finepeak_eps0_report.json"), J("p1_finepeak_full_eps0_report.json")
    out = {}
    for fam in FAMS:
        o = dict(sync={w: s[fam][w] for w in s.get(fam, {})})
        o["full"] = {w: f[fam][w] for w in f.get(fam, {}) if w != "checks"}
        o["full_checks"] = f[fam].get("checks")
        out[fam] = o
    out["full_grid_check"] = f.get("grid_check_A2_1000_over_500")
    return out


# ------------------------------------------------------------------------------------------------ stored census-era values
def census_era():
    """values the article quotes from the census-era runs (coupling scan, eps = 0 control of the peak study) --
    recomputed here so that their definition is explicit"""
    cpl = J("coupling.json")
    lab = {int(k): v for k, v in cpl["labels"].items()}
    V = {}
    for r in cpl["volumes"]:
        if r["ok"]:
            V[(r["i"], r["eps"])] = r["V"]
    out = {"coupling_sync": {}}
    for fam in ("accelerator", "type II"):
        ids = sorted([i for i in lab if lab[i].startswith(fam + " ") and (i, 0.0) in V])
        out["coupling_sync"][fam] = {str(e): rng([V[(i, e)] / V[(i, 0.0)] for i in ids if (i, e) in V and (i, 0.0) in V])
                                     for e in sorted({e for (_, e) in V}) if e > 0}
        out["coupling_sync"][fam]["islets"] = [lab[i] for i in ids]
    fr = J("full_report.json")["islets"]
    out["coupling_full"] = {}
    for fam in ("accelerator", "type II"):
        rr = [x for x in fr.values() if x["family"] == fam]
        out["coupling_full"][fam] = dict(
            r01_rel_eps001=rng([x["r01"] for x in rr if x["r01"] is not None]),
            r03_rel_eps001=rng([x["r03"] for x in rr if x["r03"] is not None]),
            r01_rel_eps0=rng([x["r01"] * x["V"] / x["V_eps0"] for x in rr if x["r01"] is not None]),
            r03_rel_eps0=rng([x["r03"] * x["V"] / x["V_eps0"] for x in rr if x["r03"] is not None]))
    P = L("p1_peaks.jsonl")
    out["peak_study_drop"] = {}
    for fam in FAMS:
        for eps in (0.0, 0.01):
            rr = [p for p in P if p["family"] == fam and p["eps"] == eps]
            Vv = np.array([p["V"][2] for p in rr])  # F = 1.3; checkpoints 1e3, 3e3, 1e4, 3e4, ...
            out["peak_study_drop"][f"{fam}|eps={eps}"] = dict(drop_1e4_3e4=rng(1 - Vv[:, 3] / Vv[:, 2]),
                                                              drop_1e3_1e4=rng(1 - Vv[:, 2] / Vv[:, 0]), n=len(rr))
    pr = J("p1_peaks_report.json")["box_eps0.01"]["ratio_to_F1p3"]
    out["box_same_orbits_T1e4"] = rng([pr[f"F={F_}|T=10000"][x] for F_ in ("1.6", "2.0", "2.5", "3.0") for x in ("min", "max")])
    # exponent change box 2.0 - box 1.3 at the census peaks (seed 0 sample of the peak study)
    out["box_same_orbits_exponent"] = {}
    for fam in FAMS:
        rr = sorted([p for p in P if p["family"] == fam and p["eps"] == 0.01], key=lambda p: p["Ki"])
        Ki = [p["Ki"] for p in rr]
        out["box_same_orbits_exponent"][fam] = fit(Ki, [p["V"][4][2] for p in rr])[0] - fit(Ki, [p["V"][2][2] for p in rr])[0]
    return out


def summary(res):
    """deviations from the predicted exponents (-4 for max V4, -5 for V5): relative, in units of the combined error,
    and for K_i > 12"""
    out = {}
    for kind in ("sync", "full"):
        for fam in FAMS:
            d = res[kind][fam]
            for q, th in (("maxV4", -4.0), ("V5", -5.0)):
                e = d[q]
                comb = float(np.hypot(e["stat"], e["syst"]))
                k12 = d[f"{q}_Ki12"]["slope"]
                out[f"{kind} {fam} {q}"] = dict(value=e["value"], rel_dev=abs(e["value"] - th) / abs(th), comb=comb,
                                                in_comb=abs(e["value"] - th) / comb, Ki12=k12, Ki12_rel_dev=abs(k12 - th) / abs(th))
    out["max_rel_dev"] = max(v["rel_dev"] for v in out.values())
    out["max_rel_dev_Ki12"] = max(v["Ki12_rel_dev"] for k, v in out.items() if isinstance(v, dict))
    out["within_combined"] = [k for k, v in out.items() if isinstance(v, dict) and v["in_comb"] <= 1]
    return out


def main():
    res = dict(sync=sync(), full=full(), eps0=eps0(), census_era=census_era())
    res["summary"] = summary(res)
    json.dump(res, open(os.path.join(OUT, "p1_final.json"), "w"), indent=1, default=float)
    s, f = res["sync"], res["full"]
    print(f"full-islet dense2 samples so far: {f['n_dense2_samples']}")
    for kind, D in (("synchronized", s), ("full", f)):
        for fam in FAMS:
            d = D[fam]
            m, v = d["maxV4"], d["V5"]
            print(f"{kind:12s} {fam:11s} max V4 {m['value']:.4f}+-{m['stat']:.4f}+-{m['syst']:.4f} (sampling {m['sampling']:.4f}, "
                  f"time {m['time']:+.4f}) | V5 {v['value']:.4f}+-{v['stat']:.4f}+-{v['syst']:.4f} (sampling {v['sampling']:.4f}, "
                  f"time {v['time']:+.4f}, box 1.6 {v['box16']:+.4f})")
    print(json.dumps(res["census_era"]["coupling_sync"], indent=None)[:600])
    print(json.dumps(res["census_era"]["coupling_full"])[:600])
    print(json.dumps(res["census_era"]["peak_study_drop"])[:900])


if __name__ == "__main__":
    main()
