"""
Report of the dense synchronized curves (phase1_curves.py) and full-islet curves (phase1_full.py): exponents of
max V4 and V5 for every observation time, box size and regularity criterion, the sampling (halving) test, box
convergence along the curves, and comparison with the census-based values of the paper.

    python phase1_curves_report.py     # -> results/coupled_maps_4D/p1_curves_report.json
"""
import os, sys  # noqa: E401  -- repository paths, see project_paths.py at the repository root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from project_paths import R2D, R4D  # noqa: E402,F401
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = R4D
FAMS = ("accelerator", "type II", "type I")
T = [1000, 3000, 10000, 30000]
SALI_N = [10000, 30000, 100000, 300000, 1000000]


def fit(K, Y):
    K, Y = np.asarray(K, float), np.asarray(Y, float)
    (s, _), cov = np.polyfit(np.log10(K), np.log10(Y), 1, cov=True)
    return float(s), float(np.sqrt(cov[0, 0]))


def trap(Ks, Vs):
    o = np.argsort(Ks)
    return float(np.trapezoid(np.asarray(Vs)[o], np.asarray(Ks)[o]))


def halve(Ks, Vs, keep):
    """every second interior sample dropped (window ends and the sample `keep` kept)"""
    idx = [j for j in range(len(Ks)) if j in (0, len(Ks) - 1, keep) or j % 2 == 0]
    return [Ks[j] for j in idx], [Vs[j] for j in idx]


def _pitchfork(path, keyf):
    """corrected rows of the type II samples past the pitchfork (phase1_pitchfork.py), keyed like the run rows"""
    p = os.path.join(OUT, path)
    return {keyf(r): r for r in map(json.loads, open(p))} if os.path.exists(p) else {}


def sync():
    cen = {(c["family"], c["label"]): c for c in json.load(open(os.path.join(OUT, "census.json")))["islets"] if c.get("window")}
    # type II samples past the pitchfork are taken from phase1_pitchfork.py where it re-measured them (consistent
    # treatment of the mirror chain; RESULTS_REGISTRY.md, B7)
    corr = _pitchfork("p1_pitchfork_sync.jsonl", lambda r: (r["i"], round(r["K"], 12)))
    rows = {}
    n_corr = 0
    for r in map(json.loads, open(os.path.join(OUT, "p1_curves.jsonl"))):
        c_ = corr.get((r["i"], round(r["K"], 12)))
        if c_ is not None:
            r, n_corr = c_, n_corr + 1
        rows.setdefault((r["family"], r["label"]), []).append(r)
    peak = {(r["family"], r["label"]): r for r in map(json.loads, open(os.path.join(OUT, "p1_curves_peak.jsonl")))}
    per = {}
    box_dev = []
    for key, rr in rows.items():
        c = cen[key]
        rr = sorted(rr, key=lambda r: r["K"])
        Ks = [c["window"]["Ki"]] + [r["K"] for r in rr] + [c["window"]["Kf"]]
        get = lambda f, t: [0.0] + [r["V"][f][t] if r["ok"] else 0.0 for r in rr] + [0.0]  # noqa: E731
        d = dict(Ki=c["Ki"], family=key[0], n=len(rr))
        V13 = get(1, 2)
        jmax = int(np.argmax(V13))
        for ti, t in enumerate(T):
            for fi, f in enumerate((1.15, 1.3, 1.6)):
                Vs = get(fi, ti)
                d[f"V5|F={f}|T={t}"] = trap(Ks, Vs)
                if f == 1.3:
                    hk, hv = halve(Ks, Vs, jmax)
                    d[f"V5half|T={t}"] = trap(hk, hv)
            d[f"maxV|T={t}"] = peak[key]["V"][ti]  # independent 10x re-measurement at the curve's maximum
            d[f"maxV_sample|T={t}"] = max(get(1, ti))
            # sampling test of the maximum (V4(K) has structure on the grid scale): largest sample on two
            # interleaved half-density grids (even / odd interior samples)
            g = get(1, ti)[1:-1]
            d[f"maxV_even|T={t}"], d[f"maxV_odd|T={t}"] = max(g[0::2]), max(g[1::2])
        for j, n in enumerate(SALI_N):
            Vr = [0.0] + [r["V"][1][2] * r["frac_regular"][j] if r["ok"] and r.get("n_classified") else 0.0 for r in rr] + [0.0]
            d[f"V5reg|n={n}"] = trap(Ks, Vr)
            # regular fraction at the peak from the 2000 classified survivors of the 10x re-measurement
            d[f"maxVreg|n={n}"] = peak[key]["V"][2] * peak[key]["frac_regular"][j]
        for r in rr:
            if r["ok"] and r["V"][1][2] > 0.01 * max(V13):
                box_dev.append(max(abs(r["V"][0][2] / r["V"][1][2] - 1), abs(r["V"][2][2] / r["V"][1][2] - 1)))
        d["census_maxV"], d["census_V5"] = c["maxV"], c["V5"]
        per[key] = d
    res = {"box_max_rel_dev_along_curves(V>1%max)": float(max(box_dev)) if box_dev else None,
           "pitchfork_corrected_samples": n_corr}
    lines = [f"type II samples past the pitchfork taken from p1_pitchfork_sync.jsonl: {n_corr}",
             f"box convergence along all curves (samples with V4 > 1% of max): max |V(F)/V(1.3) - 1| for F = 1.15, 1.6: "
             f"{res['box_max_rel_dev_along_curves(V>1%max)']:.2e}"]
    # box along the curves per factor and time (at the peaks the box is on a plateau, but satellite chains of the
    # island that straddle the 1.3 box add volume to the 1.6 box at some K: phase1_box_shell.py): share of samples
    # (V4 > 1% of the curve's max) with |V(F)/V(1.3) - 1| > 1%, the largest deviation, and per family the positions X
    # in the window where V(1.6) exceeds V(1.3) by more than 5% at T = 1e4
    box = {}
    for fi, fb in ((0, 1.15), (2, 1.6)):
        for ti, t in enumerate(T):
            dev = []
            for key, rr in rows.items():
                ok = [r for r in rr if r["ok"]]
                vmax = max(r["V"][1][2] for r in ok)
                dev += [r["V"][fi][ti] / r["V"][1][ti] - 1 for r in ok if r["V"][1][2] > 0.01 * vmax and r["V"][1][ti] > 0]
            dev = np.array(dev)
            box[f"F={fb}|T={t}"] = dict(n=len(dev), share_gt_1pct=float(np.mean(np.abs(dev) > 0.01)),
                                        share_gt_5pct=float(np.mean(np.abs(dev) > 0.05)), max_abs=float(np.abs(dev).max()))
        lines.append(f"box F={fb} along the curves: share of samples with |V(F)/V(1.3)-1| > 1% (> 5%) [max] at T = "
                     + ", ".join(f"{t:.0e}: {box[f'F={fb}|T={t}']['share_gt_1pct']:.3f} ({box[f'F={fb}|T={t}']['share_gt_5pct']:.3f}) "
                                 f"[{box[f'F={fb}|T={t}']['max_abs']:.2f}]" for t in T))
    for fam in FAMS:
        xs = []
        for key, rr in rows.items():
            if key[0] != fam:
                continue
            w = cen[key]["window"]
            ok = [r for r in rr if r["ok"]]
            vmax = max(r["V"][1][2] for r in ok)
            xs += [round((r["K"] - w["Ki"]) / (w["Kf"] - w["Ki"]), 2) for r in ok
                   if r["V"][1][2] > 0.01 * vmax and r["V"][2][2] / r["V"][1][2] > 1.05]
        box[f"X_V1.6>1.05V1.3|{fam}"] = sorted(set(xs))
        lines.append(f"    {fam:12s} X where V(1.6) > 1.05 V(1.3) at T=1e4 ({len(xs)} samples): {sorted(set(xs))}")
    res["box_along_curves"] = box
    for fam in FAMS:
        dd = sorted([d for d in per.values() if d["family"] == fam], key=lambda d: d["Ki"])
        Ki = [d["Ki"] for d in dd]
        f = {}
        f["census maxV"] = fit(Ki, [d["census_maxV"] for d in dd])
        f["census V5"] = fit(Ki, [d["census_V5"] for d in dd])
        for t in T:
            f[f"maxV T={t}"] = fit(Ki, [d[f"maxV|T={t}"] for d in dd])
            f[f"maxV(sample max) T={t}"] = fit(Ki, [d[f"maxV_sample|T={t}"] for d in dd])
            f[f"maxV(even samples) T={t}"] = fit(Ki, [d[f"maxV_even|T={t}"] for d in dd])
            f[f"maxV(odd samples) T={t}"] = fit(Ki, [d[f"maxV_odd|T={t}"] for d in dd])
            f[f"V5 T={t}"] = fit(Ki, [d[f"V5|F=1.3|T={t}"] for d in dd])
            f[f"V5 halved T={t}"] = fit(Ki, [d[f"V5half|T={t}"] for d in dd])
            for fb in (1.15, 1.6):
                f[f"V5 F={fb} T={t}"] = fit(Ki, [d[f"V5|F={fb}|T={t}"] for d in dd])
        for n in SALI_N:
            f[f"V5reg n={n}"] = fit(Ki, [d[f"V5reg|n={n}"] for d in dd])
            f[f"maxVreg n={n}"] = fit(Ki, [d[f"maxVreg|n={n}"] for d in dd])
        r56 = [d["V5|F=1.6|T=10000"] / d["V5|F=1.3|T=10000"] for d in dd]
        res[fam] = dict(fits=f, n=len(dd), V5_F1p6_over_F1p3_T1e4=r56)
        lines.append(f"{fam:12s} V5(F=1.6)/V5(F=1.3) at T=1e4: {min(r56):.4f}-{max(r56):.4f} (median {np.median(r56):.4f})")
        lines.append(f"{fam:12s} (n={len(dd)}, samples per islet {min(d['n'] for d in dd)}-{max(d['n'] for d in dd)}): census maxV {f['census maxV'][0]:.4f}, V5 {f['census V5'][0]:.4f} | dense, T=1e4: "
                     f"maxV {f['maxV T=10000'][0]:.4f}+-{f['maxV T=10000'][1]:.4f} (sample max {f['maxV(sample max) T=10000'][0]:.4f}), "
                     f"V5 {f['V5 T=10000'][0]:.4f}+-{f['V5 T=10000'][1]:.4f} (halved {f['V5 halved T=10000'][0]:.4f}; F=1.6 {f['V5 F=1.6 T=10000'][0]:.4f})")
        lines.append(f"{'':12s} sampling of the maximum, T=1e4: largest sample over all / even / odd samples "
                     f"{f['maxV(sample max) T=10000'][0]:.4f} / {f['maxV(even samples) T=10000'][0]:.4f} / "
                     f"{f['maxV(odd samples) T=10000'][0]:.4f}")
        lines.append(f"{'':12s} vs T: maxV " + " ".join(f"{t:.0e}:{f[f'maxV T={t}'][0]:.4f}" for t in T)
                     + " | V5 " + " ".join(f"{t:.0e}:{f[f'V5 T={t}'][0]:.4f}" for t in T))
        lines.append(f"{'':12s} regular (SALI n): maxV " + " ".join(f"{n:.0e}:{f[f'maxVreg n={n}'][0]:.4f}" for n in SALI_N)
                     + " | V5 " + " ".join(f"{n:.0e}:{f[f'V5reg n={n}'][0]:.4f}" for n in SALI_N))
    res["per_islet"] = {f"{k[0]} {k[1]}": v for k, v in per.items()}
    return res, lines


def full():
    p = os.path.join(OUT, "p1_full.jsonl")
    if not os.path.exists(p):
        return None, ["(full-islet curves not measured yet)"]
    fr = json.load(open(os.path.join(OUT, "full_report.json")))["islets"]
    cen = {c["family"] + " " + c["label"]: c for c in json.load(open(os.path.join(OUT, "census.json")))["islets"] if c.get("window")}
    corr = _pitchfork("p1_pitchfork_full.jsonl", lambda r: (r["key"], round(r["K"], 12)))
    rows = {}
    n_corr = 0
    for r in map(json.loads, open(p)):
        c_ = corr.get((r["key"], round(r["K"], 12)))
        if c_ is not None:
            r, n_corr = c_, n_corr + 1
        rows.setdefault(r["key"], []).append(r)
    per = {}
    for key, rr in rows.items():
        rr = sorted(rr, key=lambda r: r["K"])
        w = cen[key]["window"]
        Ks = [w["Ki"]] + [r["K"] for r in rr] + [w["Kf"]]
        d = dict(Ki=rr[0]["Ki"], fam=rr[0]["fam"], n=len(rr))
        for ti, t in enumerate((1000, 10000, 30000)):
            for fi, f in enumerate((1.3, 1.6)):
                Vs = [0.0] + [r["V"][fi][ti] for r in rr] + [0.0]
                d[f"V5|F={f}|T={t}"] = trap(Ks, Vs)
                d[f"maxV|F={f}|T={t}"] = max(Vs)
                if f == 1.3:
                    hk, hv = halve(Ks, Vs, int(np.argmax(Vs)))
                    d[f"V5half|T={t}"] = trap(hk, hv)
        d["stored_maxV"], d["stored_V5"] = fr[key]["maxV_curve"], fr[key]["V5"]
        vmax = max(r["V"][0][1] for r in rr)
        d["X_V1.6>1.05V1.3"] = sorted({round((r["K"] - w["Ki"]) / (w["Kf"] - w["Ki"]), 2) for r in rr
                                       if r["V"][0][1] > 0.01 * vmax and r["V"][1][1] > 1.05 * r["V"][0][1]})
        per[key] = d
    res, lines = {"pitchfork_corrected_samples": n_corr}, [f"full: type II samples past the pitchfork taken from p1_pitchfork_full.jsonl: {n_corr}"]
    for fam in FAMS:
        dd = sorted([d for d in per.values() if d["fam"] == fam], key=lambda d: d["Ki"])
        if len(dd) < 3:  # partial file (run in progress): no fit
            lines.append(f"full {fam:12s}: {len(dd)} islet(s) so far, no fit")
            continue
        Ki = [d["Ki"] for d in dd]
        f = {"stored maxV": fit(Ki, [d["stored_maxV"] for d in dd]), "stored V5": fit(Ki, [d["stored_V5"] for d in dd])}
        for t in (1000, 10000, 30000):
            for fb in (1.3, 1.6):
                f[f"maxV F={fb} T={t}"] = fit(Ki, [d[f"maxV|F={fb}|T={t}"] for d in dd])
                f[f"V5 F={fb} T={t}"] = fit(Ki, [d[f"V5|F={fb}|T={t}"] for d in dd])
            f[f"V5 halved T={t}"] = fit(Ki, [d[f"V5half|T={t}"] for d in dd])
        r56 = [d["V5|F=1.6|T=10000"] / d["V5|F=1.3|T=10000"] for d in dd]
        xs = sorted({x for d in dd for x in d["X_V1.6>1.05V1.3"]})
        res[fam] = dict(fits=f, n=len(dd), V5_F1p6_over_F1p3_T1e4=r56, X_V1p6_gt_1p05_V1p3=xs)
        lines.append(f"full {fam:12s} V5(F=1.6)/V5(F=1.3) at T=1e4: {min(r56):.4f}-{max(r56):.4f} (median {np.median(r56):.4f}); "
                     f"X where V(1.6) > 1.05 V(1.3) at T=1e4: {xs}")
        lines.append(f"full {fam:12s} (n={len(dd)}, samples per islet {min(d['n'] for d in dd)}-{max(d['n'] for d in dd)}): stored maxV {f['stored maxV'][0]:.4f}, V5 {f['stored V5'][0]:.4f} | dense T=1e4: "
                     f"maxV {f['maxV F=1.3 T=10000'][0]:.4f}+-{f['maxV F=1.3 T=10000'][1]:.4f}, V5 {f['V5 F=1.3 T=10000'][0]:.4f}"
                     f"+-{f['V5 F=1.3 T=10000'][1]:.4f} (halved {f['V5 halved T=10000'][0]:.4f}; F=1.6 {f['V5 F=1.6 T=10000'][0]:.4f})")
    res["per_islet"] = per
    # old samples (full_classes.json, eps = 0.01) against the re-measurement at the same K: statistical, not exact
    # (K rounded to 12 decimals, current 2D islet file; see phase1_full.py; the exact code check is
    # p1_full_regression.json). Total V = sum of mult x class V at F = 1.3, T = 1e4; z in units of the old error.
    old = {}
    for c in json.load(open(os.path.join(OUT, "full_classes.json"))):
        if c["eps"] == 0.01:
            o = old.setdefault((c["key"], round(c["K"], 12)), [0.0, 0.0])
            o[0] += c["mult"] * c["V"]
            o[1] += (c["mult"] * c["err"]) ** 2
    # type II samples past the pitchfork are compared separately: there the old run had one chain throughout for 10
    # copies (right while the two new chains share one component, missing the mirror chain after they separate) and
    # two chains for K_i = 75.29-94.16, whose first merged sample it counts in every chain combination (x4; see
    # phase1_pitchfork.py check_old)
    ps = os.path.join(OUT, "p1_pitchfork_scan.jsonl")
    past = {(r["id"], round(r["K"], 12)) for r in map(json.loads, open(ps)) if r["kind"] == "full" and r["past"]} \
        if os.path.exists(ps) else set()
    cmp_ = {fam: [] for fam in FAMS}
    cmp_past = []
    for key, rr in rows.items():
        for r in rr:
            o = old.get((key, round(r["K"], 12)))
            if o is not None and o[0] > 0:
                x = (r["V"][0][1] / o[0] - 1, (r["V"][0][1] - o[0]) / np.sqrt(o[1]))
                (cmp_past if (key, round(r["K"], 12)) in past else cmp_[r["fam"]]).append(x)
    if cmp_past:
        rel = np.array([x[0] for x in cmp_past])
        res["old_samples_past_pitchfork"] = dict(n=len(rel), ratio=[float(1 + v) for v in rel])
        lines.append(f"full type II      old samples past the pitchfork (n={len(rel)}, compared separately): V/V_old "
                     + " ".join(f"{1 + v:.2f}" for v in sorted(rel)))
    res["old_samples"] = {}
    for fam in FAMS:
        if not cmp_[fam]:
            continue
        rel, z = np.array(cmp_[fam]).T
        res["old_samples"][fam] = dict(n=len(rel), rel_mean=float(rel.mean()), rel_median_abs=float(np.median(np.abs(rel))),
                                       rel_max_abs=float(np.abs(rel).max()), z_mean=float(z.mean()),
                                       z_median_abs=float(np.median(np.abs(z))), z_max_abs=float(np.abs(z).max()))
        x = res["old_samples"][fam]
        lines.append(f"full {fam:12s} old samples re-measured (n={x['n']}): V/V_old - 1 mean {x['rel_mean']:+.2e}, "
                     f"median |.| {x['rel_median_abs']:.1e}, max {x['rel_max_abs']:.1e}; in old errors: mean {x['z_mean']:+.2f}, "
                     f"median |z| {x['z_median_abs']:.2f}, max {x['z_max_abs']:.2f}")
    return res, lines


if __name__ == "__main__":
    out = {}
    s, l1 = sync()
    out["sync"] = s
    f_, l2 = full()
    out["full"] = f_
    json.dump(out, open(os.path.join(OUT, "p1_curves_report.json"), "w"), indent=1)
    print("\n".join(l1 + l2))
    print("wrote results/coupled_maps_4D/p1_curves_report.json")
