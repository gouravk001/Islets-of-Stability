"""
Report of Phase 1 at the peaks (phase1_peaks.py): box convergence, observation-time dependence, regularity of the
survivors, Monte Carlo noise of values and exponents, and the peak-hypervolume exponents for every definition.

    python phase1_report.py        # -> results/coupled_maps_4D/p1_peaks_report.json (and a printed summary)
"""
import os, sys  # noqa: E401  -- repository paths, see project_paths.py at the repository root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from project_paths import R2D, R4D  # noqa: E402,F401
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = R4D
FAMS = ("accelerator", "type II", "type I")


def fit(K, Y):
    K, Y = np.asarray(K, float), np.asarray(Y, float)
    ok = Y > 0
    (s, _), cov = np.polyfit(np.log10(K[ok]), np.log10(Y[ok]), 1, cov=True)
    return float(s), float(np.sqrt(cov[0, 0]))


def main():
    rows = [json.loads(l) for l in open(os.path.join(OUT, "p1_peaks.jsonl"))]
    F = rows[0]["factors"]
    T = rows[0]["checkpoints"]
    f13 = F.index(1.3)
    t4 = T.index(10000)
    rep = {"factors": F, "checkpoints": T}
    lines = []
    # ---- A. box convergence
    for eps in (0.01, 0.0):
        rr = [r for r in rows if r["eps"] == eps]
        A = {}
        for fi, f in enumerate(F):
            for ti, t in enumerate(T):
                rat = [r["V"][fi][ti] / r["V"][f13][ti] for r in rr if r["V"][f13][ti] > 0]
                A[f"F={f}|T={t}"] = dict(min=float(np.min(rat)), max=float(np.max(rat)), median=float(np.median(rat)))
        edge = {f"F={f}": float(max(r["edge"][fi][t4] for r in rr)) for fi, f in enumerate(F)}
        outside = {f"F={f}": float(max(r["from_outside_base"][fi][t4] for r in rr)) for fi, f in enumerate(F)}
        rep[f"box_eps{eps}"] = dict(ratio_to_F1p3=A, max_edge_T1e4=edge, max_share_from_outside_base_T1e4=outside,
                                    census_check=float(max(abs(r["V"][f13][t4] / r["maxV_census"] - 1) for r in rr)) if eps == 0.01 else None)
        lines.append(f"[A] eps={eps}: V(F)/V(1.3) at T=1e4, range over {len(rr)} islets: " + "; ".join(
            f"F={f}: {A[f'F={f}|T=10000']['min']:.4f}-{A[f'F={f}|T=10000']['max']:.4f}" for f in F))
        lines.append(f"    at T=1e6: " + "; ".join(f"F={f}: {A[f'F={f}|T=1000000']['min']:.4f}-{A[f'F={f}|T=1000000']['max']:.4f}" for f in F if f > 1.3))
        lines.append(f"    max edge fraction (T=1e4): " + ", ".join(f"F={f}: {e:.4f}" for f, e in [(f, edge[f'F={f}']) for f in F])
                     + f"; max share of survivors from outside the 1.3 box: " + ", ".join(f"{outside[f'F={f}']:.4f}" for f in F if f > 1.3))
        if eps == 0.01:
            lines.append(f"    reproduction of the census values (F=1.3, T=1e4): max |V/census - 1| = {rep['box_eps0.01']['census_check']:.1e}")
    # ---- B. observation time and exponents at the census peaks
    B = {}
    for eps in (0.01, 0.0):
        for fam in FAMS:
            rr = sorted([r for r in rows if r["eps"] == eps and r["family"] == fam], key=lambda r: r["Ki"])
            Ki = [r["Ki"] for r in rr]
            for ti, t in enumerate(T):
                B[f"eps={eps}|{fam}|T={t}"] = fit(Ki, [r["V"][f13][ti] for r in rr])
            ret = [[r["V"][f13][ti] / r["V"][f13][t4] for ti in range(len(T))] for r in rr]
            B[f"eps={eps}|{fam}|V(T)/V(1e4) range"] = [[float(min(x[ti] for x in ret)), float(max(x[ti] for x in ret))] for ti in range(len(T))]
    rep["T_dependence"] = B
    for eps in (0.01, 0.0):
        for fam in FAMS:
            lines.append(f"[B] eps={eps} {fam:12s} max V4 exponent vs T: " + "  ".join(
                f"{t:.0e}: {B[f'eps={eps}|{fam}|T={t}'][0]:.4f}" for t in T))
    # ---- C. regularity
    C = {}
    crits = [k for k in rows[0]["regular"]]
    for eps in (0.01, 0.0):
        for fam in FAMS:
            rr = sorted([r for r in rows if r["eps"] == eps and r["family"] == fam], key=lambda r: r["Ki"])
            Ki = [r["Ki"] for r in rr]
            for c in crits:
                fr = [r["regular"][c]["frac_regular"][f13] for r in rr]
                vreg = [r["regular"][c]["V_reg"][f13] for r in rr]
                C[f"eps={eps}|{fam}|{c}"] = dict(frac_min=float(min(fr)), frac_max=float(max(fr)), frac_median=float(np.median(fr)),
                                                 exponent=fit(Ki, vreg) if min(vreg) > 0 else None,
                                                 frac_first=float(fr[0]), frac_rest_median=float(np.median(fr[1:])))
    rep["regularity"] = C
    for eps in (0.01, 0.0):
        for fam in FAMS:
            s = "  ".join(f"{c.replace('sali_', 'SALI ')}: {C[f'eps={eps}|{fam}|{c}']['frac_min']:.3f}-{C[f'eps={eps}|{fam}|{c}']['frac_max']:.3f}"
                          for c in crits if c.startswith("sali_") and "&" not in c)
            lines.append(f"[C] eps={eps} {fam:12s} regular fraction (F=1.3 survivors at T=1e4): {s}")
            s = "  ".join(f"{c}: {C[f'eps={eps}|{fam}|{c}']['frac_median']:.3f}" for c in crits if c.startswith("drift16384") and c.endswith(("1e-08", "1e-07", "1e-06", "1e-05")))
            lines.append(f"    drift (median over copies): {s}")
            s = "  ".join(f"{c}: {C[f'eps={eps}|{fam}|{c}']['exponent'][0]:.4f}" for c in crits
                          if C[f'eps={eps}|{fam}|{c}']['exponent'] and (c.startswith("sali_") or c in ("drift16384<1e-06",)))
            lines.append(f"    exponent of the regular peak hypervolume: {s}")
    # ---- D. Monte Carlo noise from independent seeds
    sp = os.environ.get("P1_SEEDS", os.path.join(OUT, "p1_seeds.jsonl"))  # override: e.g. v1_backup/p1_seeds_1to8.jsonl
    if os.path.exists(sp):
        S = [json.loads(l) for l in open(sp)]
        seeds = sorted({x["seed"] for x in S})
        D = {}
        by = {}
        for x in S:
            by.setdefault(x["i"], {})[x["seed"]] = x
        ratio_sd = []
        for i, d in by.items():
            if len(d) < len(seeds):
                continue
            v = np.array([d[s]["V"][f13][1] for s in seeds])
            e = np.array([d[s]["V_err"][f13][1] for s in seeds])
            ratio_sd.append(v.std(ddof=1) / e.mean())
        D["sd_over_binomial_error"] = dict(median=float(np.median(ratio_sd)), min=float(np.min(ratio_sd)), max=float(np.max(ratio_sd)), n=len(ratio_sd))
        lines.append(f"[D] seed-to-seed sd of V(F=1.3, T=1e4) / mean binomial error: median {np.median(ratio_sd):.2f} "
                     f"({np.min(ratio_sd):.2f}-{np.max(ratio_sd):.2f}, {len(ratio_sd)} islets)")
        meta = {r["i"]: r for r in rows if r["eps"] == 0.01}
        for fam in FAMS:
            ids = sorted([i for i in by if meta[i]["family"] == fam and len(by[i]) == len(seeds)], key=lambda i: meta[i]["Ki"])
            Ki = [meta[i]["Ki"] for i in ids]
            for fi, f in enumerate(F):
                for ti, t in enumerate([1000, 10000, 30000]):
                    crn = [fit(Ki, [by[i][s]["V"][fi][ti] for i in ids])[0] for s in seeds]
                    rng = np.random.default_rng(3)
                    ind = []
                    for _ in range(200):  # independent seeds per islet (random assignment)
                        pick = rng.integers(0, len(seeds), len(ids))
                        ind.append(fit(Ki, [by[i][seeds[p]]["V"][fi][ti] for i, p in zip(ids, pick)])[0])
                    D[f"{fam}|F={f}|T={t}"] = dict(crn_mean=float(np.mean(crn)), crn_sd=float(np.std(crn, ddof=1)),
                                                   indep_mean=float(np.mean(ind)), indep_sd=float(np.std(ind, ddof=1)))
            x = D[f"{fam}|F=1.3|T=10000"]
            lines.append(f"    {fam:12s} max V4 exponent (F=1.3, T=1e4) over seeds: common random numbers {x['crn_mean']:.4f} +- {x['crn_sd']:.4f} (sd); "
                         f"independent seeds per islet {x['indep_mean']:.4f} +- {x['indep_sd']:.4f}")
            x2 = D[f"{fam}|F=2.0|T=10000"]
            lines.append(f"    {fam:12s} F=2.0: {x2['crn_mean']:.4f} +- {x2['crn_sd']:.4f}; difference F=2.0 - F=1.3 per seed (common sample): "
                         + f"{np.mean([fit(Ki, [by[i][s]['V'][F.index(2.0)][1] for i in ids])[0] - fit(Ki, [by[i][s]['V'][f13][1] for i in ids])[0] for s in seeds]):+.5f}")
        rep["seeds"] = D
        # ---- D2. correlation of the seed deviations between islets (seed 0 = the census sample included), and the
        #          exponent error propagated from the binomial errors (validated: p1_binomial_check.json) through
        #          the least-squares slope, for independent seeds per islet and for one common seed (mean correlation)
        D2 = {}
        for fam in FAMS:
            ids = sorted([i for i in by if meta[i]["family"] == fam and len(by[i]) == len(seeds)], key=lambda i: meta[i]["Ki"])
            x = np.log10([meta[i]["Ki"] for i in ids])
            xc = x - x.mean()
            S2 = float((xc ** 2).sum())
            sig = np.array([meta[i]["V_err"][f13][t4] / meta[i]["V"][f13][t4] / np.log(10) for i in ids])
            Z = np.array([[meta[i]["V"][f13][t4]] + [by[i][s]["V"][f13][1] for s in seeds] for i in ids])
            Z = (Z - Z.mean(1, keepdims=True)) / Z.mean(1, keepdims=True)
            R = np.corrcoef(Z)
            rho = float(R[np.triu_indices(len(ids), 1)].mean())
            Rs = np.full_like(R, rho)
            np.fill_diagonal(Rs, 1.0)
            D2[fam] = dict(mean_pair_correlation=rho, n_samples_per_islet=1 + len(seeds),
                           exponent_sd_independent=float(np.sqrt((xc ** 2 * sig ** 2).sum()) / S2),
                           exponent_sd_common_seed=float(np.sqrt(xc @ (Rs * np.outer(sig, sig)) @ xc) / S2),
                           exponent_sd_common_seed_full_matrix=float(np.sqrt(max(xc @ (R * np.outer(sig, sig)) @ xc, 0.0)) / S2))
            lines.append(f"[D2] {fam:12s} seed deviations: mean correlation between islets {rho:.2f}; exponent MC sd propagated "
                         f"from the binomial errors: independent {D2[fam]['exponent_sd_independent']:.4f}, common seed "
                         f"{D2[fam]['exponent_sd_common_seed']:.4f} (full matrix {D2[fam]['exponent_sd_common_seed_full_matrix']:.4f})")
        rep["seed_correlation"] = D2
        # ---- D3. significance of the T-dependence. The exponents at different T are fitted on the same orbits, so
        #          most of their Monte Carlo noise is common; the noise of the difference is measured directly as its
        #          scatter over the samples (seed 0 = the census sample, from p1_peaks.jsonl, and the seeds). Also the
        #          census exponent against the mean of all samples (the Monte Carlo-converged value at the census K).
        D3 = {}
        tcols = [T.index(t) for t in (1000, 10000, 30000)]
        for fam in FAMS:
            ids = sorted([i for i in by if meta[i]["family"] == fam and len(by[i]) == len(seeds)], key=lambda i: meta[i]["Ki"])
            Ki = [meta[i]["Ki"] for i in ids]
            ex = [[fit(Ki, [meta[i]["V"][f13][tc] for i in ids])[0] for tc in tcols]]
            ex += [[fit(Ki, [by[i][s]["V"][f13][tc] for i in ids])[0] for tc in range(3)] for s in seeds]
            ex = np.array(ex)  # rows: seed 0, seeds...; columns: T = 1e3, 1e4, 3e4
            d13, d34 = ex[:, 0] - ex[:, 1], ex[:, 2] - ex[:, 1]
            D3[fam] = dict(n_samples=len(ex),
                           diff_1e3_minus_1e4=dict(mean=float(d13.mean()), sd=float(d13.std(ddof=1))),
                           diff_3e4_minus_1e4=dict(mean=float(d34.mean()), sd=float(d34.std(ddof=1))),
                           exponent_T1e4_census=float(ex[0, 1]),
                           exponent_T1e4_mean=float(ex[:, 1].mean()), exponent_T1e4_sd=float(ex[:, 1].std(ddof=1)),
                           exponent_T1e4_sem=float(ex[:, 1].std(ddof=1) / np.sqrt(len(ex))))
            x = D3[fam]
            lines.append(f"[D3] {fam:12s} exponent(1e3) - exponent(1e4) = {x['diff_1e3_minus_1e4']['mean']:+.4f} "
                         f"(sd per sample {x['diff_1e3_minus_1e4']['sd']:.4f}); exponent(3e4) - exponent(1e4) = "
                         f"{x['diff_3e4_minus_1e4']['mean']:+.4f} (sd {x['diff_3e4_minus_1e4']['sd']:.4f}); T = 1e4: census "
                         f"{x['exponent_T1e4_census']:.4f}, mean of {x['n_samples']} samples {x['exponent_T1e4_mean']:.4f} "
                         f"+- {x['exponent_T1e4_sem']:.4f} (sd {x['exponent_T1e4_sd']:.4f})")
        rep["T_significance"] = D3
    # ---- E. exponent against T on subsets of copies (small-copy corrections)
    E = {}
    for eps in (0.01, 0.0):
        for fam in FAMS:
            rr = sorted([r for r in rows if r["eps"] == eps and r["family"] == fam], key=lambda r: r["Ki"])
            if fam == "accelerator":
                subsets = [(f"n>={m}", [r for r in rr if int(r["label"].split("=")[1]) >= m]) for m in (1, 2, 3, 4, 5)]
            else:
                subsets = [(f"without first {d}", rr[d:]) for d in (0, 1, 2)]
            for name, sub in subsets:
                Ki = [r["Ki"] for r in sub]
                ex = [fit(Ki, [r["V"][f13][ti] for r in sub]) for ti in range(len(T))]
                E[f"eps={eps}|{fam}|{name}"] = dict(n=len(sub), V4_vs_T=ex, spread_over_T=float(max(a for a, _ in ex) - min(a for a, _ in ex)),
                                                    V_reg_sali1e6=fit(Ki, [r["regular"]["sali_1000000"]["V_reg"][f13] for r in sub]))
            lines.append(f"[E] eps={eps} {fam:12s} spread of the max V4 exponent over T: " + "; ".join(
                f"{name} {E[f'eps={eps}|{fam}|{name}']['spread_over_T']:.3f}" for name, _ in subsets))
    rep["subsets"] = E
    # ---- F. classifier check: SALI(1e6)-regular survivors must not leave the box; chaotic ones still inside at 1e6
    Fc = {}
    SURV_DIR = os.path.join(OUT, "p1_survivors")
    if not os.path.isdir(SURV_DIR):  # repository version: the per-orbit files are not included (07 README)
        Fc = json.load(open(os.path.join(OUT, "p1_peaks_report.json")))["classifier_check"]
        lines.append("[F] p1_survivors/ (written by phase1_peaks.py run, 40 MB) is not in this repository: "
                     "section F copied from the stored p1_peaks_report.json")
    for eps in ((0.01, 0.0) if os.path.isdir(SURV_DIR) else ()):
        for fam in FAMS:
            n_esc, n_reg, still = 0, 0, []
            for r in [r for r in rows if r["eps"] == eps and r["family"] == fam]:
                z = np.load(os.path.join(OUT, "p1_survivors", f"{r['i']}_{eps}.npz"))
                s = z["inbox"][:, f13]
                reg = (z["ftle"][s, -1] < 0.05) & (z["sali"][s, -1] > 1e-8)
                e = z["esc"][s, f13]
                n_esc += int((e[reg] <= T[-1]).sum())
                n_reg += int(reg.sum())
                still.append(float((e[~reg] > T[-1]).mean()))
            Fc[f"eps={eps}|{fam}"] = dict(sali_regular=n_reg, sali_regular_escaped_by_1e6=n_esc,
                                          chaotic_still_inside_at_1e6=[float(min(still)), float(max(still))])
            lines.append(f"[F] eps={eps} {fam:12s} SALI(1e6)-regular survivors leaving the 1.3 box by T = 1e6: {n_esc} of {n_reg}; "
                         f"SALI-chaotic still inside at 1e6: {min(still):.2f}-{max(still):.2f}")
    rep["classifier_check"] = Fc
    # ---- G. coupling-retained fraction at the peak (eps = 0.01 over eps = 0 at the same K), leak test and regular part
    G = {}
    byk = {(r["i"], r["eps"]): r for r in rows}
    for fam in FAMS:
        ids = sorted({r["i"] for r in rows if r["family"] == fam}, key=lambda i: byk[(i, 0.01)]["Ki"])
        assert all(abs(byk[(i, 0.01)]["K"] - byk[(i, 0.0)]["K"]) < 1e-12 for i in ids)
        G[fam] = dict(Ki=[byk[(i, 0.01)]["Ki"] for i in ids],
                      V4_T1e4=[byk[(i, 0.01)]["V"][f13][t4] / byk[(i, 0.0)]["V"][f13][t4] for i in ids],
                      V_reg_sali1e6=[byk[(i, 0.01)]["regular"]["sali_1000000"]["V_reg"][f13]
                                     / byk[(i, 0.0)]["regular"]["sali_1000000"]["V_reg"][f13] for i in ids])
        lines.append(f"[G] {fam:12s} retained fraction eps 0.01 / 0: V4(1e4) " + " ".join(f"{v:.3f}" for v in G[fam]["V4_T1e4"])
                     + " | V_reg " + " ".join(f"{v:.3f}" for v in G[fam]["V_reg_sali1e6"]))
    rep["retained_fraction"] = G
    json.dump(rep, open(os.path.join(OUT, "p1_peaks_report.json"), "w"), indent=1)
    print("\n".join(lines))
    print("wrote results/coupled_maps_4D/p1_peaks_report.json")


if __name__ == "__main__":
    main()
