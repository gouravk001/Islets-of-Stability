"""
Phase 3, item 5 (RESULTS_REGISTRY.md B8): are the leakage and its exponent the same for every copy of a family?

The copy spreads of p3_leak_report.json R3 and the pooled exponents of R4 say how much the copies differ, not whether
the differences exceed the Monte Carlo noise. The noise is estimated here by a bootstrap over the initial points of
group D (all 41 copies, 1e5 points, T = 1e6). All runs of all copies use the same uniform numbers
u = default_rng(1).uniform(-1, 1, (N, 4)), mapped into each copy's box, so point i is the same relative position in
every run (every eps, the eps = 0 control) of every copy of a family. The estimates are therefore correlated -- the
eps run with its control, and one copy with another (common random numbers) -- and the bootstrap resamples the point
indices jointly: one draw of N indices with replacement is applied to every run of every copy of the family, and the
statistics are recomputed for each of NBOOT draws. Tests of equality between copies use the full bootstrap covariance
matrix of the copy estimates (generalized least squares), not independent errors: positively correlated errors make
the differences between copies more precise, and ignoring that would make the test too lenient.

For each copy and T = 1e4, 1e5, 1e6:
  L(eps, T) as in the paper (normalized at 1e3, divided by the control) and its bootstrap standard error;
  alpha_copy(T): slope of log10(1 - L) against log10(eps) for eps = 1e-4, 3e-4, 1e-3, 3e-3 (the paper's fit for
           one copy), and its bootstrap standard error.
For each family, for all copies and for the copies with K_i > 40:
  equality test of alpha and of L (each eps): chi^2 = r^T C^-1 r, r = v - m 1, m the GLS mean, C the bootstrap
           covariance of the copy estimates, J - 1 degrees of freedom; also chi^2 with the diagonal of C only
           (independent errors) and the median correlation between the copies' bootstrap estimates;
  Spearman correlation of L with K_i within the copies K_i > 40 (is there still a trend?).

    python phase3_copies.py      # -> results/coupled_maps_4D/p3_copies.json   (light: NumPy, single thread, ~1 min)
"""
import os, sys  # noqa: E401  -- repository paths, see project_paths.py at the repository root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from project_paths import R2D, R4D  # noqa: E402,F401
import json
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
OUT = R4D
RUN = os.path.join(OUT, "p3_leak.jsonl")
NBOOT = 1000
CHUNK = 100
SEED = 20261129
T0 = 1000
TS = (10_000, 100_000, 1_000_000)
EPS_ALPHA = (1e-4, 3e-4, 1e-3, 3e-3)
FAMS = ("accelerator", "type II", "type I")
KI_CENSUS = {c["family"] + " " + c["label"]: c["Ki"] for c in json.load(open(os.path.join(OUT, "census.json")))["islets"]}


def ki(label):
    if label.startswith("accelerator"):
        return 2 * np.pi * int(label.split("=")[1])
    return float(label.split("=")[1])


def alive(row, T):
    """Indicator per point: still inside (and, for type I, still assigned to its island) at step T."""
    from phase3_leak import fname
    z = np.load(fname(row["key"]))
    cps = list(z["checkpoints"])
    j = cps.index(T)
    a = z["esc"] > T
    if "assigned" in z.files:
        a &= z["assigned"][:, j]
    return a


def slope(le, ll):
    """OLS slope of ll against le along the last axis."""
    x = le - le.mean()
    return (ll - ll.mean(axis=-1, keepdims=True)) @ x / (x @ x)


def equality(v, boot):
    """v (J,) copy estimates, boot (B, J) their joint bootstrap replicates."""
    v = np.asarray(v, float)
    C = np.cov(boot, rowvar=False)
    J = len(v)
    one = np.ones(J)
    Ci = np.linalg.inv(C)
    m = float(one @ Ci @ v / (one @ Ci @ one))
    r = v - m
    chi2 = float(r @ Ci @ r)
    d = np.diag(C)
    wd = 1 / d
    md = float(np.sum(wd * v) / np.sum(wd))
    chi2_ind = float(np.sum(wd * (v - md) ** 2))
    R = C / np.sqrt(np.outer(d, d))
    # intrinsic scatter between copies: E sum (v_k - vbar)^2 = sum (mu_k - mubar)^2 + tr C - 1'C1 / J
    ss = float(np.sum((v - v.mean()) ** 2))
    noise = float(np.trace(C) - one @ C @ one / J)
    return dict(n=J, gls_mean=m, chi2=chi2, dof=J - 1, p=float(stats.chi2.sf(chi2, J - 1)),
                chi2_independent=chi2_ind, p_independent=float(stats.chi2.sf(chi2_ind, J - 1)),
                median_corr=float(np.median(R[np.triu_indices(J, 1)])), median_se=float(np.median(np.sqrt(d))),
                sd_between=float(np.sqrt(ss / (J - 1))), sd_noise=float(np.sqrt(max(noise, 0) / (J - 1))),
                sigma_int=float(np.sqrt(max(ss - noise, 0) / (J - 1))),
                min=float(v.min()), max=float(v.max()), spread_rel=float(np.ptp(v) / np.mean(v)))


def main():
    rows = [json.loads(l) for l in open(RUN)]
    D = [r for r in rows if r["T_max"] == 1_000_000 and r["N"] == 100_000]
    out = dict(method=__doc__.strip().split("\n\n")[1], n_boot=NBOOT, T=list(TS), eps_alpha=list(EPS_ALPHA),
               copies={}, families={})
    le = np.log10(np.array(EPS_ALPHA))
    for fi, fam in enumerate(FAMS):
        labs = sorted({r["label"] for r in D if r["family"] == fam}, key=ki)
        bootL, bootA = {}, {}
        for lab in labs:
            runs = {r["eps"]: r for r in D if r["label"] == lab}
            eps_all = sorted(e for e in runs if e > 0)
            cols, idx = [], {}
            for e in [0.0] + eps_all:
                for T in (T0,) + TS:
                    idx[(e, T)] = len(cols)
                    cols.append(alive(runs[e], T))
            A = np.stack(cols, axis=1).astype(np.float32)
            N = A.shape[0]
            full = A.sum(axis=0, dtype=np.float64)
            boots = []
            for b0 in range(0, NBOOT, CHUNK):
                # the same index draws for every copy of the family (seeded by family and chunk)
                rng = np.random.default_rng([SEED, fi, b0])
                W = np.stack([np.bincount(rng.integers(0, N, N), minlength=N)
                              for _ in range(min(CHUNK, NBOOT - b0))]).astype(np.float32)
                boots.append(W @ A)
            Bc = np.concatenate(boots, axis=0).astype(np.float64)

            def L(counts, e, T):
                s = counts[..., idx[(e, T)]] / counts[..., idx[(e, T0)]]
                s0 = counts[..., idx[(0.0, T)]] / counts[..., idx[(0.0, T0)]]
                return s / s0

            K = runs[0.0]["K"]
            rec = dict(family=fam, Ki=ki(lab), K=K, X=(K - KI_CENSUS[lab]) * KI_CENSUS[lab], L={}, L_se={}, alpha={},
                       alpha_se={}, alpha_n_boot_valid={})
            for T in TS:
                kT = f"{T:.0e}"
                rec["L"][kT] = {f"{e:g}": float(L(full, e, T)) for e in eps_all}
                rec["L_se"][kT] = {f"{e:g}": float(np.std(L(Bc, e, T), ddof=1)) for e in eps_all}
                for e in eps_all:
                    bootL[(lab, kT, f"{e:g}")] = L(Bc, e, T)
                loss_full = np.array([1 - L(full, e, T) for e in EPS_ALPHA])
                loss_b = np.stack([1 - L(Bc, e, T) for e in EPS_ALPHA], axis=1)
                ok = (loss_b > 0).all(axis=1)
                ab = np.full(NBOOT, np.nan)
                ab[ok] = slope(le, np.log10(loss_b[ok]))
                bootA[(lab, kT)] = ab
                rec["alpha"][kT] = float(slope(le, np.log10(loss_full))) if (loss_full > 0).all() else None
                rec["alpha_se"][kT] = float(np.nanstd(ab, ddof=1)) if ok.sum() > 10 else None
                rec["alpha_n_boot_valid"][kT] = int(ok.sum())
            out["copies"][lab] = rec
            print(lab, {k: (None if v is None else round(v, 3), None if rec["alpha_se"][k] is None else round(rec["alpha_se"][k], 3))
                        for k, v in rec["alpha"].items()}, flush=True)
        cp = {k: v for k, v in out["copies"].items() if v["family"] == fam}
        # subsets: all copies; K_i > 40; copies with K_i > 40 measured at the same rescaled position X (the most
        # frequent X to 1e-4 among them, if at least 4 copies share it) -- equal X removes the residual dependence
        # on the slightly different census peak positions
        big = [l for l in labs if ki(l) > 40]
        xs = [round(cp[l]["X"], 4) for l in big]
        xm = max(set(xs), key=xs.count)
        subsets = {"": labs, "_Ki_gt_40": big}
        if xs.count(xm) >= 4:
            subsets["_same_X"] = [l for l in big if round(cp[l]["X"], 4) == xm]
        f = dict(same_X=dict(X=xm, labels=subsets.get("_same_X")), spearman_L_Ki_gt_40={})
        for T in TS:
            kT = f"{T:.0e}"
            for suf, sel in subsets.items():
                use = [l for l in sel if cp[l]["alpha"][kT] is not None]
                B = np.stack([bootA[(l, kT)] for l in use], axis=1)
                good = np.isfinite(B).all(axis=1)
                res = equality([cp[l]["alpha"][kT] for l in use], B[good])
                res.update(n_excluded=len(sel) - len(use), n_boot_used=int(good.sum()))
                f.setdefault("alpha" + suf, {})[kT] = res
            for e in cp[labs[0]]["L"][kT]:
                for suf, sel in subsets.items():
                    B = np.stack([bootL[(l, kT, e)] for l in sel], axis=1)
                    f.setdefault("L" + suf, {}).setdefault(kT, {})[e] = equality([cp[l]["L"][kT][e] for l in sel], B)
                big = [l for l in labs if ki(l) > 40]
                rho, p = stats.spearmanr([ki(l) for l in big], [cp[l]["L"][kT][e] for l in big])
                f["spearman_L_Ki_gt_40"].setdefault(kT, {})[e] = dict(rho=float(rho), p=float(p), n=len(big))
        out["families"][fam] = f
    json.dump(out, open(os.path.join(OUT, "p3_copies.json"), "w"), indent=1)
    for fam, f in out["families"].items():
        for name in [k for k in ("alpha", "alpha_Ki_gt_40", "alpha_same_X") if k in f]:
            for kT, h in f[name].items():
                print(fam, name, kT, "%.3f-%.3f GLS mean %.3f chi2/dof %.1f/%d p %.2g (independent: p %.2g) corr %.2f se %.3f"
                      % (h["min"], h["max"], h["gls_mean"], h["chi2"], h["dof"], h["p"], h["p_independent"],
                         h["median_corr"], h["median_se"]))
        for name in [k for k in ("L", "L_Ki_gt_40", "L_same_X") if k in f]:
            for kT, d in f[name].items():
                print(fam, name, kT, " | ".join("%s p %.1g (ind %.1g) r %.2f" % (e, h["p"], h["p_independent"], h["median_corr"])
                                              for e, h in d.items()))


if __name__ == "__main__":
    main()
