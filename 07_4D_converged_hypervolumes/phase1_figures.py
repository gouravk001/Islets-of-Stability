"""
Article figures of the 4D section from the Phase 1 results (decisions of 2026-11-29, RESULTS_REGISTRY.md B7); they
replace power_laws_4d.png, v4_curves_rescaled.png (phase3_census.report: census samples, census maxima) and
full_islets.png (phase3_full.report: full islets at the synchronized census peak).

  p1_power_laws_4d.png      synchronized 4D window, max V4 (largest sample re-measured independently, "10x") and V5
                            (dense + fine samples) against K_i, with the fits of p1_final.json
  p1_v4_curves_rescaled.png K_i^4 V4 against (K - K_i) K_i on the dense + fine samples (type II past the pitchfork
                            with the corrected treatment), T = 1e4, box 1.3
  p1_full_islets.png        full islet at its maximum (10x, all island combinations) and its synchronized
                            (diagonal) part; share of the off-diagonal classes there

    python phase1_figures.py     (after phase1_final.py)
"""
import os, sys  # noqa: E401  -- repository paths, see project_paths.py at the repository root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from project_paths import R2D, R4D  # noqa: E402,F401
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
OUT = R4D
FAMS = ("accelerator", "type II", "type I")
COL = dict(zip(FAMS, ("tab:red", "tab:green", "tab:purple")))
MK = dict(zip(FAMS, ("o", "s", "^")))          # one marker and line style per family, so that the figures can be
LSF = dict(zip(FAMS, ("-", "--", "-.")))       # read in black and white
L = lambda f: [json.loads(l) for l in open(os.path.join(OUT, f))]  # noqa: E731


def main():
    R = json.load(open(os.path.join(OUT, "p1_final.json")))
    fits = json.load(open(os.path.join(OUT, "fits.json")))
    cen = {(c["family"], c["label"]): c for c in json.load(open(os.path.join(OUT, "census.json")))["islets"] if c.get("window")}

    # power laws (synchronized)
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))
    for fam in FAMS:
        d = R["sync"][fam]
        Ki = np.array(d["Ki"])
        dK = np.array([cen[(fam, lab)]["dK"] for lab in d["labels"]])
        series = (("dK", dK, fits[fam]["dK"]["slope"]), ("maxV", np.array(d["tenx"]), d["maxV4"]["value"]),
                  ("V5", np.array(d["V5_values"]), d["V5"]["value"]))
        for ax, (key, y, s) in zip(axes, series):
            c = np.polyfit(np.log10(Ki), np.log10(y), 1)
            ax.loglog(Ki, y, MK[fam], color=COL[fam], label=f"{fam}: {s:.3f}")
            xs = np.linspace(Ki.min(), Ki.max(), 50)
            ax.loglog(xs, 10 ** np.polyval(c, np.log10(xs)), linestyle=LSF[fam], lw=1, color=COL[fam])
    for ax, t, th in zip(axes, (r"4D length $\Delta K$", r"peak hypervolume max $V_4$", r"5D volume $\int V_4\,dK$"),
                         (-1, -4, -5)):
        ax.set_title(f"{t}  —  expected slope {th}")
        ax.set_xlabel(r"$K_i$")
        ax.grid(alpha=0.3, which="both")
        ax.legend(fontsize=8, title="fitted slope", title_fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "p1_power_laws_4d.png"), dpi=140)
    plt.close(fig)

    # rescaled curves (synchronized; dense + fine, pitchfork-corrected)
    corr = {(r["i"], round(r["K"], 12)): r for r in L("p1_pitchfork_sync.jsonl")}
    rows = {}
    for f in ("p1_curves.jsonl", "p1_finepeak.jsonl"):
        for r in L(f):
            r = corr.get((r["i"], round(r["K"], 12)), r) if f == "p1_curves.jsonl" else r
            rows.setdefault((r["family"], r["label"]), []).append((r["K"], r["V"][1][2] if r["ok"] else 0.0))
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.9))
    for ax, fam in zip(axes, FAMS):
        for lab in R["sync"][fam]["labels"]:
            c = cen[(fam, lab)]
            pts = sorted(rows[(fam, lab)])
            K = np.array([c["window"]["Ki"]] + [p[0] for p in pts] + [c["window"]["Kf"]])
            V = np.array([0.0] + [p[1] for p in pts] + [0.0])
            ax.plot((K - c["Ki"]) * c["Ki"], V * c["Ki"] ** 4, lw=0.8, label=lab)
        ax.set_title(f"{fam}: rescaled $V_4(K)$", fontsize=10)
        ax.set_xlabel(r"$(K-K_i)\,K_i$")
        ax.set_ylabel(r"$K_i^4\,V_4$")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=5, ncol=2)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "p1_v4_curves_rescaled.png"), dpi=140)
    plt.close(fig)

    # full islets at their maxima
    pk = {r["key"]: r for r in L("p1_finepeak_full_peak.jsonl")}
    pk.update({r["key"]: r for r in L("p1_full_dense2_peak.jsonl")})  # 10x at a densified largest sample
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    for fam in FAMS:
        d = R["full"][fam]
        Ki = np.array(d["Ki"])
        V = np.array(d["tenx"])
        diag = np.array([sum(c["mult"] * c["V"][0][1] for c in pk[k]["classes"]
                             if c.get("found") and c["a"] == c["b"] and c["k"] == 0) for k in d["keys"]])
        axes[0].loglog(Ki, V, marker=MK[fam], linestyle="-", color=COL[fam], ms=4, lw=1,
                       label=f"{fam}: full, slope {d['maxV4']['value']:.3f}")
        axes[0].loglog(Ki, diag, marker=MK[fam], mfc="white", linestyle=":", color=COL[fam], ms=4, lw=1,
                       label=f"{fam}: synchronized part")
        axes[1].plot(Ki, d["off_share"], marker=MK[fam], linestyle=LSF[fam], color=COL[fam], ms=4, lw=1, label=fam)
    axes[0].set_xlabel(r"$K_i$")
    axes[0].set_ylabel(r"max $V_4$")
    axes[0].set_title(r"Full 4D islet at its maximum and its synchronized part ($\epsilon$ = 0.01)")
    axes[0].grid(alpha=0.3, which="both")
    axes[0].legend(fontsize=7)
    axes[1].set_xlabel(r"$K_i$")
    axes[1].set_ylabel("share of the hypervolume in off-diagonal islands")
    axes[1].set_ylim(0, 1)
    axes[1].set_title("Off-diagonal share is the same for every copy")
    axes[1].grid(alpha=0.3)
    axes[1].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "p1_full_islets.png"), dpi=140)
    plt.close(fig)
    print("written: p1_power_laws_4d.png, p1_v4_curves_rescaled.png, p1_full_islets.png")


if __name__ == "__main__":
    main()
