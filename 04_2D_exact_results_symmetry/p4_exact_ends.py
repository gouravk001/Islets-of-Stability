"""
Phase 4 (pre-submission), item E: exact window ends of the type I and II islets, and the type II islet as the
accelerator-mode islet of the map F = S o M (S(theta, p) = (-theta, -p)).

Algebra (checked numerically here):
 (1) Type I. At K = (2m+1) pi the point (pi/2, 0) lies on the period-4 orbit (pi/2, 0) -> (3 pi/2, pi) -> (3 pi/2, 0)
     -> (pi/2, pi); K cos theta = 0 at all four points, so the monodromy matrix is [[1, 1], [0, 1]]^4 = [[1, 4], [0, 1]]
     (trace exactly 2). The type I central chain reaches this orbit at the end of its window.
 (2) Type II. A period-2 orbit with x1 = S x0 is a fixed point of F = S o M (S commutes with M, so F^2 = M^2). Fixed
     points of F satisfy p = 2 theta and 2 p = -K sin theta (mod 2 pi), i.e. they lie on Fix(I_b) and Fix(S I_a);
     DF = -DM, so tr DF = -(2 + a) with a = K cos theta, and the M-monodromy matrix is DM(x0)^2 (DM(S x) = DM(x)),
     with trace (2 + a)^2 - 2 >= -2: the orbit can touch trace -2 (at a = -2) but never cross it.
     At K = 2 pi n the point (pi/2, pi) is such a fixed point with a = 0, tr DF = -2: F period-doubles; the new period-2
     orbit of F is (theta_B, pi) <-> (pi - theta_B, pi), which is the period-2 orbit (theta_B, pi) <-> (theta_B + pi, pi)
     of M (theta_B = pi - arcsin(2 pi n / K), the accelerator-mode angle); its M-monodromy trace is 2 - K_eff^2, so it is
     elliptic for 0 < K_eff < 2, i.e. up to K = sqrt((2 pi n)^2 + 4), where every type II islet ends.
     Leading order in 1/K: theta0 = pi/2 + delta, A = -K cos theta0 ~ K delta; the fixed-point condition gives
     (K - 2 pi n) K = A^2/2 - 4 A, so the orbit is born at A = 4 (K_i ~ 2 pi n - 8/K), and with X = (K - K_i) K_i,
     A = 4 - sqrt(2 X), tr DF = A - 2 = 2 - sqrt(2 X): the trace of the accelerator mode (tr DM = 2 - K_eff) at
     K_eff = sqrt(2 X), the same rescaled position. Both local maps are quadratic area-preserving maps to this order,
     so (Henon 1969) the islets agree up to an affine change of coordinates.
This script records: K_f of every type II copy against sqrt((2 pi n)^2 + 4); the central-chain end against 2 pi n;
the type I end orbit and the distance of the type I central chain from it; tr DF - (2 - sqrt(2X)) along the type II
central orbit of every census-era copy; and the rescaled area curves K_i^2 A of accelerator modes and type II islets.

    python p4_exact_ends.py      # -> results/standard_map_2D/p4_exact_ends.json
"""
import os, sys  # noqa: E401  -- repository paths, see project_paths.py at the repository root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from project_paths import R2D, R4D  # noqa: E402,F401
import json
import math
import os

import numpy as np

from fast_quadtree import TWO_PI, find_periodic_orbit, stability_window, continue_orbit, step, wrap

OUT = R2D


def orbit_at(member, q, K):
    h = min(1e-3, 0.02 / K)
    path = continue_orbit(member["x"], member["K"], q, (np.sign(K - member["K"]) or 1.0) * h, K)
    if not path or abs(path[-1][0] - K) > 1.5 * h:
        return None
    res = find_periodic_orbit(*path[-1][1], K, q)
    return None if res is None else res


def main():
    fin = json.load(open(os.path.join(OUT, "islets_final.json")))
    ext = json.load(open(os.path.join(OUT, "islets_ext500.json")))
    t2 = sorted([r for r in fin if r.get("family") == "type II (period 2)"], key=lambda r: r["Ki"])
    t2_500 = sorted(t2 + [r for r in ext if r["family"] == "type II (period 2)" and r["Ki"] > 100], key=lambda r: r["Ki"])
    t1 = sorted([r for r in fin if r.get("family") == "type I (period 4)"], key=lambda r: r["Ki"])
    acc = sorted([r for r in fin if r.get("family") == "accelerator (period 1)"], key=lambda r: r["Ki"])
    out = {}

    # ---- type II: islet end at K_eff = 2 and central-chain end (pitchfork of F) at 2 pi n
    ends, piv = [], []
    for r in t2_500:
        n = int(round(r["Kf"] / TWO_PI))
        ends.append(dict(Ki=r["Ki"], Kf=r["Kf"], exact=math.sqrt((TWO_PI * n) ** 2 + 4), n=n,
                         diff=r["Kf"] - math.sqrt((TWO_PI * n) ** 2 + 4)))
    for r in t2:
        n = int(round(r["Kf"] / TWO_PI))
        cend = [m["Kf"] for m in r["members"] if abs(m["Kf"] - TWO_PI * n) < 1e-3]
        piv.append(dict(Ki=r["Ki"], central_end=min(cend, key=lambda k: abs(k - TWO_PI * n)) if cend else None,
                        two_pi_n=TWO_PI * n))
    out["type II end"] = dict(n=len(ends), max_abs_diff=max(abs(e["diff"]) for e in ends), copies=ends,
                              Ki_range=[ends[0]["Ki"], ends[-1]["Ki"]])
    dpiv = [abs(p["central_end"] - p["two_pi_n"]) for p in piv if p["central_end"] is not None]
    out["type II central chain end at 2 pi n"] = dict(n=len(dpiv), n_copies=len(piv), max_abs_diff=max(dpiv), rows=piv)
    print(f"type II: {len(ends)} copies (K_i {ends[0]['Ki']:.2f}-{ends[-1]['Ki']:.2f}): max |K_f - sqrt((2 pi n)^2 + 4)| = "
          f"{out['type II end']['max_abs_diff']:.2e}; central chain end vs 2 pi n ({len(dpiv)} of {len(piv)}): {max(dpiv):.2e}")

    # ---- the period-2 orbit (theta_B, pi) <-> (theta_B + pi, pi): exact orbit, trace 2 - K_eff^2
    errs = []
    for n in range(1, 16):
        for keff in (0.3, 1.0, 1.7, 1.99):
            K = math.sqrt((TWO_PI * n) ** 2 + keff ** 2)
            tb = math.pi - math.asin(TWO_PI * n / K)
            th, p = tb, math.pi
            J = np.eye(2)
            for _ in range(2):
                a = K * math.cos(th)
                J = np.array([[1 + a, 1.0], [a, 1.0]]) @ J
                th, p = step(th, p, K)
            errs.append(max(abs(wrap(th - tb)), abs(wrap(p - math.pi)), abs(np.trace(J) - (2 - keff ** 2))))
    out["theta_B pi orbit check"] = dict(max_err=max(errs), n_cases=len(errs))
    print(f"(theta_B, pi) period-2 orbit and trace 2 - K_eff^2: max error {max(errs):.1e} ({len(errs)} cases)")

    # ---- type I: end orbit at (2m+1) pi
    errs, dist = [], []
    for m in range(1, 16):
        K = (2 * m + 1) * math.pi
        th, p = math.pi / 2, 0.0
        J = np.eye(2)
        pts = []
        for _ in range(4):
            pts.append((th % TWO_PI, p % TWO_PI))
            a = K * math.cos(th)
            J = np.array([[1 + a, 1.0], [a, 1.0]]) @ J
            th, p = step(th, p, K)
        errs.append(max(abs(wrap(th - math.pi / 2)), abs(wrap(p)), float(np.abs(J - np.array([[1, 4], [0, 1]])).max())))
    special = np.array([[math.pi / 2, 0.0], [3 * math.pi / 2, math.pi], [3 * math.pi / 2, 0.0], [math.pi / 2, math.pi]])
    for r in t1:
        end = (2 * np.floor((r["Ki"] / np.pi - 1) / 2) + 3) * np.pi
        best = None
        for m in r["members"]:
            if abs(m["Ki"] - r["Ki"]) > 1e-3:
                continue
            try:
                Ki, Kf, xi, xf = stability_window(np.array(m["x"]), m["K"], 4, dK0=min(1e-3, 0.02 / m["K"]))
            except (IndexError, ValueError):
                continue
            if abs(Kf - end) < 1e-6:
                th, p = xf
                dd = []
                for _ in range(4):
                    dd.append(np.hypot(*wrap(special - np.array([th, p])).T).min())
                    th, p = step(th, p, Kf)
                d = max(dd)
                best = d if best is None else min(best, d)
        dist.append(dict(Ki=r["Ki"], end=end, max_dist_to_end_orbit=best))
    out["type I end orbit"] = dict(algebra_max_err=max(errs), copies=dist,
                                   max_dist=max(d["max_dist_to_end_orbit"] for d in dist if d["max_dist_to_end_orbit"] is not None),
                                   n_with_central=sum(d["max_dist_to_end_orbit"] is not None for d in dist))
    print(f"type I: end orbit algebra error {max(errs):.1e}; central chain at K_f within "
          f"{out['type I end orbit']['max_dist']:.1e} of it ({out['type I end orbit']['n_with_central']} of {len(dist)} copies)")

    # ---- type II as a fixed point of F = S o M: trace against the accelerator trace at the same X
    Xs = (0.25, 0.5, 1.0, 1.5, 1.8, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 7.0, 7.5)
    rows = []
    for r in t2:
        Ki = r["Ki"]
        m = min(r["members"], key=lambda m: m["K"])
        devs, xs1 = [], []
        for X in Xs:
            K = Ki + X / Ki
            res = orbit_at(m, 2, K)
            if res is None:
                continue
            (th0, p0), J2 = res
            th1, p1 = step(th0, p0, K)
            a0 = K * math.cos(th0)
            xs1.append(max(abs(wrap(th1 + th0)), abs(wrap(p1 + p0))))            # x1 = S x0
            devs.append(dict(X=X, trF=-(2 + a0), acc=2 - math.sqrt(2 * X), dev=-(2 + a0) - (2 - math.sqrt(2 * X)),
                             trM2=float(np.trace(J2)), sq=(2 + a0) ** 2 - 2, on_lines=[abs(wrap(p0 - 2 * th0)), abs(wrap(2 * p0 + K * math.sin(th0)))]))
        rows.append(dict(Ki=Ki, max_abs_dev=max(abs(d["dev"]) for d in devs), Ki2_times_maxdev=Ki ** 2 * max(abs(d["dev"]) for d in devs),
                         max_x1_plus_Sx0=max(xs1), max_trM2_minus_square=max(abs(d["trM2"] - d["sq"]) for d in devs),
                         max_line_residual=max(max(d["on_lines"]) for d in devs), samples=devs))
        print(f"  type II K_i = {Ki:7.3f}: max |tr DF - (2 - sqrt(2X))| = {rows[-1]['max_abs_dev']:.2e} "
              f"(x K_i^2 = {rows[-1]['Ki2_times_maxdev']:.2f}); |x1 - S x0| <= {max(xs1):.1e}; "
              f"|tr M^2 - ((2+a)^2-2)| <= {rows[-1]['max_trM2_minus_square']:.1e}")
    out["type II trace vs accelerator"] = dict(X=list(Xs), rows=rows)

    # ---- rescaled area curves: accelerator modes (X = (K - 2 pi n) 2 pi n) and type II islets (X = (K - K_i) K_i)
    def curve(r):
        c = np.array(r["A_curve"])
        return (c[:, 0] - r["Ki"]) * r["Ki"], c[:, 1] * r["Ki"] ** 2
    comp = []
    grid = np.linspace(0.05, 7.9, 158)
    for ra in acc[2:]:
        rt = min(t2, key=lambda r: abs(r["Ki"] - ra["Ki"]))
        Xa, Ya = curve(ra)
        Xt, Yt = curve(rt)
        ya, yt = np.interp(grid, Xa, Ya), np.interp(grid, Xt, Yt)
        rel = np.abs(yt - ya) / ya.max()
        comp.append(dict(acc_Ki=ra["Ki"], t2_Ki=rt["Ki"], acc_peak=float(Ya.max()), acc_Xpeak=float(Xa[np.argmax(Ya)]),
                         t2_peak=float(Yt.max()), t2_Xpeak=float(Xt[np.argmax(Yt)]), median_rel=float(np.median(rel)),
                         max_rel=float(rel.max()), frac_within_2pct=float((rel < 0.02).mean())))
        print(f"  accel K_i = {ra['Ki']:.2f} vs type II K_i = {rt['Ki']:.2f}: peaks {Ya.max():.3f} (X = {Xa[np.argmax(Ya)]:.3f}) vs "
              f"{Yt.max():.3f} (X = {Xt[np.argmax(Yt)]:.3f}); |diff|/peak median {np.median(rel):.4f}, max {rel.max():.3f}, "
              f"within 2% at {100 * (rel < 0.02).mean():.0f}% of X")
    out["rescaled area curves"] = comp
    json.dump(out, open(os.path.join(OUT, "p4_exact_ends.json"), "w"), indent=1)
    print("wrote results/standard_map_2D/p4_exact_ends.json")


if __name__ == "__main__":
    main()
