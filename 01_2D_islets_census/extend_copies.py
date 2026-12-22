"""
Extend the type I and type II islet families beyond the census range (K <= 50) up to K_MAX.

Copies of a family recur with spacing 2 pi + c / K^2 (c read from the last two census copies). For each new
copy: predict its birth K_i, take every chain of the previous copy at the same relative position in its
window, shift K by the spacing, and solve for the period-q orbit with Newton's method. Stable, minimal-period
solutions are followed in K to get the exact window [K_i, K_f]. New islets are appended to islets.json in the
census format (flag "extended") so that islet_census.py measure / report treat them like census islets.

    python extend_copies.py           # find copies, append to results/standard_map_2D/islets.json
"""
import os, sys  # noqa: E401  -- repository paths, see project_paths.py at the repository root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from project_paths import R2D, R4D  # noqa: E402,F401
import json
import os

import numpy as np

from fast_quadtree import TWO_PI, continue_orbit, find_periodic_orbit, stability_window, is_minimal_period, wrap
from islet_census import family_of, on_symmetry_line, on_paper_lines

OUT = R2D
K_MAX = 100.0


def orbit_at(member, q, K):
    h = min(1e-3, 0.02 / K)
    path = continue_orbit(member["x"], member["K"], q, (np.sign(K - member["K"]) or 1.0) * h, K)
    if not path or abs(path[-1][0] - K) > 1.5 * h:
        return None
    res = find_periodic_orbit(*path[-1][1], K, q)
    return None if res is None else res[0]


def main():
    islets = json.load(open(os.path.join(OUT, "islets.json")))
    accel_ends = [r["Kf"] for r in islets if r["q"] == 1]
    new = []
    for fam, q in (("type I (period 4)", 4), ("type II (period 2)", 2)):
        copies = sorted([r for r in islets if family_of(r, accel_ends) == fam and not r.get("extended")],
                        key=lambda r: r["Ki"])
        exc = (copies[-1]["Ki"] - copies[-2]["Ki"] - TWO_PI) * copies[-1]["Ki"] ** 2
        prev = copies[-1]
        while True:
            Ki_pred = prev["Ki"] + TWO_PI + exc / (prev["Ki"] + TWO_PI) ** 2
            if Ki_pred > K_MAX:
                break
            # main (shortest-lived) window of the previous copy, used for the relative position
            w_prev = min(m["Kf"] for m in prev["members"] if abs(m["Ki"] - prev["Ki"]) < 1e-3) - prev["Ki"]
            frac = 0.3
            K_old = prev["Ki"] + frac * w_prev
            members = []
            for m in prev["members"]:
                x_old = orbit_at(m, q, K_old)
                if x_old is None:
                    continue
                K_new = Ki_pred + frac * w_prev * prev["Ki"] / Ki_pred
                res = find_periodic_orbit(*x_old, K_new, q)
                if res is None or abs(np.trace(res[1])) >= 2 or not is_minimal_period(res[0], K_new, q):
                    continue
                x = res[0]
                if any(np.hypot(*wrap(np.array(mm["x"]) - x)) < 1e-6 for mm in members):
                    continue
                Ki, Kf, xi, xf = stability_window(x, K_new, q, dK0=min(1e-3, 0.02 / K_new))
                # the census follows an orbit through points where its trace only touches +2 (e.g. type II at
                # K = 2 m pi) and keeps it while it is stable on the other side; do the same here
                # (including the stable pair born in a pitchfork next to the old orbit, so offsets are tried)
                bridged = []          # orbits beyond touch / pitchfork points, kept as extra chains
                for _ in range(5):
                    nxt = None
                    for d in (1e-6, 1e-4, 1e-3, 3e-3):
                        for off in ((0, 0), (0.02, 0), (-0.02, 0), (0, 0.02), (0, -0.02), (0.005, 0), (-0.005, 0)):
                            res2 = find_periodic_orbit(xf[0] + off[0], xf[1] + off[1], Kf + d, q)
                            if (res2 is not None and abs(np.trace(res2[1])) < 2
                                    and is_minimal_period(res2[0], Kf + d, q) and np.hypot(*wrap(res2[0] - xf)) < 0.05):
                                nxt = (res2[0], Kf + d)
                                break
                        if nxt is not None:
                            break
                    if nxt is None:
                        break
                    _, Kf2, _, xf2 = stability_window(nxt[0], nxt[1], q, dK0=min(1e-3, 0.02 / K_new))
                    if Kf2 <= Kf + 1e-9:
                        break
                    bridged.append((nxt[0], nxt[1]))
                    Kf, xf = Kf2, xf2
                members.append(dict(K=float(K_new), x=x.tolist(), Ki=float(Ki), Kf=float(Kf),
                                    xi=xi.tolist(), xf=xf.tolist()))
                # the area measurement follows each chain from its stored point and cannot pass a touch or
                # pitchfork point, so the orbits found beyond those points are stored as chains of their own
                for xb, Kb in bridged:
                    if not any(np.hypot(*wrap(np.array(mm["x"]) - xb)) < 1e-6 for mm in members):
                        members.append(dict(K=float(Kb), x=xb.tolist(), Ki=float(Ki), Kf=float(Kf),
                                            xi=xi.tolist(), xf=xf.tolist()))
            if not members:
                print(f"  {fam}: no copy found near K_i = {Ki_pred:.4f}; stopping")
                break
            Ki = min(m["Ki"] for m in members)
            born = [m for m in members if abs(m["Ki"] - Ki) < 1e-3]
            Kf = max(m["Kf"] for m in born)
            rec = dict(q=q, Ki=Ki, Kf=Kf, dK=Kf - Ki, n_chains=len(born),
                       symmetric=any(on_symmetry_line(m["x"], m["K"], q) for m in born),
                       on_paper_lines=any(on_paper_lines(m["x"], m["K"], q) for m in born),
                       members=[dict(K=m["K"], x=m["x"], Ki=m["Ki"], Kf=m["Kf"]) for m in born], extended=True)
            print(f"  {fam}: predicted K_i = {Ki_pred:.4f}, found K_i = {Ki:.5f}, K_f = {Kf:.5f}, "
                  f"K_i*dK = {Ki * (Kf - Ki):.3f}, chains = {len(born)}, on paper's lines = {rec['on_paper_lines']}")
            new.append(rec)
            exc = (Ki - prev["Ki"] - TWO_PI) * Ki ** 2
            prev = rec
    islets = [r for r in islets if not r.get("extended")] + new
    json.dump(islets, open(os.path.join(OUT, "islets.json"), "w"), indent=1)
    print(f"  appended {len(new)} islets")


if __name__ == "__main__":
    main()
