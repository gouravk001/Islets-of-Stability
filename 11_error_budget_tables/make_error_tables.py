"""Print the LaTeX rows of the 2D exponent table (Table 2), the 4D exponent table (Table 3) and the systematic error
table (Table S2 of the Supplementary Information; Table A1 in an earlier version), so that the numbers in the
article are generated, not copied. 2D: results/coupled_maps_4D/
systematics_budget.json (systematics_budget.py) and the fit files. 4D (since 2026-11-29): the Phase 1 values,
results/coupled_maps_4D/p1_final.json (phase1_final.py: converged maxima, dense + fine curves, systematic = sampling and
observation time). Run: python 11_error_budget_tables/make_error_tables.py"""
import os, sys  # noqa: E401  -- repository paths, see project_paths.py at the repository root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from project_paths import R2D, R4D  # noqa: E402,F401
import json

B = json.load(open(os.path.join(R4D, "systematics_budget.json")))
P = json.load(open(os.path.join(R4D, "p1_final.json")))
F3 = json.load(open(os.path.join(R4D, "fits.json")))  # exact 4D window exponents (unchanged)
F1 = json.load(open(os.path.join(R2D, "fits.json")))
FAM2 = {"I": "type I (period 4)", "II": "type II (period 2)", "A": "accelerator (period 1)", "D": "accelerator doubled (period 2)"}


def vss(e):
    return f"${e['value']:.3f}\\pm{e['stat']:.3f}\\pm{e['syst']:.3f}$"


def vs(e):
    return f"${e['value']:.3f}\\pm{e['stat']:.3f}$"


def n3(x):
    return "--" if x is None else f"{x:.3f}"


print("% Table 2 (2D) rows: Delta K, max A, V")
for k, lab in (("I", "Type I (15, 9.2--97.4)"), ("II", "Type II (14, 11.9--94.2)"), ("A", "Accelerator (7, 6.3--44.0)"),
               ("D", "Period-doubled accel.\\ (7)")):
    b = B[f"2D {FAM2[k]}"]
    dk = vs(b["dK_main"]) if k == "I" else vss(b["dK_1pct"])
    print(f"{lab:32s} & {dk} & {vss(b['maxA'])} & {vss(b['V'])} \\\\")
b = B[f"2D {FAM2['I']}"]["dK_1pct"]
print(f"% type I 1%-area length (caption): {vss(b)}")
for k, lab in (("I", "Type I, $K_i \\le 500$ (79; 31)"), ("II", "Type II, $K_i \\le 500$ (78; 30)")):
    e = B[f"2D ext500 {FAM2[k]}"]
    dk = vs(e["window"]) if k == "I" else vss(e["dK_1pct"])
    print(f"{lab} & {dk} & {vss(e['maxA'])} & {vss(e['V'])} \\\\")
e = B[f"2D ext500 {FAM2['II']}"]["window"]; e1 = B[f"2D ext500 {FAM2['I']}"]["dK_1pct"]
print(f"% caption: type II window 9-500 {vs(e)}; type I 1%-area 9-500 {vss(e1)}")
print("% Table 3 (4D) rows")
p4 = lambda e: f"${e['value']:.3f}\\pm{e['stat']:.3f}\\pm{e['syst']:.3f}$"  # noqa: E731
for fam, lab, lead in (("accelerator", "Accelerator (12)", "\\multirow{3}{*}{Synchronized}"), ("type II", "Type II (14)", ""),
                       ("type I", "Type I (15)", "")):
    d, w = P["sync"][fam], F3[fam]["dK"]
    print(f"{lead} & {lab} & ${w['slope']:.3f}\\pm{w['se']:.3f}$ & {p4(d['maxV4'])} & {p4(d['V5'])} \\\\")
for fam, lab, lead in (("accelerator", "Accelerator (12)", "\\multirow{3}{*}{Full islet}"), ("type II", "Type II (14)", ""),
                       ("type I", "Type I (15)", "")):
    d = P["full"][fam]
    print(f"{lead} & {lab} & -- & {p4(d['maxV4'])} & {p4(d['V5'])} \\\\")
print("% Table S2 (SI) rows (settings / sampling contributions), columns type I, type II, accelerator, period-doubled")
row = lambda part, q, c: " & ".join(n3(B[f"2D {FAM2[k]}"][q][c]) for k in ("I", "II", "A", "D"))  # noqa: E731
print(f"\\multirow{{6}}{{*}}{{2D}} & $\\Delta K$ (1\\%) & settings & {row('2D', 'dK_1pct', 'settings')} \\\\")
print(f" & & sampling & {row('2D', 'dK_1pct', 'sampling')} \\\\")
print(f" & $\\max A$ & settings & {row('2D', 'maxA', 'settings')} \\\\")
print(f" & & sampling & {row('2D', 'maxA', 'sampling')} \\\\")
print(f" & $V$ & settings & {row('2D', 'V', 'settings')} \\\\")
print(f" & & sampling & {row('2D', 'V', 'sampling')} \\\\")
r4 = lambda kind, q, c: " & ".join(n3(abs(P[kind][f][q][c])) for f in ("type I", "type II", "accelerator"))  # noqa: E731
print(f"\\multirow{{4}}{{*}}{{4D, synchronized}} & $\\max V_4$ & sampling & {r4('sync', 'maxV4', 'sampling')} & -- \\\\")
print(f" & & time & {r4('sync', 'maxV4', 'time')} & -- \\\\")
print(f" & $V_5$ & sampling & {r4('sync', 'V5', 'sampling')} & -- \\\\")
print(f" & & time & {r4('sync', 'V5', 'time')} & -- \\\\")
print(f"\\multirow{{4}}{{*}}{{4D, full islets}} & $\\max V_4$ & sampling & {r4('full', 'maxV4', 'sampling')} & -- \\\\")
print(f" & & time & {r4('full', 'maxV4', 'time')} & -- \\\\")
print(f" & $V_5$ & sampling & {r4('full', 'V5', 'sampling')} & -- \\\\")
print(f" & & time & {r4('full', 'V5', 'time')} & -- \\\\")
