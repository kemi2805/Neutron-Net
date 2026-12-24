"""What the slow-rotation relations (src/discovery/slow_spin.py) give for observed neutron stars, as Markdown tables (PHASE7 §27).

    python scripts/qur_applications.py reports/phase7/round3/slow_spin OUT.md

1 derived quantities of the stars with measured M, R and spin; 2 the flattening against the published shape functions;
3 the radius from a baryon mass (PSR J0737-3039B) or a moment of inertia (PSR J0737-3039A); 4 how precise M and R must be
before the relation's own error matters. Reads {pqcd,eos106}/slow_spin.json and stars/{pqcd,eos106}/stars.json.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

from src.discovery.slow_spin import CLIGHT, G, MSUN, compactness, evaluate, spin_parameter

FAM = ("pqcd", "eos106")
N = 200_000


def pm(v, s=1.0, f=".2f"):
    """Median and 68 % range; the relation's own error is added in quadrature to the one from M and R (apply keeps them apart)."""
    e = v["relation_error"] * v["median"]
    lo, hi = np.hypot(v["median"] - v["lo"], e), np.hypot(v["hi"] - v["median"], e)
    return f"{s * v['median']:{f}} −{s * lo:{f}} +{s * hi:{f}}"


def interval(x, f=".2f"):
    q = np.nanquantile(x, [0.16, 0.5, 0.84])
    return f"{q[1]:{f}} −{q[1] - q[0]:{f}} +{q[2] - q[1]:{f}}"


def rob(ft, n, b=0):
    return ft["errors"][n][b]["robust"]


def stars(root, fits):
    L = list(csv.DictReader(open(root / "stars/stars.csv")))
    P, E = (json.load(open(root / f"stars/{f}/stars.json")) for f in FAM)
    md = ["| star | analysis | M | R_e | C | σ | χ | I (10⁴⁵ g cm²) | M_b (M☉) | Q̄ | 1 − R_pc (%) | I with the EOS/106 fit |", "|" + "---|" * 12]
    for s, p, e in zip(L, P, E):
        C, S = p["C"]["median"], p["sigma"]["median"]
        md.append(f"| {s['name']} | {s['analysis']} | {float(s['M_Msun']):.2f} | {float(s['R_km']):.1f} | {C:.3f} | {S:.4f} | {pm(p['chi'], f='.3f')} | "
                  f"{pm(p['I45'])} | {pm(p['Mb_Msun'])} | {pm(p['Qbar'], f='.1f')} | {pm(p['flat_pc'], 100)} | {e['I45']['median']:.2f} |")
    return md


def shapes(fits):
    C = np.array([0.15, 0.17, 0.20, 0.23, 0.25, 0.275])
    md = ["(1 − R_pc)/σ at σ = 0.02:", "", "| C | " + " | ".join(f"{c:g}" for c in C) + " |", "|" + "---|" * (len(C) + 1)]
    row = lambda n, y: md.append(f"| {n} | " + " | ".join("–" if np.isnan(v) else f"{v:.3f}" for v in y) + " |")
    for f in FAM:
        row(f"our fit, {f}", evaluate(fits[f], C, np.full_like(C, 0.02))["flat_pc"] / 0.02)
    row("AlGendy & Morsink 2014 (used by all NICER analyses)", 0.788 - 1.030 * C)
    ok = C >= 0.2                                                                     # fitted for J1614-2230 only: M = 1.94, 317 Hz
    row("Mauviard+ 2026 (PSR J1614−2230 only)", np.where(ok, -(0.615 - 2 * C - 0.0539 / C ** 2 + 0.00079 / C ** 4), np.nan))
    return md


def inverse(fits):
    rng = np.random.default_rng(1)
    C = np.linspace(0.09, 0.317, 4000)
    md = ["| input | relation | R_e, pQCD fit (km) | R_e, EOS/106 fit (km) |", "|---|---|---|---|"]
    radius = lambda M, c: G * M * MSUN / (c * CLIGHT ** 2) / 1e3
    draws = rng.standard_normal(N)
    for lab, mb in (("J0737−3039B, M_b = 1.366–1.375 (no mass loss)", rng.uniform(1.366, 1.375, N)),
                    ("J0737−3039B, M_b = 1.360 ± 0.002 (with mass loss)", rng.normal(1.360, 0.002, N))):
        md.append(f"| {lab} | M₀/M(C) | " + " | ".join(interval(radius(1.248868, np.interp(
            np.log(mb / 1.248868) + rob(ft, "M0_M") * draws, np.log(evaluate(ft, C, np.full_like(C, 1e-6))["M0_M"]), C, left=np.nan,
            right=np.nan))) for ft in (fits[f] for f in FAM)) + " |")
    for e in (0.10, 0.03):
        I = 1.4e38 * (1 + e * rng.standard_normal(N))
        x = np.log(I * CLIGHT ** 4 / (G ** 2 * (1.338185 * MSUN) ** 3))
        md.append(f"| J0737−3039A, if I = 1.4 × 10⁴⁵ were measured to {100 * e:.0f} % | Ī(C) | " + " | ".join(interval(radius(1.338185, np.interp(
            -x + rob(ft, "Ibar") * draws, -np.log(evaluate(ft, C, np.full_like(C, 1e-6))["Ibar"]), C, left=np.nan, right=np.nan)))
            for ft in (fits[f] for f in FAM)) + " |")
    return md


def budget(ft):
    rng = np.random.default_rng(2)
    md = ["1.4 M☉, 12 km, 200 Hz; 68 % half-width in %, from the measurement alone:", "",
          "| M, R known to | I | M_b | Q̄ | 1 − R_pc |", "|---|---|---|---|---|"]
    for eM, eR in ((0.07, 0.08), (0.03, 0.05), (0.01, 0.03), (0.01, 0.01)):
        M, R = 1.4 * (1 + eM * rng.standard_normal(N)), 12.0 * (1 + eR * rng.standard_normal(N))
        C, s = compactness(M, R), spin_parameter(M, R, 200.0)
        y = evaluate(ft, C, s)
        w = lambda x: 50 * np.subtract(*np.nanquantile(x, [0.84, 0.16])) / np.nanmedian(x)
        md.append(f"| {100 * eM:.0f} %, {100 * eR:.0f} % | {w(y['Ibar'] * M ** 3):.1f} | {w(y['M0_M'] * M):.1f} | {w(y['Qbar']):.1f} | {w(y['flat_pc']):.1f} |")
    md.append("| **error of the relation** | " + " | ".join(f"**{100 * rob(ft, n):.1f}**" for n in ("Ibar", "M0_M", "Qbar", "flat_pc")) + " |")
    return md


def main(root, out):
    root = Path(root)
    fits = {f: json.load(open(root / f / "slow_spin.json")) for f in FAM}
    md = ["## Derived quantities of the measured stars (pQCD fit; 68 %, measurement and relation error in quadrature)", "", *stars(root, fits), "",
          "## Flattening against the published shape functions", "", *shapes(fits), "",
          "## Radius from a baryon mass or a moment of inertia", "", *inverse(fits), "",
          "## When the relation's error starts to matter", "", *budget(fits["pqcd"])]
    Path(out).write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main(*sys.argv[1:])
