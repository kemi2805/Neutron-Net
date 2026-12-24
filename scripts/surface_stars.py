"""Shape and gravity of the observed stars with mass, radius and spin, from the fits with measured inputs (C, σ and C, σ, M), next to the published formulas.

    PYTHONPATH=. python scripts/surface_stars.py FIT.json STARS.csv OUT.md [coverage.md]        (central values of M and R; PHASE7 §§28, 29)
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

from src.discovery import surface_shape as ss
from src.discovery.slow_spin import compactness, spin_parameter


def main(fit, stars, out, coverage=None):
    J = json.loads(Path(fit).read_text())
    rows = [[x.strip() for x in ln.split("|")[1:-1]] for ln in Path(coverage).read_text().splitlines() if ln.startswith("|")] if coverage else []
    outside = {(r[0], r[1]) for r in rows if r[6].startswith("none") and r[7].startswith("none")}      # scripts/surface_coverage.py
    fits = [n for n in (ss.TWO, ss.MASS) if n in J]                       # the last one gives the gravity
    err = [J[n]["errors"]["held-out EOSs"]["F"]["robust"] for n in fits]
    lab = {ss.TWO: "C, σ", ss.MASS: "C, σ, M"}
    md = ["Central values of M and R_e. In brackets the relation's own 1σ error (" + ", ".join(f"{100*e:.1f} % for ({lab[n]})" for n, e in zip(fits, err)) + "). "
          f"Gravity from ({lab[fits[-1]]}), in units of g₀ = GM/(R_e²√(1 − 2C)). Mauviard et al. only where 0.18 ≤ C ≤ 0.30."
          + (" † none of our EOSs has such a star: every formula extrapolates." if outside else ""), "",
          "| star | analysis | M | R_e (km) | spin (Hz) | C | σ | " + " | ".join(f"R_e − R_pole (m), ({lab[n]})" for n in fits)
          + " | AlGendy & Morsink (m) | Mauviard et al. (m) | g equator | g pole |", "|" + "---|" * (11 + len(fits))]
    for r in csv.DictReader(open(stars)):
        M, R, nu = float(r["M_Msun"]), float(r["R_km"]), float(r["spin_Hz"])
        C, s = np.atleast_1d(compactness(M, R)), np.atleast_1d(spin_parameter(M, R, nu))
        Q = [[float(v[0]) for v in ss.quantities(J[n]["fit"], C, s, np.array([M]))] for n in fits]
        (Ra, _), (Rm, _) = ss.algendy_morsink(C, s, [0, 1]), ss.mauviard(C, s, [0, 1])
        ours = " | ".join(f"{1e3*R*q[0]:.0f} ({1e3*R*q[0]*e:.0f})" for q, e in zip(Q, err))
        m = f"{1e3 * R * (1 - Rm[0, 1]):.0f}" if 0.18 <= C[0] <= 0.30 else "–"
        mark = " †" if (r["name"], r["analysis"]) in outside else ""
        md.append(f"| {r['name']}{mark} | {r['analysis']} | {M:g} | {R:g} | {nu:g} | {C[0]:.3f} | {s[0]:.4f} | {ours} | "
                  f"{1e3 * R * (1 - Ra[0, 1]):.0f} | {m} | {1 + Q[-1][1]:.4f} | {1 + Q[-1][2]:.4f} |")
    Path(out).write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main(*sys.argv[1:])
