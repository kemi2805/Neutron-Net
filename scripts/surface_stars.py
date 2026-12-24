"""Shape and gravity of the observed stars with mass, radius and spin, from the two-input fit, next to the published formulas.

    PYTHONPATH=. python scripts/surface_stars.py FIT.json STARS.csv OUT.md        (central values of M and R; PHASE7 §28)
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

from src.discovery import surface_shape as ss
from src.discovery.slow_spin import compactness, spin_parameter


def main(fit, stars, out):
    fit = json.loads(Path(fit).read_text())[ss.TWO]["fit"]
    md = ["Central values of M and R_e. ΔR_pole: our pole radius minus the one of the published formula; the relation's own 1σ error (3.1 % of the "
          "flattening) is given for comparison. g in units of g₀ = GM/(R_e²√(1 − 2C)).", "",
          "| star | analysis | M | R_e (km) | spin (Hz) | C | σ | R_e − R_pole (m) | relation error (m) | ΔR_pole to AlGendy & Morsink (m) | to Mauviard et al. (m) | "
          "g equator | g pole | AlGendy & Morsink g equator, pole |", "|" + "---|" * 14]
    for r in csv.DictReader(open(stars)):
        M, R, nu = float(r["M_Msun"]), float(r["R_km"]), float(r["spin_Hz"])
        C, s = np.atleast_1d(compactness(M, R)), np.atleast_1d(spin_parameter(M, R, nu))
        F, E, A = (float(v[0]) for v in ss.quantities(fit, C, s))
        (Ra, ga), (Rm, _) = ss.algendy_morsink(C, s, [0, 1]), ss.mauviard(C, s, [0, 1])
        m = f"{1e3 * R * (1 - F - Rm[0, 1]):+.0f}" if 0.18 <= C[0] <= 0.30 else "–"
        md.append(f"| {r['name']} | {r['analysis']} | {M:g} | {R:g} | {nu:g} | {C[0]:.3f} | {s[0]:.4f} | {1e3 * R * F:.0f} | {31 * R * F:.0f} | "
                  f"{1e3 * R * (1 - F - Ra[0, 1]):+.0f} | {m} | {1 + E:.4f} | {1 + A:.4f} | {ga[0, 0]:.4f}, {ga[0, 1]:.4f} |")
    Path(out).write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main(*sys.argv[1:])
