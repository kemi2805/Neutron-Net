"""Do the EOS families contain stars like the observed ones?  Flattening/sigma of the EOSs' own stars at the measured (M, C), next to the formulas.

    PYTHONPATH=. python scripts/surface_coverage.py FIT.json STARS.csv OUT.md --pqcd A.h5 ... --eos106 B.h5 ...        (zero spin; PHASE7 §29)

Of every EOS the star of the measured mass is taken (linear between the 12 stars of the sequence); it counts if its compactness is within DC.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from src.discovery import surface_shape as ss
from src.discovery.slow_spin import compactness

DC, TINY = 0.006, 1e-6


def sequences(paths):
    import h5py
    out = []
    for p in paths:
        with h5py.File(p) as h:
            a, col = h["ht"][()], [c.decode() if isinstance(c, bytes) else str(c) for c in h.attrs["ht"]]
        out.append(np.stack([a[..., col.index(c)] for c in ("M", "C", "flat")], -1))
    return np.concatenate(out)


def at_mass(T, M):
    """C and flattening/sigma of the star of mass M of every EOS that has one (stable branch)."""
    C, F = [], []
    for t in T:
        n = np.argmax(t[:, 0]) + 1
        if t[0, 0] <= M <= t[n - 1, 0]:
            C.append(np.interp(M, t[:n, 0], t[:n, 1]))
            F.append(np.interp(M, t[:n, 0], t[:n, 2]))
    return np.array(C), np.array(F)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("fit", type=Path)
    ap.add_argument("stars", type=Path)
    ap.add_argument("out", type=Path)
    for k in ("--pqcd", "--eos106"):
        ap.add_argument(k, type=Path, nargs="+", required=True)
    a = ap.parse_args()
    J = json.loads(a.fit.read_text())
    P, E = sequences(a.pqcd), sequences(a.eos106)
    z = lambda n, C, x=None: ss.quantities(J[n]["fit"], np.array([C]), np.array([TINY]), None if x is None else np.array([x]))[0][0] / TINY
    text = lambda f, k: f"{f[k].mean():.3f} ± {f[k].std():.3f} ({k.sum()})" if k.sum() > 2 else f"none ({k.sum()})"
    md = [f"(1 − R_pole/R_e)/σ at zero spin of the stars that our EOSs have at the measured mass and within ±{DC} of the measured compactness "
          f"(mean ± standard deviation, number of EOSs out of {len(P)} pQCD and {len(E)} EOS/106), next to the formulas. 'None': the formulas extrapolate there.", "",
          "| star | analysis | M | R_e (km) | C | range of C at this mass, pQCD (1–99 %) | pQCD EOSs | EOS/106 | formula (C, σ) | formula (C, σ, M) | Mauviard et al. |", "|" + "---|" * 11]
    for r in csv.DictReader(open(a.stars)):
        M, R = float(r["M_Msun"]), float(r["R_km"])
        C = float(compactness(M, R))
        (c, f), (c2, f2) = at_mass(P, M), at_mass(E, M)
        q = np.quantile(c, (0.01, 0.99))
        mv = f"{(1 - ss.mauviard(np.array([C]), np.array([TINY]), [1])[0][0, 0]) / TINY:.3f}" if 0.18 <= C <= 0.30 else "–"
        md.append(f"| {r['name']} | {r['analysis']} | {M:g} | {R:g} | {C:.3f} | {q[0]:.3f}–{q[1]:.3f} | {text(f, abs(c - C) < DC)} | {text(f2, abs(c2 - C) < DC)} | "
                  f"{z(ss.TWO, C):.3f} | {z(ss.MASS, C, M):.3f} | {mv} |")
    a.out.write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
