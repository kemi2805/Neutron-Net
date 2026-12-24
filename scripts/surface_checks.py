"""Checks of the surface fits (src/discovery/surface_shape.py, PHASE7 §28), as text.

    PYTHONPATH=. python scripts/surface_checks.py FIT.json --data A.h5 B.h5 ... [--fine A_r201.h5 ...] [--soft soft.csv ...] [--slow slow_spin.json]

1 zero-spin limit of the fits against the Hartle-Thorne values of every star (independent of RNS);
2 the same for random soft EOSs outside both families (tools/flattening_soft_eos.py of Something_with_rns);
3 the same stars at 201x401; 4 effect of the static star's error on the uncorrected R_pc and on the formula of §27.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from src.discovery import slow_spin
from src.discovery import surface_shape as ss

NAMES = (ss.TWO, ss.MASS, ss.THREE, ss.COMPACT)
GROUPS = ((0, 2.0), (2.0, 2.2), (2.2, 9))      # M_TOV


def line(name, r):
    q = ss.summary(r)
    return f"  {name:46s} bias {100*q['bias']:+6.2f} %  robust {100*q['robust']:5.2f} %  p95 {100*q['p95']:5.2f} %  max {100*q['max']:6.2f} %"


def third(name, M, iota):
    return M if name == ss.MASS else iota


def zero_spin(fit, C, iota):
    s = np.full_like(C, 1e-6)
    return dict(zip(ss.QUANT, (v / s for v in ss.quantities(fit, C, s, iota))))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("fit", type=Path)
    ap.add_argument("--data", type=Path, nargs="+", required=True)
    ap.add_argument("--fine", type=Path, nargs="*", default=[])
    ap.add_argument("--soft", type=Path, nargs="*", default=[])
    ap.add_argument("--slow", type=Path)
    a = ap.parse_args()
    J = json.loads(a.fit.read_text())
    fits = {n: J[n]["fit"] for n in NAMES if n in J}
    print("1. zero spin: fit / Hartle-Thorne - 1, all stars")
    names = {"F": "flat", "E": "g_eq", "A": "g_pole"}
    data = {p.stem: ss.load(p) for p in a.data}
    for f, d in data.items():
        h = d["ht"]
        for n, fit in fits.items():
            z = zero_spin(fit, h["C"], third(n, h["M"], h["Ibar"] * h["C"] ** 2))
            for q, k in names.items():
                print(line(f"{f}, {n.split(' (')[0]}, {q}", z[q] / h[k] - 1))
    if a.soft:
        t = np.concatenate([np.genfromtxt(p, delimiter=",", names=True) for p in a.soft])
        C, iota = t["C"], t["Ibar"] * t["C"] ** 2
        lo, hi = J["C_range"]
        print(f"2. random soft EOSs, stars of 1.937 Msun, {len(t)} EOSs, M_TOV {t['M_TOV'].min():.2f}-{t['M_TOV'].max():.2f}")
        for a_, b_ in GROUPS:
            lab, k = f"M_TOV {a_}-{b_}", (t["M_TOV"] >= a_) & (t["M_TOV"] < b_) & (C >= lo) & (C <= hi)
            for n, fit in fits.items():
                z = zero_spin(fit, C[k], third(n, t["M"][k], iota[k]))
                for q, c in names.items():
                    print(line(f"{lab} ({k.sum()}), {n.split(' (')[0]}, {q}", z[q] / t[c][k] - 1))
            z = -(0.615 - 2.0 * C[k] - 0.0539 / C[k] ** 2 + 0.00079 / C[k] ** 4)
            print(line(f"{lab}, Mauviard et al. 2026, F", z / t["flat"][k] - 1))
            print(line(f"{lab}, AlGendy & Morsink 2014, F", (0.788 - 1.03 * C[k]) / t["flat"][k] - 1))
    if a.fine:
        print("3. 201x401 against 151x301, the same stars")
        for p in a.fine:
            f, c = ss.load(p), ss.load(next(x for x in a.data if x.stem.split("-")[0] == p.stem.split("-")[0]))
            ix = {k: i for i, k in enumerate(zip(np.array(c["names"])[c["eos"]], c["star"] % 12, c["row"]))}
            pair = [(i, ix[k]) for i, k in enumerate(zip(np.array(f["names"])[f["eos"]], f["star"] % 12, f["row"])) if k in ix]
            i, j = np.array(pair).T
            for q in ("F", "E", "A"):
                print(line(f"{p.stem} ({len(i)} models), {q}", f[q][i] / c[q][j] - 1))
            print(line(f"{p.stem}, flattening without the correction", f["raw_F"][i] / c["raw_F"][j] - 1))
            print(line(f"{p.stem}, I/(M R^2)", f["iota"][i] / c["iota"][j] - 1))
            R = np.stack([np.interp(c["mu"], f["mu"], f["R"][k]) for k in i[:: max(1, len(i) // 500)]])
            print(f"  {p.stem}: largest |dR/R| over theta, p95 {np.quantile(np.abs(R / c['R'][j[:: max(1, len(i) // 500)]] - 1).max(1), .95):.1e}")
    print("4. static star's error in the uncorrected flattening, by sigma")
    slow = json.loads(a.slow.read_text()) if a.slow else None
    for f, d in data.items():
        for lo, hi in ((0.01, 0.02), (0.02, 0.04), (0.04, 0.1), (0.1, 0.25)):
            k = (d["sigma"] >= lo) & (d["sigma"] < hi)
            if not k.any():
                continue
            t = f"  {f}, {lo}-{hi}: uncorrected / corrected - 1: median {100*np.median(d['raw_F'][k]/d['F'][k]-1):+.2f} %"
            if slow:
                t += f"; formula of section 27 / corrected - 1: {100*np.median(slow_spin.evaluate(slow, d['C'][k], d['sigma'][k])['flat_pc']/d['F'][k]-1):+.2f} %"
            print(t)


if __name__ == "__main__":
    main()
