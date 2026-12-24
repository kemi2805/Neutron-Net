"""Surface shape R(theta) and effective gravity g(theta) of slowly rotating neutron stars, sigma <= 0.25 (PHASE7 §28).

Data: tools/surface_run.py of Something_with_rns (RNS -S), one HDF5 file per EOS family. The error of the solver's own
static star is subtracted from every surface. With mu = cos(theta), C = GM/(R_e c^2), sigma = Omega^2 R_e^3/(GM):

    R^-3   = R_e^-3 sin^2(theta) + R_p^-3 cos^2(theta)            R_p/R_e = R_pc = 1 - F
    g^3    = g_e^3 sin^2(theta) + g_p^3 cos^2(theta)              g_e = g0 (1 + E),  g_p = g0 (1 + A)
    g0     = G M / (R_e^2 sqrt(1 - 2 C)),                         F, E, A = sigma P

The angular forms have no free coefficient: the exponents -3 and +3 are the integers that fit the RNS surfaces best
(`angular_forms` prints the comparison).

P are short polynomials in delta = C/0.2 - 1 and sigma. The two-input fits need only M, R_e and the spin. With the
moment of inertia as third input, iota = I/(M R_e^2) = Ibar C^2, the flattening follows the Darwin-Radau relation of
planetary science times a relativistic factor:

    F = sigma D(iota) P(delta, iota, sigma),    D = (5/2) / (1 + (5/2 - 15 iota/4)^2)

The mass is the other measured input: `MASS` uses m = M/Msun - 1.6 as third variable, F = sigma P(delta, m, sigma).

The compact set has the exact Newtonian limits (Darwin-Radau; Clairaut's theorem gives E = F - 3 sigma/2, A = sigma):

    F = sigma D(iota) (1 - a C)(1 - k sigma)
    E = F - sigma (3/2 - b1 C - b2 C^2),    A = sigma (1 - c1 C - c2 C^2)

with a, b, c from the Hartle-Thorne values of the training stars (zero spin, no RNS) and only k from RNS.

    python -m src.discovery.surface_shape --train A.h5 [--train ...] --test B.h5 [--test ...] --out DIR
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

K_KM = 1.476625                                # G Msun/c^2 [km]
SIGMA_MAX, M_MIN, SIG_MIN = 0.25, 1.0, 0.01
RNS_UNITS = (2.9979e10, 6.6732e-8, 1.987e33)   # c, G, Msun of rns.c
QUANT = ("F", "E", "A")
DEG_C, DEG_S = 5, 2
POWER_R, POWER_G = -3, 3
TOL = {False: 1.03, True: 1.25, "M": 1.05}                # how much worse than the full polynomial the short formula may be
SUP = str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹")


TWO, THREE, MASS = "two inputs (C, sigma)", "three inputs (C, sigma, iota)", "with the mass (C, sigma, M)"
M_SPLIT = 2.2                                  # Msun; errors are also given for EOSs with M_TOV below and above
COMPACT, MIXED = "compact (C, sigma, iota)", "two inputs, compact gravity"


def darwin_radau(iota):
    return 2.5 / (1 + (2.5 - 3.75 * np.asarray(iota)) ** 2)


def load(path, sigma_max=SIGMA_MAX):
    import h5py
    dec = lambda a: [x.decode() if isinstance(x, bytes) else str(x) for x in a]
    c, G, Ms = RNS_UNITS
    with h5py.File(path) as h:
        m, col = h["model"][()], dec(h.attrs["model"])
        surf, stat, mu, ht = h["surface"][()], h["static"][()], h["mu"][()], h["ht"][()]
        hcol, eos, mt = dec(h.attrs["ht"]), dec(h["eos"][()]), h["M_TOV"][()]
    g = lambda n: m[..., col.index(n)]
    M, R = g("M"), g("R_e")
    C = M * (G * Ms / c**2 / 1e5) / R
    s = (g("Omega") * 1e4) ** 2 * (R * 1e5) ** 3 / (G * Ms * M)
    iota = g("I") * 1e45 / (M * Ms * (R * 1e5) ** 2)
    ok = (g("status") == 0) & np.isfinite(C) & (s <= sigma_max) & (s >= SIG_MIN) & (M >= M_MIN)
    exact = np.array([1.0, 1.0, 0.0])[:, None]
    y = surf - (stat - exact)[:, :, None]                     # the static star's error, removed
    i, j, k = np.nonzero(ok)
    d = {"C": C[ok], "sigma": s[ok], "iota": iota[ok], "M": M[ok], "R_km": R[ok], "eos": i, "row": k, "mu": mu, "star": i * m.shape[1] + j,
         "R": y[ok][:, 0], "g": y[ok][:, 1], "slope": y[ok][:, 2], "M_TOV": mt[i], "names": eos,
         "raw_F": 1 - surf[ok][:, 0, -1]}
    a = ht.reshape(-1, ht.shape[-1])
    k = np.isfinite(a).all(1) & (a[:, hcol.index("M")] >= M_MIN * 0.97)
    d["ht"] = {n: a[k, hcol.index(n)] for n in hcol}
    d["ht"]["eos"] = np.repeat(np.arange(len(ht)), ht.shape[1])[k]
    d["F"], d["E"], d["A"] = 1 - d["R"][:, -1], d["g"][:, 0] - 1, d["g"][:, -1] - 1
    return d


def terms(third):
    if third:
        return [(i, j, k) for k in range(3) for j in range(2 + (k == 0)) for i in range(4) if i + k <= 4]
    return [(i, j, 0) for j in range(DEG_S + 1) for i in range(DEG_C + 1)]


def factor(q, s, iota, third):
    return np.asarray(s) * (darwin_radau(iota) if third is True and q == "F" else 1.0)


def basis(T, C, s, extra, third=True):
    """extra: iota, or the mass in Msun for third = "M"."""
    x = np.asarray(C) / 0.2 - 1
    z = 0 if extra is None else np.asarray(extra) - 1.6 if third == "M" else 10 * (np.asarray(extra) - 0.35)
    return np.stack([x**i * np.asarray(s) ** j * (z**k if k else 1) for i, j, k in T], -1)


def fit_one(d, q, third=False, tol=1.03):
    """Fewest terms whose rms relative error is within tol of the full polynomial's; every spin row has the same weight."""
    T, extra = terms(third), d["M" if third == "M" else "iota"]
    fac = factor(q, d["sigma"], extra, third)
    w = 1 / np.abs(d[q]) / np.sqrt(np.bincount(d["row"], minlength=64)[d["row"]])
    A, y = basis(T, d["C"], d["sigma"], extra, third) * (fac * w)[:, None], d[q] * w
    N, b, yy = A.T @ A, A.T @ y, float(y @ y)
    rms = lambda k: max(yy - b[k] @ np.linalg.lstsq(N[np.ix_(k, k)], b[k], rcond=None)[0], 0) ** 0.5
    lim = tol * max(rms(list(range(len(T)))), 1e-5 * yy**0.5)
    keep = [0]
    while rms(keep) > lim and len(keep) < len(T):
        keep.append(min((j for j in range(len(T)) if j not in keep), key=lambda j: rms(keep + [j])))
    for j in sorted(keep, reverse=True):
        k = [x for x in keep if x != j]
        if k and rms(k) <= lim:
            keep = k
    keep.sort()
    co = np.linalg.lstsq(A[:, keep], y, rcond=None)[0]
    return {"quantity": q, "third": third, "terms": [T[k] for k in keep], "coef": co.tolist()}


def value(r, C, s, extra=None):
    """extra: iota (or the mass in Msun) for the fits with a third input."""
    return factor(r["quantity"], s, extra, r["third"]) * (basis(r["terms"], C, s, extra, r["third"]) @ np.array(r["coef"]))


def between(equator, pole, mu, power):
    """X^power linear in mu^2 between the values at the equator and the pole; arrays [star], result [star, mu]."""
    a, b = np.asarray(equator)[:, None] ** float(power), np.asarray(pole)[:, None] ** float(power)
    return (a + (b - a) * np.asarray(mu) ** 2) ** (1 / power)


def compact(p, C, s, iota, F=None):
    """(F, E, A) of the compact set; F may come from elsewhere (the two-input formula when iota is unknown)."""
    C, s = np.asarray(C), np.asarray(s)
    if F is None:
        F = s * darwin_radau(iota) * (1 - p["a"] * C) * (1 - p["k"] * s)
    return F, F - s * (1.5 - p["b1"] * C - p["b2"] * C**2), s * (1 - p["c1"] * C - p["c2"] * C**2)


def fit_compact(d, ht):
    """Relative least squares; ht: Hartle-Thorne values {C, Ibar, flat, g_eq, g_pole} of the training stars."""
    C = ht["C"]
    solve = lambda A, y, w: np.linalg.lstsq(A * w[:, None], y * w, rcond=None)[0]
    DR, CC = darwin_radau(ht["Ibar"] * C**2), np.stack([C, C**2], -1)
    p = {"a": solve(-(DR * C)[:, None], ht["flat"] - DR, 1 / ht["flat"])[0]}
    p["b1"], p["b2"] = solve(CC, ht["g_eq"] - ht["flat"] + 1.5, 1 / np.abs(ht["g_eq"]))
    p["c1"], p["c2"] = solve(-CC, ht["g_pole"] - 1, 1 / ht["g_pole"])
    F0 = d["sigma"] * darwin_radau(d["iota"]) * (1 - p["a"] * d["C"])
    w = 1 / d["F"] / np.sqrt(np.bincount(d["row"], minlength=64)[d["row"]])
    p["k"] = solve(-(F0 * d["sigma"])[:, None], d["F"] - F0, w)[0]
    return {k: float(v) for k, v in p.items()}


def compact_formula(p) -> list:
    return [f"F = σ·D(ι)·(1 - {p['a']:.4g} C)·(1 - {p['k']:.4g} σ)",
            f"E = F - σ·(3/2 - {p['b1']:.4g} C - {p['b2']:.4g} C²)",
            f"A = σ·(1 - {p['c1']:.4g} C - {p['c2']:.4g} C²)"]


def quantities(fit, C, s, iota=None):
    """F, E, A of a polynomial fit {F, E, A}, of the compact set {a, k, ...}, or of the mixture {compact, F}."""
    if "a" in fit:
        return compact(fit, C, s, iota)
    if "compact" in fit:
        return compact(fit["compact"], C, s, None, F=value(fit["F"], C, s))
    return tuple(value(fit[q], C, s, iota) for q in QUANT)


def shape(fit, C, s, mu, iota=None):
    """R(theta)/R_e and g(theta)/g0 at mu = cos(theta); C, sigma arrays of the same length, result [star, mu]."""
    F, E, A = quantities(fit, C, s, iota)
    return between(np.ones_like(F), 1 - F, mu, POWER_R), between(1 + E, 1 + A, mu, POWER_G)


def angular_forms(d, powers=(-5, -4, -3, -2, -1, 1, 2, 3, 4, 5)):
    """Median over the stars of the largest error over theta when pole and equator are exact, per exponent: (R, g)."""
    one = np.ones(len(d["C"]))
    return {p: (float(np.median(np.abs(between(one, 1 - d["F"], d["mu"], p) / d["R"] - 1).max(1))),
                float(np.median(np.abs(between(1 + d["E"], 1 + d["A"], d["mu"], p) / d["g"] - 1).max(1)))) for p in powers}


def formula(r) -> str:
    def mono(i, j, k):
        p = lambda n, e: "" if not e else n + (str(e).translate(SUP) if e > 1 else "")
        return "·".join(t for t in (p("δ", i), p("m" if r["third"] == "M" else "ζ", k), p("σ", j)) if t)
    P = " ".join(f"{c:+.4g}" + (f" {mono(*t)}" if any(t) else "") for t, c in zip(r["terms"], r["coef"])).lstrip("+")
    lead = "σ" + ("·D(ι)" if r["third"] is True and r["quantity"] == "F" else "")
    return f"{r['quantity']} = {lead}·({P})"


# ---- published formulas (R/R_e - 1 and g/g0) -------------------------------------------------------------------------

def algendy_morsink(C, s, mu):
    """AlGendy & Morsink 2014, Eq. 20 and Table 1 (slow rotation, sigma <= 0.1)."""
    C, s, x = np.asarray(C)[:, None], np.asarray(s)[:, None], np.asarray(mu) ** 2
    return 1 + s * (-0.788 + 1.030 * C) * x, 1 + s * ((-0.791 + 0.776 * C) * (1 - x) + (1.138 - 1.431 * C) * x)


def mauviard(C, s, mu):
    """Mauviard et al. 2026 (arXiv 2609.00172): R from their R_polar/R_eq - 1 (cos^2 form); g/g0 with a cos^4 term."""
    C, s, x = np.asarray(C)[:, None], np.asarray(s)[:, None], np.asarray(mu) ** 2
    return (1 + s * (0.615 - 2.0 * C - 0.0539 / C**2 + 0.00079 / C**4) * x,
            0.9985 + s * (-0.5454 + (1.504 + 0.2422 * C) * x - 0.6679 * C * x**2))


def summary(r):
    med = np.median(r)
    return {"bias": float(med), "robust": float(1.4826 * np.median(np.abs(r - med))), "p95": float(np.quantile(np.abs(r), 0.95)),
            "max": float(np.abs(r).max())}


def judge(d, R, g):
    """Errors on a data set: flattening (relative), R(theta) and g(theta) (largest error over theta of every star)."""
    F = 1 - R[:, -1]
    return {"F": summary(F / d["F"] - 1), "E": summary((g[:, 0] - 1) / d["E"] - 1), "A": summary((g[:, -1] - 1) / d["A"] - 1), "R": summary(np.abs(R / d["R"] - 1).max(1)), "g": summary(np.abs(g / d["g"] - 1).max(1))}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", type=Path, action="append", required=True)
    ap.add_argument("--test", type=Path, action="append", default=[])
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    data = [load(p) for p in a.train]
    keys = [k for k, v in data[0].items() if isinstance(v, np.ndarray) and k != "mu"]
    hold = [d["eos"] % 5 == 4 for d in data]                              # every 5th EOS is a test EOS
    if not all(h.any() for h in hold):
        raise SystemExit("every training file needs at least 5 EOSs (every 5th is held out)")
    join = lambda sel: {**{k: np.concatenate([d[k][s] for d, s in zip(data, sel)]) for k in keys}, "mu": data[0]["mu"]}
    tr = join([~h for h in hold])
    pick = lambda d, sel: {k: (v[sel] if isinstance(v, np.ndarray) and k not in ("mu", "names") else v) for k, v in d.items()}
    sets = {"held-out EOSs": join(hold)}
    soft = sets["held-out EOSs"]["M_TOV"] < M_SPLIT
    if soft.any() and not soft.all():
        sets.update({f"  M_TOV {c} {M_SPLIT}": pick(sets["held-out EOSs"], k) for c, k in (("<", soft), (">=", ~soft))})
    sets.update({p.stem: load(p) for p in a.test})
    # the range the published formulas were made for
    cut = lambda d: pick(d, (d["sigma"] <= 0.1) & (d["C"] >= 0.18) & (d["C"] <= 0.28))
    sets.update({f"{n}, sigma<0.1": cut(d) for n, d in list(sets.items())})
    out = {"train": [p.stem for p in a.train], "n_models": len(tr["C"]), "C_range": [float(tr["C"].min()), float(tr["C"].max())]}
    af = angular_forms(tr)
    out["angular_forms"] = {str(p): v for p, v in af.items()}
    lines = ["angular form X^p linear in cos^2(theta), pole and equator exact: median of the largest error over theta",
             "  p      " + "".join(f"{p:9d}" for p in af), "  R  1e-4" + "".join(f"{1e4*v[0]:9.2f}" for v in af.values()),
             "  g  1e-4" + "".join(f"{1e4*v[1]:9.2f}" for v in af.values())]
    fits = {n: {q: fit_one(tr, q, third, TOL[third]) for q in QUANT} for n, third in ((TWO, False), (MASS, "M"), (THREE, True))}
    ht = {k: np.concatenate([d["ht"][k][d["ht"]["eos"] % 5 != 4] for d in data]) for k in data[0]["ht"]}
    fits[COMPACT] = fit_compact(tr, ht)
    fits[MIXED] = {"F": fits[TWO]["F"], "compact": fits[COMPACT]}
    for name, fit in fits.items():
        text = (compact_formula(fit) if name == COMPACT else ["F of the two-input fit, E and A of the compact set"] if name == MIXED
                else [formula(r) for r in fit.values()])
        lines += [f"\n{name}"] + ["  " + t for t in text]
        out[name] = {"fit": fit, "errors": {n: judge(d, *shape(fit, d["C"], d["sigma"], d["mu"], d["M" if name == MASS else "iota"])) for n, d in sets.items()}}
    for name, f in (("AlGendy & Morsink 2014", algendy_morsink), ("Mauviard et al. 2026", mauviard)):
        out[name] = {"errors": {n: judge(d, *f(d["C"], d["sigma"], d["mu"])) for n, d in sets.items()}}
    lines.append(f"\n{'':31s}{'data':30s}{'flattening: bias robust p95 %':32s}{'max|dR/R|: med p95 1e-4':26s}{'max|dg/g|: med p95 1e-3':26s}g_eq-g0, g_pole-g0: robust %")
    for name in [k for k in out if isinstance(out[k], dict) and "errors" in out[k]]:
        for n, e in out[name]["errors"].items():
            F, R, g = e["F"], e["R"], e["g"]
            lines.append(f"{name:31s}{n:30s}{100*F['bias']:+7.2f} {100*F['robust']:6.2f} {100*F['p95']:6.2f}{'':11s}{1e4*R['bias']:7.2f} {1e4*R['p95']:8.2f}"
                         f"{'':10s}{1e3*g['bias']:7.2f} {1e3*g['p95']:8.2f}{'':10s}{100*e['E']['robust']:6.2f} {100*e['A']['robust']:6.2f}")
    (a.out / "surface_shape.json").write_text(json.dumps(out, indent=1))
    (a.out / "surface_shape.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
