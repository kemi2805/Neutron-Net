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
TOL = {False: 1.03, True: 1.25}                # how much worse than the full polynomial the short formula may be
SUP = str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹")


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
    a = a[np.isfinite(a).all(1) & (a[:, hcol.index("M")] >= M_MIN * 0.97)]
    d["ht"] = {n: a[:, hcol.index(n)] for n in hcol}
    d["F"], d["E"], d["A"] = 1 - d["R"][:, -1], d["g"][:, 0] - 1, d["g"][:, -1] - 1
    return d


def terms(third):
    if third:
        return [(i, j, k) for k in range(3) for j in range(2 + (k == 0)) for i in range(4) if i + k <= 4]
    return [(i, j, 0) for j in range(DEG_S + 1) for i in range(DEG_C + 1)]


def factor(q, s, iota, third):
    return np.asarray(s) * (darwin_radau(iota) if third and q == "F" else 1.0)


def basis(T, C, s, iota):
    x, z = np.asarray(C) / 0.2 - 1, 10 * (np.asarray(iota) - 0.35) if iota is not None else 0
    return np.stack([x**i * np.asarray(s) ** j * (z**k if k else 1) for i, j, k in T], -1)


def fit_one(d, q, third=False, tol=1.03):
    """Fewest terms whose rms relative error is within tol of the full polynomial's; every spin row has the same weight."""
    T = terms(third)
    fac = factor(q, d["sigma"], d["iota"], third)
    w = 1 / np.abs(d[q]) / np.sqrt(np.bincount(d["row"], minlength=64)[d["row"]])
    A, y = basis(T, d["C"], d["sigma"], d["iota"]) * (fac * w)[:, None], d[q] * w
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


def value(r, C, s, iota=None):
    return factor(r["quantity"], s, iota, r["third"]) * (basis(r["terms"], C, s, iota) @ np.array(r["coef"]))


def between(equator, pole, mu, power):
    """X^power linear in mu^2 between the values at the equator and the pole; arrays [star], result [star, mu]."""
    a, b = np.asarray(equator)[:, None] ** float(power), np.asarray(pole)[:, None] ** float(power)
    return (a + (b - a) * np.asarray(mu) ** 2) ** (1 / power)


def shape(fit, C, s, mu, iota=None):
    """R(theta)/R_e and g(theta)/g0 at mu = cos(theta); C, sigma arrays of the same length, result [star, mu]."""
    F, E, A = (value(fit[q], C, s, iota) for q in QUANT)
    return between(np.ones_like(F), 1 - F, mu, POWER_R), between(1 + E, 1 + A, mu, POWER_G)


def angular_forms(d, powers=(-5, -4, -3, -2, -1, 1, 2, 3, 4, 5)):
    """Median over the stars of the largest error over theta when pole and equator are exact, per exponent: (R, g)."""
    one = np.ones(len(d["C"]))
    return {p: (float(np.median(np.abs(between(one, 1 - d["F"], d["mu"], p) / d["R"] - 1).max(1))),
                float(np.median(np.abs(between(1 + d["E"], 1 + d["A"], d["mu"], p) / d["g"] - 1).max(1)))) for p in powers}


def formula(r) -> str:
    def mono(i, j, k):
        p = lambda n, e: "" if not e else n + (str(e).translate(SUP) if e > 1 else "")
        return "·".join(t for t in (p("δ", i), p("ζ", k), p("σ", j)) if t)
    P = " ".join(f"{c:+.4g}" + (f" {mono(*t)}" if any(t) else "") for t, c in zip(r["terms"], r["coef"])).lstrip("+")
    lead = "σ" + ("·D(ι)" if r["third"] and r["quantity"] == "F" else "")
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
    return {"F": summary(F / d["F"] - 1), "R": summary(np.abs(R / d["R"] - 1).max(1)), "g": summary(np.abs(g / d["g"] - 1).max(1))}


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
    sets = {"held-out EOSs": join(hold), **{p.stem: load(p) for p in a.test}}
    # the range the published formulas were made for
    cut = lambda d: {k: (v[(d["sigma"] <= 0.1) & (d["C"] >= 0.18) & (d["C"] <= 0.28)] if isinstance(v, np.ndarray) and k not in ("mu", "names")
                         else v) for k, v in d.items()}
    sets.update({f"{n}, sigma<0.1": cut(d) for n, d in list(sets.items())})
    out = {"train": [p.stem for p in a.train], "n_models": len(tr["C"]), "C_range": [float(tr["C"].min()), float(tr["C"].max())]}
    af = angular_forms(tr)
    out["angular_forms"] = {str(p): v for p, v in af.items()}
    lines = ["angular form X^p linear in cos^2(theta), pole and equator exact: median of the largest error over theta",
             "  p      " + "".join(f"{p:9d}" for p in af), "  R  1e-4" + "".join(f"{1e4*v[0]:9.2f}" for v in af.values()),
             "  g  1e-4" + "".join(f"{1e4*v[1]:9.2f}" for v in af.values())]
    for name, third in (("two inputs (C, sigma)", False), ("three inputs (C, sigma, iota)", True)):
        fit = {q: fit_one(tr, q, third, TOL[third]) for q in QUANT}
        lines += [f"\n{name}"] + ["  " + formula(r) for r in fit.values()]
        out[name] = {"fit": fit, "errors": {n: judge(d, *shape(fit, d["C"], d["sigma"], d["mu"], d["iota"])) for n, d in sets.items()}}
    for name, f in (("AlGendy & Morsink 2014", algendy_morsink), ("Mauviard et al. 2026", mauviard)):
        out[name] = {"errors": {n: judge(d, *f(d["C"], d["sigma"], d["mu"])) for n, d in sets.items()}}
    lines.append(f"\n{'':32s}{'data':34s}{'flattening: bias/robust/p95 [%]':36s}{'max |dR/R| median/p95 [1e-4]':32s}max |dg/g| median/p95 [1e-3]")
    for name in [k for k in out if isinstance(out[k], dict) and "errors" in out[k]]:
        for n, e in out[name]["errors"].items():
            F, R, g = e["F"], e["R"], e["g"]
            lines.append(f"{name:32s}{n:34s}{100*F['bias']:+7.2f} {100*F['robust']:6.2f} {100*F['p95']:6.2f}{'':14s}"
                         f"{1e4*R['bias']:8.2f} {1e4*R['p95']:8.2f}{'':15s}{1e3*g['bias']:8.2f} {1e3*g['p95']:8.2f}")
    (a.out / "surface_shape.json").write_text(json.dumps(out, indent=1))
    (a.out / "surface_shape.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
