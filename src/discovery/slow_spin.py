"""Relations for observed neutron stars: what (C, sigma) fixes from zero spin up to sigma = SIGMA_MAX (PHASE7 §27).

The catalogues (QURS_measurable.md) are fitted at u >= 0.45, i.e. sigma >~ 0.15. Almost every star with a measured
mass and radius spins more slowly (NICER pulsars: sigma = 0.009-0.04), outside that range. Here the same RNS frames are
fitted from the static row on, with the two inputs a mass, a radius and a spin frequency give:

    C = G M / (R_e c^2),   sigma = Omega^2 R_e^3 / (G M)

    ln M0/M, ln Ibar, ln Qbar        = P(C, sigma)
    1 - R_pc, 1 - R_p/R_e, T/W       = sigma P(C, sigma)          (they vanish without rotation)

P: polynomial of degree DEG_C in C/0.2 - 1 and DEG_S in sigma. chi follows without a fit, chi = Ibar sqrt(sigma C^3).
Only stars of M >= M_MIN and C >= C_MIN enter. Least squares on the training EOSs, each spin row with the same weight;
errors on test EOSs, per sigma bin, and on the frames of a second family.

    python -m src.discovery.slow_spin fit --frames F.h5 [--other G.h5] --out DIR
    python -m src.discovery.slow_spin apply --fit DIR/slow_spin.json --stars STARS.csv --out DIR

STARS.csv: name, M_Msun, M_minus, M_plus, R_km, R_minus, R_plus, spin_Hz (68 % errors), further columns are kept. The
M and R errors are sampled as independent split normals: an approximation; with posterior samples use `evaluate`.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

G, CLIGHT, MSUN = 6.67430e-11, 2.99792458e8, 1.988409870698051e30
DEG_C, DEG_S, SIGMA_MAX, C_MIN, M_MIN = 5, 2, 0.25, 0.06, 1.0
BINS = (0.0, 0.03, 0.06, 0.12, 0.25)
CHANNEL = {"M0_M": "M0_over_M", "Ibar": "I_bar", "Qbar": "Q_bar", "flat_pc": "Rp_circ_over_Re", "flat_p": "Rp_over_Re",
           "TW": "T_W"}
LOG = ("M0_M", "Ibar", "Qbar")                 # ln y = P; the others are sigma * P
STATIC = ("M0_M",)                             # defined on the static row


def compactness(M_msun, R_km):
    return G * np.asarray(M_msun) * MSUN / (np.asarray(R_km) * 1e3 * CLIGHT**2)


def spin_parameter(M_msun, R_km, nu_hz):
    return (2 * np.pi * np.asarray(nu_hz)) ** 2 * (np.asarray(R_km) * 1e3) ** 3 / (G * np.asarray(M_msun) * MSUN)


def design(C, s):
    c = np.asarray(C) / 0.2 - 1
    s = np.asarray(s)
    return np.stack([c**i * s**j for j in range(DEG_S + 1) for i in range(DEG_C + 1)], -1)


def evaluate(fit: dict, C, s) -> dict:
    """All outputs at (C, sigma), plus chi = Ibar sqrt(sigma C^3)."""
    D = design(C, s)
    out = {n: np.exp(D @ np.array(r["coef"])) if n in LOG else np.asarray(s) * (D @ np.array(r["coef"]))
           for n, r in fit["outputs"].items()}
    out["chi"] = out["Ibar"] * np.sqrt(np.asarray(s) * np.asarray(C) ** 3)
    return out


def load(path, split=None):
    """{name: values} of the stable stars with M >= M_MIN, C >= C_MIN, sigma <= SIGMA_MAX, as flat arrays."""
    import h5py
    dec = lambda a: [x.decode() if isinstance(x, bytes) else str(x) for x in a]
    with h5py.File(path, "r") as h:
        ch = dec(h["frames"].attrs["channel_names"] if "channel_names" in h["frames"].attrs else h.attrs["channel_names"])
        fn = dec(h["eos_features"].attrs["feature_names"])
        F, m = h["frames"][()], h["valid_mask"][()].astype(bool) & h["stable_mask"][()].astype(bool)
        feat, u, sp = h["eos_features"][()], h["u"][()], np.array(dec(h["split"][()]))
    if split:
        k = sp == split
        F, m, feat = F[k], m[k], feat[k]
    f = lambda n: F[:, ch.index(n)].astype(float)
    ones = np.ones(m.shape)
    mt = feat[:, fn.index("M_TOV")][:, None, None] * ones
    C = f("M_over_MTOV") / f("R_e_over_RTOV") * feat[:, fn.index("C_TOV")][:, None, None]
    rot = u[None, None, :] * ones > 0
    with np.errstate(divide="ignore", invalid="ignore"):
        s = np.where(rot, f("chi") ** 2 / (f("I_bar") ** 2 * C**3), 0.0)
    M = f("M_over_MTOV") * mt
    use = m & np.isfinite(s) & (s <= SIGMA_MAX) & (C >= C_MIN) & (M >= M_MIN)
    out = {"C": C[use], "sigma": s[use], "row": (np.arange(len(u))[None, None, :] * ones)[use].astype(int),
           "eos": (np.arange(len(F))[:, None, None] * ones)[use].astype(int), "M": M[use]}
    for n, c in CHANNEL.items():
        if c in ch:
            y = f(c)[use]
            out[n] = 1 - y if n.startswith("flat") else y
    return out


def _system(d, n):
    """Weighted design matrix and target of output n, and its star selection (relative residuals for every output)."""
    ok = _select(d, n)
    w = np.sqrt((1 / np.bincount(d["row"], minlength=d["row"].max() + 1).clip(1))[d["row"][ok]])[:, None]
    D = design(d["C"][ok], d["sigma"][ok])
    if n in LOG:
        return D * w, np.log(d[n][ok]) * w[:, 0]
    return D * (d["sigma"][ok] / d[n][ok])[:, None] * w, w[:, 0]


def short(d, n, tol=1.03):
    """Fewest terms (greedy) whose rms on the training stars is within tol of the full polynomial's."""
    A, y = _system(d, n)
    N, b, yy = A.T @ A, A.T @ y, float(y @ y)
    rms = lambda k: max(yy - b[k] @ np.linalg.solve(N[np.ix_(k, k)], b[k]), 0) ** 0.5
    lim = tol * max(yy - b @ np.linalg.lstsq(N, b, rcond=None)[0], (1e-5) ** 2 * yy) ** 0.5       # floor: exact data
    keep = [0]
    while rms(keep) > lim and len(keep) < len(b):
        keep.append(min((j for j in range(len(b)) if j not in keep), key=lambda j: rms(keep + [j])))
    for j in list(keep):                                             # drop what later terms made superfluous
        k = [x for x in keep if x != j]
        if k and rms(k) <= lim:
            keep = k
    keep.sort()
    coef = np.zeros(len(b))
    coef[keep] = np.linalg.solve(N[np.ix_(keep, keep)], b[keep])
    return coef


def formula(n, coef) -> str:
    t = []
    for k, c in enumerate(coef):
        if c:
            i, j = k % (DEG_C + 1), k // (DEG_C + 1)
            m = "·".join(x for x in ("δ" + (f"^{i}" if i > 1 else "") if i else "", "σ" + (f"^{j}" if j > 1 else "") if j else "") if x)
            t.append(f"{c:+.5g}" + (f" {m}" if m else ""))
    p = " ".join(t).lstrip("+")
    name = {"M0_M": "M₀/M", "Ibar": "Ī", "Qbar": "Q̄", "flat_pc": "1 − R_pc", "flat_p": "1 − R_p/R_e", "TW": "T/W"}[n]
    return f"ln {name} = {p}" if n in LOG else f"{name} = σ·({p})"


def _select(d, n):
    return np.isfinite(d[n]) & ((d["sigma"] > 0) | (n in STATIC))


def errors(fit, d) -> dict:
    """Relative error of each output per sigma bin, test stars: robust sigma, 95th percentile, bias (fractions)."""
    P = evaluate(fit, d["C"], d["sigma"])
    d = {**d, "chi": d["Ibar"] * np.sqrt(d["sigma"] * d["C"] ** 3)}
    out = {}
    for n in P:
        if n not in d:
            continue
        ok = _select(d, n)
        rows = []
        for a, b in list(zip(BINS[:-1], BINS[1:])) + [(0.0, SIGMA_MAX)]:
            w = ok & (d["sigma"] >= a) & (d["sigma"] <= b)
            if w.sum() < 50:
                rows.append(None)
                continue
            r = P[n][w] / d[n][w] - 1
            med = np.median(r)
            rows.append({"n": int(w.sum()), "robust": float(1.4826 * np.median(np.abs(r - med))), "bias": float(med),
                         "p95": float(np.quantile(np.abs(r), 0.95)), "max": float(np.abs(r).max())})
        out[n] = rows
    return out


def fit(d) -> dict:
    out = {"deg": [DEG_C, DEG_S], "sigma_max": SIGMA_MAX, "C_range": [float(d["C"].min()), float(d["C"].max())],
           "M_min": M_MIN, "n_stars": int(len(d["C"])), "n_eos": int(len(np.unique(d["eos"]))), "outputs": {}}
    for n in CHANNEL:
        if n in d:
            A, y = _system(d, n)
            c = short(d, n)
            out["outputs"][n] = {"coef": np.linalg.lstsq(A, y, rcond=None)[0].tolist(), "short": c.tolist(), "formula": formula(n, c)}
    return out


def split_normal(rng, x, lo, hi, n):
    z = np.abs(rng.standard_normal(n))
    up = rng.random(n) < hi / (lo + hi) if lo + hi > 0 else np.ones(n, bool)
    return np.where(up, x + hi * z, x - lo * z)


def apply(ft: dict, rows: list, n: int = 40_000, seed: int = 0) -> list:
    """Per star: median and 68 % range of every output from the M and R errors alone, and the relation's own error."""
    rng, out = np.random.default_rng(seed), []
    for r in rows:
        v = {k: float(r[k]) for k in ("M_Msun", "M_minus", "M_plus", "R_km", "R_minus", "R_plus", "spin_Hz")}
        M = split_normal(rng, v["M_Msun"], v["M_minus"], v["M_plus"], n)
        R = split_normal(rng, v["R_km"], v["R_minus"], v["R_plus"], n)
        ok = (M > 0.3) & (R > 5)
        C, s = compactness(M[ok], R[ok]), spin_parameter(M[ok], R[ok], v["spin_Hz"])
        inside = (C >= ft["C_range"][0]) & (C <= ft["C_range"][1]) & (s <= SIGMA_MAX)
        P = evaluate(ft, C, s)
        P |= {"C": C, "sigma": s, "Mb_Msun": P["M0_M"] * M[ok], "I45": P["Ibar"] * (M[ok] * MSUN) ** 3 * G**2 / CLIGHT**4 / 1e38}
        o = {"name": r["name"], "inside": float(inside.mean()), "in": v}
        b = min(int(np.searchsorted(BINS[1:], np.median(s))), len(BINS) - 2)
        for k, x in P.items():
            q = np.quantile(x[inside], [0.16, 0.5, 0.84]) if inside.any() else [np.nan] * 3
            src = {"Mb_Msun": "M0_M", "I45": "Ibar"}.get(k, k)
            e = ft.get("errors", {}).get(src)
            o[k] = {"median": float(q[1]), "lo": float(q[0]), "hi": float(q[2]),
                    "relation_error": e[b]["robust"] if e and e[b] else None}
        out.append(o)
    return out


def report_fit(ft) -> str:
    md = [f"# Relations in (C, σ) from zero spin to σ = {SIGMA_MAX}, `{ft['frames']}`", "",
          f"{ft['n_stars']} training stars of {ft['n_eos']} EOSs, M ≥ {M_MIN} M☉, {ft['C_range'][0]:.3f} ≤ C ≤ {ft['C_range'][1]:.3f}. "
          "Relative error on the test EOSs, robust σ / 95th percentile, %; second line: bias / robust σ on the other family.", "",
          "| output | " + " | ".join(f"σ {a}–{b}" for a, b in zip(BINS[:-1], BINS[1:])) + " | all |", "|---" * (len(BINS) + 1) + "|"]
    for n, rows in ft["errors"].items():
        md.append(f"| {n} | " + " | ".join("–" if r is None else f"{100 * r['robust']:.3f} / {100 * r['p95']:.2f}" for r in rows) + " |")
        o = ft.get("errors_other", {}).get(n)
        if o:
            md.append("| ↳ other family | " + " | ".join("–" if r is None else f"{100 * r['bias']:+.3f} / {100 * r['robust']:.3f}" for r in o) + " |")
    md += ["", "Short formulas, δ = C/0.2 − 1 (fewest terms within 3 % of the full fit's rms; robust σ / 95th percentile on the test "
           "EOSs, all σ, %):", ""]
    for n, o in ft["outputs"].items():
        e = ft["errors_short"][n][-1]
        md.append(f"    {o['formula']}      [{100 * e['robust']:.2f} / {100 * e['p95']:.2f}]")
    md += ["", "χ = Ī √(σ C³) without a fit."]
    return "\n".join(md) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a1, a2 = sub.add_parser("fit"), sub.add_parser("apply")
    a1.add_argument("--frames", required=True)
    a1.add_argument("--other")
    a2.add_argument("--fit", type=Path, required=True)
    a2.add_argument("--stars", type=Path, required=True)
    for a in (a1, a2):
        a.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    if a.cmd == "fit":
        ft = fit(load(a.frames, "train"))
        test = load(a.frames, "test")
        ft["frames"], ft["errors"] = Path(a.frames).name, errors(ft, test)
        ft["errors_short"] = errors({"outputs": {n: {"coef": o["short"]} for n, o in ft["outputs"].items()}}, test)
        if a.other:
            ft["other"], ft["errors_other"] = Path(a.other).name, errors(ft, load(a.other, "test"))
        (a.out / "slow_spin.json").write_text(json.dumps(ft, indent=1))
        (a.out / "slow_spin.md").write_text(report_fit(ft))
        print(report_fit(ft))
        return 0
    with open(a.stars, newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["M_Msun"] and r["R_km"] and r["spin_Hz"]]
    res = apply(json.loads(a.fit.read_text()), rows)
    (a.out / "stars.json").write_text(json.dumps(res, indent=1))
    print(f"{len(res)} stars")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
