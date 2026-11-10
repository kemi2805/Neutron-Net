"""A compact closed form for the four-observable relation W/M(Ibar, chi, Qbar) (PHASE7 §20.1-20.2).

The full total-degree-10 polynomial (286 coefficients) holds to 0.029 % in W/M (0.018 % in chi). Which few
terms carry that? Variables, centred at fixed round numbers so that the printed form is readable:
    L = ln(Ibar / I0),  X = chi^2 (or chi^2 - X0),  Q = ln(Qbar / Q0),   target ln(W/M),
with W/M = chi^2 / (2 Ibar T/W) (RNS: T = J Omega / 2, W = M_p - M + T).

  * Sparse search: exact forward stepwise selection over the monomials L^i X^j Q^k of total degree <= DEG
    (the constant always in), on the train stars; every step is refitted and scored on the test EOSs.
    The result is a Pareto front, error against the number of coefficients.
  * Structured form "two triples and one number": ln W/M = F(L, X) + kappa (ln Qbar - G(L, X)), with F the
    binding-energy triple W/M(Ibar, chi) and G the I-Q triple Qbar(Ibar, chi): the star's deviation from I-Q,
    times kappa, is its deviation from W/M(Ibar, chi). Kappa constant, or linear in (L, X).
  * kappa forms (--kappa): the structured form showed corr(r_F, r_G) = +0.975 and kappa ~ 1, i.e. W/M / Qbar^kappa
    nearly a function of (Ibar, chi) alone. Scanned directly: ln W/M - kappa ln Qbar = P_d(L, X) with kappa = 1
    or fitted (a triple in a new combination); graded forms ln W/M = H(L, X) + K(L, X) dQ + M(L, X) dQ^2 with
    dQ = ln Qbar - G(L, X) the star's deviation from I-Q; and ln chi - kappa ln Qbar = P_d(ln Ibar, ln T/W).
  * The chosen sparse form is checked for transfer between families (fit on one, score on the other) and
    outside its u range (0.2 <= u < 0.45, where RNS resolves Qbar to ~1 % only). Its error is also given in
    chi, solving W/M_fit(Ibar, chi, Qbar) = chi^2 / (2 Ibar T/W) for chi at the star's (Ibar, T/W, Qbar).

    python -m src.discovery.closed_form_quad --frames FRAMES.h5 [--u-min 0.45] [--deg 6] [--kmax 40] \
        [--families pqcd_v1 pqcd_v2] --out DIR
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src.discovery.baseline import cheb_features, exponents, lstsq
from src.discovery.quad_scan import load, robust, stars

NAMES = ("WM", "Ibar", "chi", "Qbar", "TW")


def round2(v: float) -> float:
    """v to two significant digits (the centring constants)."""
    return float(f"{v:.2g}")


def variables(t, c):
    """(L, X, Q) of a star table t (log observables) for the centring c = {"I0", "X0", "Q0"}."""
    return np.column_stack([t["Ibar"] - np.log(c["I0"]), np.exp(2 * t["chi"]) - c["X0"], t["Qbar"] - np.log(c["Q0"])])


def design(V, terms):
    return np.column_stack([np.prod(V ** np.asarray(e)[None, :], axis=1) for e in terms])


def d_design_dX(V, terms):
    """d/dX of every monomial (X is column 1)."""
    cols = []
    for e in terms:
        if e[1] == 0:
            cols.append(np.zeros(len(V)))
        else:
            e2 = (e[0], e[1] - 1, e[2])
            cols.append(e[1] * np.prod(V ** np.asarray(e2)[None, :], axis=1))
    return np.column_stack(cols)


def forward_select(Phi, y, kmax):
    """Exact forward stepwise least squares, constant (column 0) first. Returns the selected column order."""
    norms = np.linalg.norm(Phi, axis=0)
    R = Phi / np.where(norms > 0, norms, 1.0)
    q = R[:, 0] / np.linalg.norm(R[:, 0])
    r = y - q * (q @ y)
    R = R - np.outer(q, q @ R)
    sel = [0]
    for _ in range(min(kmax, Phi.shape[1]) - 1):
        nrm = (R ** 2).sum(0)
        gain = np.where(nrm > 1e-10, (R.T @ r) ** 2 / np.where(nrm > 1e-10, nrm, 1.0), -1.0)
        gain[sel] = -1.0
        j = int(np.argmax(gain))
        if gain[j] <= 0:
            break
        q = R[:, j] / np.sqrt(nrm[j])
        r = r - q * (q @ r)
        R = R - np.outer(q, q @ R)
        sel.append(j)
    return sel


def chi_error(V, t, terms, coef, c, steps=4):
    """ln chi solving ln W/M_fit(L, chi^2 - X0, Q) = 2 ln chi - ln 2 - ln Ibar - ln T/W, minus the true ln chi."""
    s = t["chi"].copy()
    W = V.copy()
    for _ in range(steps):
        X = np.exp(2 * s)
        W[:, 1] = X - c["X0"]
        g = design(W, terms) @ coef - (2 * s - np.log(2.0) - t["Ibar"] - t["TW"])
        dg = 2 * X * (d_design_dX(W, terms) @ coef) - 2.0
        s = s - g / dg
    return s - t["chi"]


def metrics(r, eos=None, u=None):
    a = np.abs(r)
    out = {"n": int(len(r)), "robust": robust(r), "bias": float(np.median(r)), "rms": float(np.sqrt(np.mean(r ** 2))),
           "p99": float(np.quantile(a, 0.99)), "max": float(a.max())}
    if eos is not None:
        ue, inv = np.unique(eos, return_inverse=True)
        per = np.zeros(len(ue))
        np.maximum.at(per, inv, a)
        out["worst_eos"] = [[str(e), float(per[k])] for k, e in zip(np.argsort(-per)[:3], ue[np.argsort(-per)[:3]])]
    if u is not None:
        out["robust_u_lt_0.7"], out["robust_u_ge_0.7"] = robust(r[u < 0.7]), robust(r[u >= 0.7])
    return out


def label(e):
    s = "".join(f"{v}{'^' + str(p) if p > 1 else ''}" for v, p in zip("LXQ", e) if p)
    return s or "1"


def fit_terms(tr, te, terms, c, data_ids=None, u=None):
    Vtr, Vte = variables(tr, c), variables(te, c)
    coef = lstsq(design(Vtr, terms), tr["WM"])
    r = te["WM"] - design(Vte, terms) @ coef
    m = metrics(r, data_ids, u)
    m["chi"] = metrics(chi_error(Vte, te, terms, coef, c))
    m["train_robust"] = robust(tr["WM"] - design(Vtr, terms) @ coef)
    return coef, m


def structured(tr, te, c, deg=6, kappa_linear=False):
    """ln W/M = F(L, X) + kappa (ln Qbar - G(L, X)) with F, G total degree deg in (L, X)."""
    tri = [e for e in exponents(3, deg) if e[2] == 0]
    Vtr, Vte = variables(tr, c), variables(te, c)
    Atr, Ate = design(Vtr, tri), design(Vte, tri)
    cF, cG = lstsq(Atr, tr["WM"]), lstsq(Atr, tr["Qbar"])
    rF, rG = tr["WM"] - Atr @ cF, tr["Qbar"] - Atr @ cG
    K = np.column_stack([np.ones(len(rG)), Vtr[:, 0], Vtr[:, 1]]) if kappa_linear else np.ones((len(rG), 1))
    ck = lstsq(K * rG[:, None], rF)
    Kte = np.column_stack([np.ones(len(te["WM"])), Vte[:, 0], Vte[:, 1]]) if kappa_linear else np.ones((len(te["WM"]), 1))
    dG = te["Qbar"] - Ate @ cG
    pred = Ate @ cF + (Kte @ ck) * dG
    m = metrics(te["WM"] - pred)
    m["triple_alone"] = metrics(te["WM"] - Ate @ cF)
    m["n_coef"] = 2 * len(tri) + len(ck)
    m["kappa"] = [float(v) for v in ck]
    m["corr_rF_rG_train"] = float(np.corrcoef(rF, rG)[0, 1])
    return m


def run(frames, u_min=0.45, deg=6, kmax=40, families=(), tol=1.15, max_train=400_000, seed=0):
    data, lny, base = load(frames, u_min)
    rng = np.random.default_rng(seed)
    tr, _, _ = stars(data, lny, base, NAMES, "train", None, max_train, rng)
    te, eos_te, u_te = stars(data, lny, base, NAMES, "test", None, 0, rng)
    ids = np.array([str(data.eos_ids[k]) for k in eos_te])
    X = np.exp(2 * tr["chi"])
    res = {"frames": str(frames), "u_min": u_min, "deg": deg, "n_train": int(len(X)), "n_test": int(len(ids)),
           "ranges": {"Ibar": [float(np.exp(tr["Ibar"]).min()), float(np.exp(tr["Ibar"]).max())],
                      "chi": [float(np.exp(tr["chi"]).min()), float(np.exp(tr["chi"]).max())],
                      "Qbar": [float(np.exp(tr["Qbar"]).min()), float(np.exp(tr["Qbar"]).max())]},
           "charts": {}}
    lib = exponents(3, deg)
    full_coef, full = fit_terms(tr, te, lib, {"I0": 1.0, "X0": 0.0, "Q0": 1.0}, ids, u_te)
    res["full"] = {"n_coef": len(lib), **full}
    for chart, x0 in (("X = chi^2", 0.0), ("X = chi^2 - X0", round2(float(np.median(X))))):
        c = {"I0": round2(float(np.exp(np.median(tr["Ibar"])))), "X0": x0, "Q0": round2(float(np.exp(np.median(tr["Qbar"]))))}
        sel = forward_select(design(variables(tr, c), lib), tr["WM"], kmax)
        path = []
        for k in range(1, len(sel) + 1):
            terms = [lib[j] for j in sel[:k]]
            coef, m = fit_terms(tr, te, terms, c, ids, u_te)
            path.append({"k": k, "added": label(lib[sel[k - 1]]), **m})
        target = tol * full["robust"]
        pick = next((p for p in path if p["robust"] <= target and p["p99"] <= tol * full["p99"]), path[-1])
        k = pick["k"]
        terms = [lib[j] for j in sel[:k]]
        coef, _ = fit_terms(tr, te, terms, c)
        out = {"centring": c, "path": path, "pick_k": k, "pick_rule": f"robust and p99 within {tol}x of the full degree-{deg} fit",
               "terms": [list(e) for e in terms], "labels": [label(e) for e in terms], "coef": [float(v) for v in coef]}
        # transfer between families, and the slow rows outside the fitted u range
        out["transfer"] = []
        fam_tr = {f: stars(data, lny, base, NAMES, "train", f, max_train, rng)[0] for f in families}
        fam_te = {f: stars(data, lny, base, NAMES, "test", f, 0, rng)[0] for f in families}
        for f in families:
            for e in families:
                if f == e:
                    continue
                _, m = fit_terms(fam_tr[f], fam_te[e], terms, c)          # fitted on f, scored on e
                _, mo = fit_terms(fam_tr[e], fam_te[e], terms, c)         # e's own fit, the reference
                out["transfer"].append({"fit": f, "eval": e, **{k2: m[k2] for k2 in ("robust", "bias", "p99", "max")},
                                        "own_fit_robust": mo["robust"], "own_fit_bias": mo["bias"]})
        if u_min > 0.2 + 1e-9:
            d2, l2, b2 = load(frames, 0.2)
            slow = b2.copy()
            slow &= (d2.u[None, None, :] < u_min - 1e-9)
            tes, eos_s, u_s = stars(d2, l2, slow, NAMES, "test", None, 0, rng)
            if len(tes["WM"]) > 100:
                r = tes["WM"] - design(variables(tes, c), terms) @ coef
                out["slow_rows_0.2_to_u_min"] = metrics(r)
        res["charts"][chart] = out
    res["structured"] = {f"deg{d}{'_kappa_linear' if kl else ''}": structured(tr, te, res["charts"]["X = chi^2"]["centring"], d, kl)
                         for d in (4, 6) for kl in (False, True)}
    return res


class Cheb:
    """Chebyshev features of total degree <= deg, inputs mapped to [-1, 1] on the training range."""

    def __init__(self, Ztr, deg):
        self.lo, hi = Ztr.min(0), Ztr.max(0)
        self.span = np.where(hi > self.lo, hi - self.lo, 1.0)
        self.deg = deg

    def __call__(self, Z):
        return cheb_features(2.0 * (Z - self.lo) / self.span - 1.0, self.deg)


def chi_error_generic(pred, te, c, steps=4, h=1e-6):
    """chi solved from pred(L, X, Q) = ln W/M = 2 ln chi - ln 2 - ln Ibar - ln T/W (numerical derivative)."""
    s = te["chi"].copy()
    V = variables(te, c)

    def g(sv):
        W = V.copy()
        W[:, 1] = np.exp(2 * sv) - c["X0"]
        return pred(W) - (2 * sv - np.log(2.0) - te["Ibar"] - te["TW"])
    for _ in range(steps):
        g0 = g(s)
        s = s - g0 / ((g(s + h) - g0) / h)
    return s - te["chi"]


def make_form(kind, tr, c, d=None, kappa=None, dH=None, dK=None, dM=None, dG=6):
    """Fit a kappa form on the star table tr. Returns (predict(V) -> ln W/M or ln chi, n_coef, info)."""
    V = variables(tr, c)
    LX = V[:, :2]
    if kind == "pure":                          # ln W/M - kappa Q = P_d(L, X)
        H = Cheb(LX, d)
        if kappa is None:
            A = np.column_stack([H(LX), V[:, 2]])
            coef = lstsq(A, tr["WM"])
            k = float(coef[-1])
            return (lambda W: np.column_stack([H(W[:, :2]), W[:, 2]]) @ coef), A.shape[1], {"kappa": k}
        coef = lstsq(H(LX), tr["WM"] - kappa * V[:, 2])
        return (lambda W: H(W[:, :2]) @ coef + kappa * W[:, 2]), len(coef), {"kappa": kappa}
    if kind == "graded":                        # H(L, X) + K(L, X) dQ + M(L, X) dQ^2, dQ = Q - G(L, X)
        G = Cheb(LX, dG)
        cG = lstsq(G(LX), V[:, 2])
        H, K = Cheb(LX, dH), Cheb(LX, dK)
        M = Cheb(LX, dM) if dM is not None else None

        def feats(W):
            dq = W[:, 2] - G(W[:, :2]) @ cG
            cols = [H(W[:, :2]), K(W[:, :2]) * dq[:, None]]
            if M is not None:
                cols.append(M(W[:, :2]) * (dq ** 2)[:, None])
            return np.column_stack(cols)
        coef = lstsq(feats(V), tr["WM"])
        return (lambda W: feats(W) @ coef), len(coef) + len(cG), {"n_G": len(cG)}
    if kind == "chi":                           # ln chi - kappa ln Qbar = P_d(ln Ibar, ln T/W): chi directly
        Z = np.column_stack([tr["Ibar"], tr["TW"]])
        H = Cheb(Z, d)
        A = np.column_stack([H(Z), tr["Qbar"]])
        coef = lstsq(A, tr["chi"])
        return (lambda t: np.column_stack([H(np.column_stack([t["Ibar"], t["TW"]])), t["Qbar"]]) @ coef), A.shape[1], \
            {"kappa": float(coef[-1])}
    raise ValueError(kind)


def score_form(kind, pred, te, c):
    if kind == "chi":
        r = te["chi"] - pred(te)
        return {"chi": metrics(r)}
    r = te["WM"] - pred(variables(te, c))
    return {"wm": metrics(r), "chi": metrics(chi_error_generic(pred, te, c))}


def kappa_scan(data, lny, base, c, families=(), slow=None, max_train=400_000, seed=1):
    rng = np.random.default_rng(seed)
    tr, _, _ = stars(data, lny, base, NAMES, "train", None, max_train, rng)
    te, _, _ = stars(data, lny, base, NAMES, "test", None, 0, rng)
    fam_tr = {f: stars(data, lny, base, NAMES, "train", f, max_train, rng)[0] for f in families}
    fam_te = {f: stars(data, lny, base, NAMES, "test", f, 0, rng)[0] for f in families}
    specs = []
    for d in (3, 4, 5, 6, 8):
        specs.append((f"ln W/M − ln Q̄ = P{d}(L, X)", "pure", {"d": d, "kappa": 1.0}))
        specs.append((f"ln W/M − κ ln Q̄ = P{d}(L, X)", "pure", {"d": d}))
        specs.append((f"ln χ − κ ln Q̄ = P{d}(ln Ī, ln T/W)", "chi", {"d": d}))
    for dH in (4, 6, 8):
        for dK in (0, 1, 2, 3):
            for dM in (None, 0, 1):
                specs.append((f"H{dH} + K{dK}·ΔQ" + (f" + M{dM}·ΔQ²" if dM is not None else ""), "graded",
                              {"dH": dH, "dK": dK, "dM": dM}))
    out = []
    for name, kind, kw in specs:
        pred, n, info = make_form(kind, tr, c, **kw)
        row = {"form": name, "kind": kind, **kw, "n_coef": n, **info, **score_form(kind, pred, te, c)}
        if slow is not None:
            row["slow"] = score_form(kind, pred, slow, c)
        row["transfer"] = []
        for f in families:
            for e in families:
                if f != e:
                    pf, _, _ = make_form(kind, fam_tr[f], c, **kw)
                    m = score_form(kind, pf, fam_te[e], c)
                    key = "chi" if kind == "chi" else "wm"
                    row["transfer"].append({"fit": f, "eval": e, "robust": m[key]["robust"], "bias": m[key]["bias"],
                                            "max": m[key]["max"]})
        out.append(row)
        print(name, n, {k: round(v * 100, 4) for k, v in (row.get("wm") or row["chi"]).items() if k in ("robust", "p99", "max")},
              flush=True)
    return out


CHARTS = {   # inputs of the kappa = 1 triple ln(W/M / Qbar) = P(a, b), from (ln Ibar, chi^2)
    "(ln Ī, χ²)": lambda lnI, X: np.column_stack([lnI, X]),
    "(ln Ī, ln χ)": lambda lnI, X: np.column_stack([lnI, 0.5 * np.log(X)]),
    "(ln Ī, χ)": lambda lnI, X: np.column_stack([lnI, np.sqrt(X)]),
    "(Ī^-1/2, χ²)": lambda lnI, X: np.column_stack([np.exp(-0.5 * lnI), X]),
    "(Ī^-1, χ²)": lambda lnI, X: np.column_stack([np.exp(-lnI), X]),
    "(ln Ī, χ²/Ī)": lambda lnI, X: np.column_stack([lnI, X * np.exp(-lnI)]),
}


def triple_charts(tr, te, c, slow=None, degrees=(3, 4, 5, 6, 7, 8), fam_tr=None, fam_te=None):
    """ln(W/M) - ln Qbar = P_d(chart(Ibar, chi)): which chart is most compact?"""
    from src.discovery.baseline import Polynomial
    out = []
    for name, ch in CHARTS.items():
        for d in degrees:
            P = Polynomial(d).fit(ch(tr["Ibar"], np.exp(2 * tr["chi"])), tr["WM"] - tr["Qbar"])

            def pred(W, P=P, ch=ch):               # W = (L, X, Q) of `variables`
                return P.predict(ch(W[:, 0] + np.log(c["I0"]), W[:, 1] + c["X0"])) + W[:, 2] + np.log(c["Q0"])
            row = {"chart": name, "deg": d, "n_coef": (d + 1) * (d + 2) // 2, **score_form("pure", pred, te, c)}
            if slow is not None:
                row["slow"] = score_form("pure", pred, slow, c)
            row["transfer"] = []
            for f in (fam_tr or {}):
                for e in (fam_te or {}):
                    if f != e:
                        Pf = Polynomial(d).fit(ch(fam_tr[f]["Ibar"], np.exp(2 * fam_tr[f]["chi"])),
                                               fam_tr[f]["WM"] - fam_tr[f]["Qbar"])
                        r = (fam_te[e]["WM"] - fam_te[e]["Qbar"]) - Pf.predict(ch(fam_te[e]["Ibar"], np.exp(2 * fam_te[e]["chi"])))
                        row["transfer"].append({"fit": f, "eval": e, "robust": robust(r), "bias": float(np.median(r)),
                                                "max": float(np.abs(r).max())})
            out.append(row)
            print(name, d, round(row["wm"]["robust"] * 100, 4), round(row["wm"]["max"] * 100, 3), flush=True)
    return out


def monomial_form(tr, te, c, d, slow=None):
    """The kappa = 1 triple in plain monomials of L = ln(Ibar/I0), X = chi^2: coefficients to print."""
    terms = [e for e in exponents(3, d) if e[2] == 0]
    Vtr, Vte = variables(tr, c), variables(te, c)
    coef = lstsq(design(Vtr, terms), tr["WM"] - tr["Qbar"])    # ln(W/M) - ln Qbar itself (no Q0 in the constant)

    def pred(W):
        return design(W, terms) @ coef + W[:, 2] + np.log(c["Q0"])
    out = {"deg": d, "centring": c, "terms": [label(e) for e in terms], "coef": [float(v) for v in coef],
           **score_form("pure", pred, te, c)}
    if slow is not None:
        out["slow"] = score_form("pure", pred, slow, c)
    r = te["WM"] - pred(Vte)
    out["train_robust"] = robust(tr["WM"] - pred(Vtr))
    return out


def report_charts(rows, mono) -> str:
    L = ["## The κ = 1 triple ln(W/M) − ln Q̄ = P_d(chart): charts and degrees", "",
         "| chart | degree | coefficients | W/M robust / p99 / max | χ robust / p99 / max | v1 → v2 | v2 → v1 | slow rows, χ |",
         "|---" * 8 + "|"]
    f3 = lambda m: f"{pct(m['robust'])} / {pct(m['p99'], '.3f')} / {pct(m['max'], '.3f')}"
    for r in rows:
        tr = {(t["fit"], t["eval"]): t for t in r["transfer"]}
        ft = lambda t: f"{pct(t['robust'])}, {pct(t['bias'], '+.4f')}" if t else "—"
        L.append(f"| {r['chart']} | {r['deg']} | {r['n_coef']} | {f3(r['wm'])} | {f3(r['chi'])} | "
                 f"{ft(tr.get(('pqcd_v1', 'pqcd_v2')))} | {ft(tr.get(('pqcd_v2', 'pqcd_v1')))} | "
                 f"{f3(r['slow']['chi']) if 'slow' in r else '—'} |")
    for m in mono:
        c = m["centring"]
        L += ["", f"### ln(W/M) − ln Q̄ = Σ a_ij L^i X^j, L = ln(Ī/{c['I0']:g}), X = χ², degree {m['deg']}", "",
              f"Test: W/M {f3(m['wm'])} %, χ {f3(m['chi'])} %" + (f"; slow rows χ {f3(m['slow']['chi'])} %" if "slow" in m else "") + ".", "",
              "| term | a |", "|---|---|"]
        L += [f"| {t} | {v:+.8e} |" for t, v in zip(m["terms"], m["coef"])]
    return "\n".join(L) + "\n"


def report_kappa(rows) -> str:
    L = ["## κ forms: W/M ÷ Q̄^κ as a function of (Ī, χ), and the graded expansion in the I–Q deviation", "",
         "Robust / p99 / max in %; W/M error and the χ error solved from it (χ forms: χ directly); transfer = robust, bias "
         "of a fit on one family scored on the other; slow = 0.2 ≤ u < 0.45 (outside the fitted range).", "",
         "| form | coefficients | κ | W/M | χ | v1 → v2 | v2 → v1 | slow rows (χ) |", "|---" * 8 + "|"]
    for r in rows:
        w = r.get("wm")
        f3 = lambda m: f"{pct(m['robust'])} / {pct(m['p99'], '.3f')} / {pct(m['max'], '.3f')}"
        tr = {(t["fit"], t["eval"]): t for t in r["transfer"]}
        t12 = tr.get(("pqcd_v1", "pqcd_v2"))
        t21 = tr.get(("pqcd_v2", "pqcd_v1"))
        ft = lambda t: f"{pct(t['robust'])}, {pct(t['bias'], '+.4f')}" if t else "—"
        k = f"{r['kappa']:.4f}" if "kappa" in r else "—"
        sl = f3(r["slow"]["chi"]) if "slow" in r else "—"
        L.append(f"| {r['form']} | {r['n_coef']} | {k} | {f3(w) if w else '—'} | {f3(r['chi'])} | {ft(t12)} | {ft(t21)} | {sl} |")
    return "\n".join(L) + "\n"


def pct(v, f=".4f"):
    return "—" if v is None else format(100 * v, f)


def report(res) -> str:
    f = res["full"]
    L = [f"# A compact closed form for W/M(Ī, χ, Q̄): `{Path(res['frames']).name}`, u ≥ {res['u_min']}", "",
         f"Train {res['n_train']} stars, test {res['n_test']} stars. Ranges: Ī {res['ranges']['Ibar'][0]:.2f}–{res['ranges']['Ibar'][1]:.2f}, "
         f"χ {res['ranges']['chi'][0]:.3f}–{res['ranges']['chi'][1]:.3f}, Q̄ {res['ranges']['Qbar'][0]:.2f}–{res['ranges']['Qbar'][1]:.2f}.", "",
         f"Full total-degree-{res['deg']} polynomial ({f['n_coef']} coefficients): W/M robust {pct(f['robust'])} / p99 {pct(f['p99'], '.3f')} / "
         f"max {pct(f['max'], '.3f')} %; χ {pct(f['chi']['robust'])} / {pct(f['chi']['p99'], '.3f')} / {pct(f['chi']['max'], '.3f')} %.", ""]
    for chart, o in res["charts"].items():
        c = o["centring"]
        L += [f"## Chart L = ln(Ī/{c['I0']:g}), {chart.replace('X0', format(c['X0'], 'g'))}, Q = ln(Q̄/{c['Q0']:g})", "",
              "Forward selection (train), scored on the test EOSs; W/M and χ errors in %:", "",
              "| k | term added | W/M robust | p99 | max | χ robust | χ p99 | χ max |", "|---" * 8 + "|"]
        for p in o["path"]:
            mark = " ←" if p["k"] == o["pick_k"] else ""
            L.append(f"| {p['k']}{mark} | {p['added']} | {pct(p['robust'])} | {pct(p['p99'], '.3f')} | {pct(p['max'], '.3f')} | "
                     f"{pct(p['chi']['robust'])} | {pct(p['chi']['p99'], '.3f')} | {pct(p['chi']['max'], '.3f')} |")
        L += ["", f"**Chosen: k = {o['pick_k']}** ({o['pick_rule']}). ln(W/M) = Σ c · term:", "",
              "| term | coefficient |", "|---|---|"]
        L += [f"| {lab} | {cf:+.7e} |" for lab, cf in zip(o["labels"], o["coef"])]
        if o["transfer"]:
            L += ["", "| fit → scored | robust | bias | p99 | max | own fit: robust, bias |", "|---" * 6 + "|"]
            L += [f"| {t['fit']} → {t['eval']} | {pct(t['robust'])} | {pct(t['bias'], '+.4f')} | {pct(t['p99'], '.3f')} | "
                  f"{pct(t['max'], '.3f')} | {pct(t['own_fit_robust'])}, {pct(t['own_fit_bias'], '+.4f')} |" for t in o["transfer"]]
        if "slow_rows_0.2_to_u_min" in o:
            s = o["slow_rows_0.2_to_u_min"]
            L += ["", f"Outside the fitted range, 0.2 ≤ u < {res['u_min']} (test EOSs): robust {pct(s['robust'])} / p99 "
                      f"{pct(s['p99'], '.3f')} / max {pct(s['max'], '.3f')} %."]
        L.append("")
    L += ["## Two triples and one number: ln W/M = F(L, X) + κ (ln Q̄ − G(L, X))", "",
          "| F, G degree; κ | coefficients | robust | p99 | max | F alone (the W/M(Ī, χ) triple) | κ | corr(r_F, r_G), train |",
          "|---" * 8 + "|"]
    for name, s in res["structured"].items():
        L.append(f"| {name} | {s['n_coef']} | {pct(s['robust'])} | {pct(s['p99'], '.3f')} | {pct(s['max'], '.3f')} | "
                 f"{pct(s['triple_alone']['robust'])} / {pct(s['triple_alone']['p99'], '.3f')} | "
                 f"{', '.join(f'{v:+.4f}' for v in s['kappa'])} | {s['corr_rF_rG_train']:+.3f} |")
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frames", required=True)
    ap.add_argument("--u-min", type=float, default=0.45)
    ap.add_argument("--deg", type=int, default=6)
    ap.add_argument("--kmax", type=int, default=40)
    ap.add_argument("--families", nargs="*", default=[])
    ap.add_argument("--tol", type=float, default=1.15)
    ap.add_argument("--kappa", action="store_true", help="only the kappa forms (W/M / Qbar^kappa, graded, chi)")
    ap.add_argument("--charts", action="store_true", help="only the kappa = 1 triple: charts, degrees, monomial coefficients")
    ap.add_argument("--mono-deg", type=int, nargs="*", default=[5, 6])
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    if a.charts:
        data, lny, base = load(a.frames, a.u_min)
        rng = np.random.default_rng(0)
        tr, _, _ = stars(data, lny, base, NAMES, "train", None, 400_000, rng)
        te, _, _ = stars(data, lny, base, NAMES, "test", None, 0, rng)
        c = {"I0": round2(float(np.exp(np.median(tr["Ibar"])))), "X0": 0.0, "Q0": round2(float(np.exp(np.median(tr["Qbar"]))))}
        slow = None
        if a.u_min > 0.2 + 1e-9:
            d2, l2, b2 = load(a.frames, 0.2)
            slow, _, _ = stars(d2, l2, b2 & (d2.u[None, None, :] < a.u_min - 1e-9), NAMES, "test", None, 0, rng)
        fam_tr = {f: stars(data, lny, base, NAMES, "train", f, 400_000, rng)[0] for f in a.families}
        fam_te = {f: stars(data, lny, base, NAMES, "test", f, 0, rng)[0] for f in a.families}
        rows = triple_charts(tr, te, c, slow, fam_tr=fam_tr, fam_te=fam_te)
        mono = [monomial_form(tr, te, c, d, slow) for d in a.mono_deg]
        (a.out / "kappa1_charts.json").write_text(json.dumps({"frames": a.frames, "u_min": a.u_min, "rows": rows, "mono": mono}, indent=1))
        md = f"# (W/M)/Q̄ as a function of (Ī, χ): `{Path(a.frames).name}`, u ≥ {a.u_min}\n\n" + report_charts(rows, mono)
        (a.out / "kappa1_charts.md").write_text(md)
        print(md)
        return 0
    if a.kappa:
        data, lny, base = load(a.frames, a.u_min)
        tr, _, _ = stars(data, lny, base, NAMES, "train", None, 400_000, np.random.default_rng(0))
        c = {"I0": round2(float(np.exp(np.median(tr["Ibar"])))), "X0": 0.0, "Q0": round2(float(np.exp(np.median(tr["Qbar"]))))}
        slow = None
        if a.u_min > 0.2 + 1e-9:
            d2, l2, b2 = load(a.frames, 0.2)
            slow, _, _ = stars(d2, l2, b2 & (d2.u[None, None, :] < a.u_min - 1e-9), NAMES, "test", None, 0,
                               np.random.default_rng(0))
        rows = kappa_scan(data, lny, base, c, a.families, slow)
        (a.out / "kappa_forms.json").write_text(json.dumps({"frames": a.frames, "u_min": a.u_min, "centring": c, "rows": rows}, indent=1))
        md = (f"# κ forms for W/M(Ī, χ, Q̄): `{Path(a.frames).name}`, u ≥ {a.u_min}; L = ln(Ī/{c['I0']:g}), X = χ², "
              f"Q = ln(Q̄/{c['Q0']:g})\n\n" + report_kappa(rows))
        (a.out / "kappa_forms.md").write_text(md)
        print(md)
        return 0
    res = run(a.frames, a.u_min, a.deg, a.kmax, a.families, a.tol)
    (a.out / "closed_form_quad.json").write_text(json.dumps(res, indent=1))
    md = report(res)
    (a.out / "closed_form_quad.md").write_text(md)
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
