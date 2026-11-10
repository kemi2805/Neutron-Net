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

from src.discovery.baseline import exponents, lstsq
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
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    res = run(a.frames, a.u_min, a.deg, a.kmax, a.families, a.tol)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "closed_form_quad.json").write_text(json.dumps(res, indent=1))
    md = report(res)
    (a.out / "closed_form_quad.md").write_text(md)
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
