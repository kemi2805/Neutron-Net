"""Compact closed forms of the shape relations (PHASE7 §20.9), network-free.

Relations (§20.5, §20.7): R_p/R_e(C, Ibar, T/W) and R_p/R_e(C, Ibar, chi, W/M) for the proper axis ratio,
r_p/r_e(C, Ibar, chi) for the coordinate one. Each is written through its flattening, which vanishes without
rotation, so the static limit is built in:

    1 - ratio = s * P(v),    P a polynomial in plain variables v, least squares on the ratio itself

    proper, T/W:      s = t = T/W,                              v = (C, L, t),      L = ln(Ibar / 10)
    coordinate, chi:  s = sigma = chi^2 / (Ibar^2 C^3),         v = (C, L, X),      X = chi^2
    proper, 4 inputs: s = t,                                    v = (C, L, t, X)    (W/M = X / (2 Ibar t))

and, for comparison, the same with ln(ratio) = P(v) (no static limit). For every form: all monomials up to
degree d (d = 2 ... DEG), and forward stepwise selections of k terms from the degree-DEG pool. One fit on the
train EOSs of every family; scored on the test EOSs, all and by family. Coefficients are saved.

    python -m src.discovery.shape_closed_forms --frames FRAMES.h5 --aux AUX.h5 [--u-min 0.45] [--c-min 0.088] --out DIR
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from src.discovery.baseline import lstsq
from src.discovery.closed_form_quad import forward_select
from src.discovery.quad_scan import load, robust, stars
from src.discovery.shape_relations import add_coordinate_logs

I0 = 10.0
FORMS = {   # name: (ratio, observables needed, variables, prefactor)
    "proper_TW": ("Rp_Re", ("C", "Ibar", "TW"), ("C", "L", "t"), "t"),
    "coord_chi": ("rr", ("C", "Ibar", "chi"), ("C", "L", "X"), "sigma"),
    "proper_4": ("Rp_Re", ("C", "Ibar", "TW", "chi"), ("C", "L", "t", "X"), "t"),
}


def plain(v):
    """Plain variables of a set of stars (dict of logs)."""
    out = {"C": np.exp(v["C"]), "L": v["Ibar"] - np.log(I0)}
    if "TW" in v:
        out["t"] = np.exp(v["TW"])
    if "chi" in v:
        out["X"] = np.exp(2 * v["chi"])
        out["sigma"] = np.exp(2 * v["chi"] - 2 * v["Ibar"] - 3 * v["C"])
    return out


def monomials(k, deg):
    return [e for d in range(deg + 1) for e in itertools.product(range(d + 1), repeat=k) if sum(e) == d]


def design(V, terms):
    return np.column_stack([np.prod([V[:, j] ** p for j, p in enumerate(e)], axis=0) for e in terms])


def term_label(e, names):
    s = " ".join(f"{n}^{p}" if p > 1 else n for n, p in zip(names, e) if p)
    return s or "1"


def predict(kind, P, s):
    """The ratio from the polynomial's value P: 'flat' 1 - s P, 'log' exp(P)."""
    return 1.0 - s * P if kind == "flat" else np.exp(P)


def metrics(pred, true, fam=None):
    r = pred / true - 1.0
    a = np.abs(r)
    out = {"n": int(len(r)), "robust": robust(r), "bias": float(np.median(r)), "p99": float(np.quantile(a, 0.99)),
           "max": float(a.max()), "flat_robust": robust((pred - true) / (1 - true))}
    if fam is not None:
        out["families"] = {f: {"robust": robust(r[fam == f] - np.median(r[fam == f])), "bias": float(np.median(r[fam == f])),
                               "max": float(a[fam == f].max())} for f in np.unique(fam)}
    return out


def family_of(ids):
    return np.array([s.rsplit("_", 1)[0] if "_" in s else "" for s in ids])


def run(frames, aux, u_min=0.45, c_min=None, deg=6, ks=(8, 12, 16, 20, 30), max_train=400_000, seed=0):
    data, lny, base = load(frames, u_min)
    if aux:
        add_coordinate_logs(lny, data, aux)
    if c_min:
        with np.errstate(invalid="ignore"):
            base = base & (lny["C"] >= np.log(c_min))
    rng = np.random.default_rng(seed)
    res = {"frames": str(frames), "aux": aux, "u_min": u_min, "c_min": c_min, "I0": I0, "forms": {}}
    for name, (ratio, obs, var, pre) in FORMS.items():
        if ratio not in lny:
            continue
        names = (ratio,) + obs
        tr, _, _ = stars(data, lny, base, names, "train", None, max_train, rng)
        te, eos, _ = stars(data, lny, base, names, "test", None, 0, rng)
        fam = family_of([str(data.eos_ids[i]) for i in eos])
        ptr, pte = plain(tr), plain(te)
        Vtr, Vte = (np.column_stack([p[n] for n in var]) for p in (ptr, pte))
        ytr, yte = np.exp(tr[ratio]), np.exp(te[ratio])
        out = {"ratio": ratio, "variables": list(var), "prefactor": pre, "n_train": int(len(ytr)),
               "range": {n: [float(pte[n].min()), float(pte[n].max())] for n in var + (pre,)}, "fits": []}
        d_max = deg if len(var) == 3 else min(deg, 5)
        for kind in ("flat", "log"):
            w = ptr[pre] if kind == "flat" else None

            def fit(terms, tag):
                A = design(Vtr, terms)
                coef = lstsq(A * w[:, None], 1 - ytr) if kind == "flat" else lstsq(A, np.log(ytr))
                m = metrics(predict(kind, design(Vte, terms) @ coef, pte[pre]), yte, fam)
                m["train_robust"] = robust(predict(kind, A @ coef, ptr[pre]) / ytr - 1)
                out["fits"].append({"kind": kind, "tag": tag, "n_terms": len(terms),
                                    "terms": [term_label(e, var) for e in terms], "exponents": [list(e) for e in terms],
                                    "coef": [float(c) for c in coef], **m})
                print(f"{name:10s} {kind:4s} {tag:12s} {len(terms):4d} terms  robust {100 * m['robust']:.4f} %  "
                      f"p99 {100 * m['p99']:.3f}  max {100 * m['max']:.3f}", flush=True)
            for d in range(2, d_max + 1):
                fit(monomials(len(var), d), f"degree {d}")
            pool = monomials(len(var), d_max)
            A = design(Vtr, pool)
            order = forward_select(A * w[:, None], 1 - ytr, max(ks)) if kind == "flat" else forward_select(A, np.log(ytr), max(ks))
            for k in ks:
                if k <= len(order):
                    fit([pool[j] for j in order[:k]], f"select {k}")
        res["forms"][name] = out
    return res


def report(res) -> str:
    L = [f"# Closed forms of the shape relations: `{Path(res['frames']).name}`, u ≥ {res['u_min']}"
         + (f", C ≥ {res['c_min']}" if res["c_min"] else ""), "",
         "flat: 1 − ratio = s·P(v); log: ln ratio = P(v). L = ln(Ī/10), t = T/W, X = χ², σ = χ²/(Ī²C³). "
         "Relative error of the ratio on the test EOSs, %; per family: robust σ about the bias (bias).", ""]
    for name, f in res["forms"].items():
        fams = sorted(f["fits"][0]["families"])
        L += [f"## {name}: {f['ratio']}, v = ({', '.join(f['variables'])}), s = {f['prefactor']}", "",
              "| form | terms | train robust | robust | P99 | max | of the flattening | " + " | ".join(fams) + " |",
              "|---" * (7 + len(fams)) + "|"]
        for r in f["fits"]:
            L.append(f"| {r['kind']}, {r['tag']} | {r['n_terms']} | {100 * r['train_robust']:.4f} | **{100 * r['robust']:.4f}** | "
                     f"{100 * r['p99']:.3f} | {100 * r['max']:.2f} | {100 * r['flat_robust']:.3f} | "
                     + " | ".join(f"{100 * r['families'][x]['robust']:.4f} ({100 * r['families'][x]['bias']:+.4f})" for x in fams) + " |")
        L.append("")
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frames", required=True)
    ap.add_argument("--aux", default=None)
    ap.add_argument("--u-min", type=float, default=0.45)
    ap.add_argument("--c-min", type=float, default=None)
    ap.add_argument("--deg", type=int, default=6)
    ap.add_argument("--k", type=int, nargs="+", default=[8, 12, 16, 20, 30])
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    res = run(a.frames, a.aux, a.u_min, a.c_min, a.deg, tuple(a.k))
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "shape_closed_forms.json").write_text(json.dumps(res, indent=1))
    md = report(res)
    (a.out / "shape_closed_forms.md").write_text(md)
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
