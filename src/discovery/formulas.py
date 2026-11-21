"""Explicit formulas for the QURs of each EOS family (PHASE7 §24; catalog QURS.md).

A relation counts as a QUR of a family when, in that family, its robust scatter is below --max-scatter (1 %) and it
is at least --min-gain (3x) tighter than every proper subset of its members (otherwise it is a known relation with
an extra member). The relations and their best dependent come from the engine's catalog of that family. A QUR only
has to hold in one family; whether it also holds in the other is reported as a tag and an offset.

Formula: with l_i = ln(x_i / x0_i), x0_i a round number near the median of input i,

    ln y = sum_k a_k  prod_i l_i^{p_ik},

the monomials chosen by exact forward stepwise least squares from all monomials of total degree <= D (D = 8, 6, 5
for 2, 3, 4 inputs), taking the fewest terms whose test scatter is within --tol (1.2x) of the full set's, or within
--floor (1e-5, about RNS's precision) of it in absolute terms, whichever is looser. Fitted on
the family's train EOSs, scored on its test EOSs, and on the other family's test EOSs (inside the fitted range).

    python -m src.discovery.formulas --frames THREE_FAMILY.h5 --catalog pqcd=DIR[,DIR] eos106=DIR[,DIR] \
        [--max-scatter 0.01] [--min-gain 3] [--workers 20] --out DIR
    python -m src.discovery.formulas --render DIR --md QURS.md        # the catalog from the fitted formulas
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import time
from pathlib import Path

import numpy as np

from src.discovery.baseline import exponents, lstsq
from src.discovery.closed_form_quad import forward_select
from src.discovery.quad_scan import load, robust

DEG = {2: 8, 3: 6, 4: 5}
SYMBOL = {"M": "M/M_TOV", "R": "R_e/R_TOV", "Rp_Re": "R_p/R_e", "chi": "χ", "Ibar": "Ī", "TW": "T/W", "M0_M": "M₀/M",
          "C": "C", "Qbar": "Q̄", "Rpc": "R_pc", "sigma": "σ", "MOmega": "MΩ"}
MEANING = {"M/M_TOV": "gravitational mass over the EOS's maximum static mass", "R_e/R_TOV": "circumferential equatorial "
           "radius over that of the maximum-mass static star", "R_p/R_e": "proper polar over proper equatorial radius",
           "χ": "J/M²", "Ī": "I/M³, I = J/Ω", "T/W": "rotational kinetic over gravitational binding energy (RNS)",
           "M₀/M": "baryon over gravitational mass", "C": "M/R_e (circumferential R_e)", "Q̄": "−M₂/(M³χ²), "
           "M₂ the Geroch–Hansen quadrupole", "R_pc": "circumferential-type axis ratio R(μ=1)/R(μ=0)",
           "σ": "Ω²R_e³/M, from mass, radius and spin frequency"}
FAMILY = {"pqcd": "pQCD", "eos106": "EOS/106"}


# ---------------------------------------------------------------------------------------------------------------
# selection from the engine catalogs
# ---------------------------------------------------------------------------------------------------------------

def read_catalog(dirs):
    rel = []
    for d in dirs:
        for line in (Path(d) / "relations.jsonl").read_text().splitlines():
            r = json.loads(line)
            if not r.get("skipped"):
                rel.append(r)
    return rel


def m0(r):
    s = r["levels"][0].get("test")
    return s["robust"] if s else np.inf


def select(rel, max_scatter=1e-2, min_gain=3.0):
    """QURs of one family: below max_scatter and min_gain x tighter than every proper subset (best dependent)."""
    best = {}
    for r in rel:
        k = frozenset(r["subset"])
        if k not in best or m0(r) < m0(best[k]):
            best[k] = r
    out = []
    for k, r in best.items():
        v = m0(r)
        if v >= max_scatter:
            continue
        sub = min([m0(best[frozenset(s)]) for j in range(3, len(k)) for s in itertools.combinations(sorted(k), j)
                   if frozenset(s) in best] + [np.inf])
        if sub / v >= min_gain:
            out.append({"dep": r["dep"], "inputs": r["inputs"], "engine_robust": v, "gain": float(sub / v)})
    return sorted(out, key=lambda q: (len(q["inputs"]), q["engine_robust"]))


# ---------------------------------------------------------------------------------------------------------------
# one formula
# ---------------------------------------------------------------------------------------------------------------

_CTX = {}


def stars(names, split, family, max_rows=0, seed=0):
    data, lny, base = _CTX["data"], _CTX["lny"], _CTX["base"]
    M = base.copy()
    for n in names:
        M &= np.isfinite(lny[n])
    idx = data.indices(split)
    idx = idx[np.array([str(data.eos_ids[i]).startswith(family + "_") for i in idx], bool)]
    k, ix, iu = np.nonzero(M[idx])
    if max_rows and len(k) > max_rows:
        sel = np.sort(np.random.default_rng(seed).choice(len(k), max_rows, replace=False))
        k, ix, iu = k[sel], ix[sel], iu[sel]
    return {n: lny[n][idx[k], ix, iu] for n in names}, idx[k]


def round_centre(v):
    """A round number (two significant figures) near the median of a positive quantity."""
    m = float(np.exp(np.median(v)))
    e = np.floor(np.log10(m)) - 1
    return float(np.round(m / 10 ** e) * 10 ** e)


def design(L, terms):
    return np.column_stack([np.prod([L[:, j] ** p for j, p in enumerate(e)], axis=0) for e in terms])


def errs(y, pred):
    r = np.expm1(pred - y)                                    # relative error of the dependent
    a = np.abs(r)
    return {"robust": robust(r - np.median(r)), "bias": float(np.median(r)), "p99": float(np.quantile(a, 0.99)),
            "max": float(a.max()), "n": int(len(r))}


def fit_formula(task):
    q, family, others, opt = task
    dep, ins = q["dep"], tuple(q["inputs"])
    names = (dep,) + ins
    tr, eos_tr = stars(names, "train", family, opt["max_train"])
    te, eos_te = stars(names, "test", family)
    if len(eos_tr) < 1000 or len(eos_te) < 100:
        return None
    x0 = {n: round_centre(tr[n]) for n in ins}
    Ltr = np.column_stack([tr[n] - np.log(x0[n]) for n in ins])
    Lte = np.column_stack([te[n] - np.log(x0[n]) for n in ins])
    pool = exponents(len(ins), DEG[len(ins)])
    Ptr = design(Ltr, pool)
    full = lstsq(Ptr, tr[dep])
    e_full = errs(te[dep], design(Lte, pool) @ full)
    order = forward_select(Ptr, tr[dep], min(opt["kmax"], len(pool)))
    pick = None
    path = []
    for k in range(1, len(order) + 1):
        terms = [pool[j] for j in order[:k]]
        c = lstsq(design(Ltr, terms), tr[dep])
        e = errs(te[dep], design(Lte, terms) @ c)
        path.append([k, e["robust"], e["p99"]])
        ok_r = e["robust"] <= max(opt["tol"] * e_full["robust"], e_full["robust"] + opt["floor"])
        ok_p = e["p99"] <= max(1.3 * e_full["p99"], e_full["p99"] + 5 * opt["floor"])
        if pick is None and ok_r and ok_p:
            pick = (k, terms, c, e)
    if pick is None:
        k = len(order)
        terms = [pool[j] for j in order]
        c = lstsq(design(Ltr, terms), tr[dep])
        pick = (k, terms, c, errs(te[dep], design(Lte, terms) @ c))
    k, terms, c, e = pick
    lo = {n: float(np.exp(tr[n].min())) for n in names}
    hi = {n: float(np.exp(tr[n].max())) for n in names}
    out = {"family": family, "dep": dep, "inputs": list(ins), "x0": x0, "degree": DEG[len(ins)], "pool": len(pool),
           "n_terms": k, "terms": [list(t) for t in terms], "coef": [float(v) for v in c], "test": e,
           "full": e_full, "train_robust": errs(tr[dep], design(Ltr, terms) @ c)["robust"], "path": path,
           "range": {n: [lo[n], hi[n]] for n in names}, "n_train_eos": int(len(np.unique(eos_tr))),
           "n_test_eos": int(len(np.unique(eos_te))), "engine_robust": q["engine_robust"], "gain": q["gain"],
           "other": {}}
    for g in others:                                          # the same formula on the other family, inside the range
        tg, eos_g = stars(names, "test", g)
        if len(eos_g) < 100:
            continue
        inside = np.all([(tg[n] >= np.log(lo[n])) & (tg[n] <= np.log(hi[n])) for n in ins], axis=0)
        if inside.sum() < 100:
            out["other"][g] = {"inside": float(inside.mean())}
            continue
        Lg = np.column_stack([tg[n][inside] - np.log(x0[n]) for n in ins])
        out["other"][g] = {"inside": float(inside.mean()), **errs(tg[dep][inside], design(Lg, terms) @ c)}
    own = e["robust"]
    tags = [FAMILY.get(family, family)]
    for g, s in out["other"].items():
        if "robust" in s and s["robust"] <= 2 * own and abs(s["bias"]) <= 2 * own:
            tags.append(FAMILY.get(g, g))
    out["tags"] = tags
    return out


def _run(task):
    return fit_formula(task)


# ---------------------------------------------------------------------------------------------------------------
# rendering
# ---------------------------------------------------------------------------------------------------------------

def term_text(e, ins):
    parts = []
    for p, n in zip(e, ins):
        if p:
            parts.append(f"ℓ_{SYMBOL[n]}" + (f"^{p}" if p > 1 else ""))
    return "·".join(parts) or "1"


def pct(v, f=".3f"):
    return "—" if v is None or not np.isfinite(v) else format(100 * v, f)


def reduce_inputs(formulas):
    """Inputs that no selected term uses drop out: such a formula is a relation among fewer members (e.g. three
    relations M0/M(X, Ibar) that are all M0/M(Ibar)). Keep the most accurate of each, note the others."""
    groups = {}
    for f in formulas:
        if not f:
            continue
        used = [n for j, n in enumerate(f["inputs"]) if any(t[j] for t in f["terms"])]
        f["shown_inputs"] = used
        key = (f["family"], f["dep"], tuple(used))
        groups.setdefault(key, []).append(f)
    out = []
    for fs in groups.values():
        fs.sort(key=lambda f: f["test"]["robust"])
        best = fs[0]
        best["also_found_as"] = [f["inputs"] for f in fs if len(f["inputs"]) > len(best["shown_inputs"]) or f is not best]
        out.append(best)
    return out


def render(formulas, meta) -> str:
    fam_order = {"pqcd": 0, "eos106": 1}
    F = sorted(reduce_inputs(formulas), key=lambda f: (fam_order.get(f["family"], 9), len(f["shown_inputs"]),
                                                       f["test"]["robust"]))
    L = ["# QURs per EOS family", "",
         f"Generated by `src/discovery/formulas.py` from the QUR engine's catalogs (PHASE7 §23–24), {meta['date']}.", "",
         "**Which relations are here.** A relation is a QUR of an EOS family when, in that family, its scatter is "
         f"below {100 * meta['max_scatter']:g} % and it is at least {meta['min_gain']:g}× tighter than every relation "
         "among a subset of its members. It only has to hold in that family. The tag lists every family in which "
         "the same formula holds (scatter about the bias and the bias each within 2× of the own scatter); the "
         "offset in the other family is given in every case.", "",
         "**Families.** pQCD: pqcd_v1 and pqcd_v2 together (our sampler, pQCD imposed); EOS/106: the piecewise-c_s² "
         "family of Musolino et al. Uniformly rotating, stable stars with u ≥ 0.45 (moderate spin up to mass "
         "shedding), RNS at 151 × 301. Fitted on the family's train EOSs, accuracy on its test EOSs.", "",
         "**How to read a formula.** ln y = Σ a · Π ℓ^p with ℓ_x = ln(x / x₀) and the x₀ given with each relation; "
         "G = c = 1. The accuracy is the relative error of y: robust σ (1.4826 × median |error|), the 99th percentile "
         "and the maximum.", "",
         "**Observables.** " + "; ".join(f"{k}: {v}" for k, v in MEANING.items()) + ".", "",
         "**Caveats.** Coefficients from 151 × 301 carry RNS's resolution offset (≲ 0.03 % for the axis ratios, "
         "PHASE7 §20.5); the circumferential ratio R_pc exists only in EOS/106 until the pQCD rerun is in. Relations "
         "with M/M_TOV or R_e/R_TOV need the EOS's maximum static mass or its radius. Use inside the stated ranges.", ""]
    for fam in sorted({f["family"] for f in F}, key=lambda x: fam_order.get(x, 9)):
        G = [f for f in F if f["family"] == fam]
        L += [f"## {FAMILY.get(fam, fam)}: {len(G)} QURs", "",
              "| id | relation | tags | terms | robust | P99 | max | best fit (engine) | offset in the other family (scatter about it) |",
              "|---|---|---|---|---|---|---|---|---|"]
        for i, f in enumerate(G):
            f["id"] = f"{'P' if fam == 'pqcd' else 'G'}{i + 1:03d}"
            oth = "; ".join(f"{FAMILY.get(g, g)} {pct(s.get('bias'), '+.3f')} ({pct(s.get('robust'))})"
                            for g, s in f["other"].items() if "robust" in s) or "—"
            L.append(f"| {f['id']} | {SYMBOL[f['dep']]}({', '.join(SYMBOL[n] for n in f['shown_inputs'])}) | "
                     f"{', '.join(f['tags'])} | {f['n_terms']} | {pct(f['test']['robust'])} | {pct(f['test']['p99'])} | "
                     f"{pct(f['test']['max'], '.2f')} | {pct(f['engine_robust'])} | {oth} |")
        L.append("")
        for f in G:
            ins = f["inputs"]
            shown = f["shown_inputs"]
            note = ""
            if f["test"]["robust"] > 1.5 * f["engine_robust"]:
                note = (f" The formula is {f['test']['robust'] / f['engine_robust']:.1f}× less accurate than the best fit "
                        f"({pct(f['engine_robust'])} %): the relation is not compact in these variables.")
            if f.get("also_found_as") and len(shown) < len(ins):
                note += " Found as " + "; ".join(f"{SYMBOL[f['dep']]}({', '.join(SYMBOL[n] for n in a)})"
                                                for a in f["also_found_as"]) + ": the other input drops out."
            L += [f"### {f['id']}: {SYMBOL[f['dep']]}({', '.join(SYMBOL[n] for n in shown)})  [{', '.join(f['tags'])}]", "",
                  "ln " + SYMBOL[f["dep"]] + " = Σ a · term,  " + ", ".join(
                      f"ℓ_{SYMBOL[n]} = ln({SYMBOL[n]} / {f['x0'][n]:g})" for n in shown), "",
                  f"Accuracy ({FAMILY.get(fam, fam)} test EOSs, {f['n_test_eos']}): robust {pct(f['test']['robust'])} %, "
                  f"P99 {pct(f['test']['p99'])} %, max {pct(f['test']['max'], '.2f')} %; {f['n_terms']} of "
                  f"{f['pool']} terms (all {f['pool']}: robust {pct(f['full']['robust'])} %). Valid for " +
                  ", ".join(f"{f['range'][n][0]:.4g} ≤ {SYMBOL[n]} ≤ {f['range'][n][1]:.4g}" for n in shown) + "." + note, "",
                  "| term | a | term | a |", "|---|---|---|---|"]
            rows = list(zip(f["terms"], f["coef"]))
            half = (len(rows) + 1) // 2
            for j in range(half):
                a = rows[j]
                b = rows[j + half] if j + half < len(rows) else None
                L.append(f"| {term_text(a[0], ins)} | {a[1]:+.8e} | " +
                         (f"{term_text(b[0], ins)} | {b[1]:+.8e} |" if b else " | |"))
            L.append("")
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------------------------------------------------------

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frames")
    ap.add_argument("--catalog", nargs="+", default=[], metavar="FAMILY=DIR[,DIR]")
    ap.add_argument("--max-scatter", type=float, default=1e-2)
    ap.add_argument("--min-gain", type=float, default=3.0)
    ap.add_argument("--u-min", type=float, default=0.45)
    ap.add_argument("--kmax", type=int, default=40)
    ap.add_argument("--tol", type=float, default=1.2)
    ap.add_argument("--floor", type=float, default=1e-5)
    ap.add_argument("--max-train", type=int, default=200_000)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--render", type=Path, help="only write the catalog from DIR/formulas.json")
    ap.add_argument("--md", type=Path)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args(argv)
    if a.render:
        res = json.loads((a.render / "formulas.json").read_text())
        (a.md or a.render / "QURS.md").write_text(render(res["formulas"], res["meta"]))
        return 0
    from src.discovery.shape_relations import add_circ_logs
    data, lny, base = load(a.frames, a.u_min)
    add_circ_logs(lny, data)
    _CTX.update(data=data, lny=lny, base=base)
    cats = {c.split("=", 1)[0]: c.split("=", 1)[1].split(",") for c in a.catalog}
    tasks = []
    selected = {}
    for fam, dirs in cats.items():
        sel = select(read_catalog(dirs), a.max_scatter, a.min_gain)
        sel = [q for q in sel if all(n in lny for n in [q["dep"]] + q["inputs"])]
        selected[fam] = len(sel)
        opt = {"max_train": a.max_train, "kmax": a.kmax, "tol": a.tol, "floor": a.floor}
        tasks += [(q, fam, [g for g in cats if g != fam], opt) for q in sel]
    print(f"selected {selected}; {len(tasks)} formulas; workers {a.workers}", flush=True)
    t0 = time.time()
    if a.workers > 1:
        import multiprocessing as mp
        with mp.get_context("fork").Pool(a.workers) as pool:
            formulas = list(pool.imap(_run, tasks, chunksize=1))
    else:
        formulas = [fit_formula(t) for t in tasks]
    meta = {"frames": a.frames, "catalogs": cats, "max_scatter": a.max_scatter, "min_gain": a.min_gain,
            "u_min": a.u_min, "tol": a.tol, "floor": a.floor, "deg": DEG, "selected": selected, "date": time.strftime("%Y-%m-%d"),
            "seconds": round(time.time() - t0, 1)}
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "formulas.json").write_text(json.dumps({"meta": meta, "formulas": formulas}, indent=1))
    (a.md or a.out / "QURS.md").write_text(render(formulas, meta))
    print(f"{sum(f is not None for f in formulas)} formulas in {time.time() - t0:.0f} s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
