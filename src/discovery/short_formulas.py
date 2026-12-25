"""Short formulas for the family QURs (PHASE7 §24.1; catalog QURS.md, v2).

The v1 formulas (formulas.py) took the fewest monomials of ln-variables within 1.2x of the full polynomial: median
20-25 terms. Here every input may enter as a logarithm or linearly, and the dependent as ln y or y:

    input chart:      l = ln(x / x0)      or   d = x / x0 - 1
    dependent chart:  ln y = P(...)       or   y = y0 (1 + P(...))

For each of the 2^(k+1) chart choices the monomials of total degree <= D are ordered by exact forward stepwise least
squares, and the formula is the chart and the fewest terms (at most --kmax, 15) whose test scatter is within --tol
(2x) of the best fit of the relation (the engine's). If no chart reaches that within --kmax terms, the most accurate
formula with --kmax terms is kept and marked. The accuracy against the number of terms (the best chart at each
count) is stored for the plots.

    python -m src.discovery.short_formulas --frames THREE_FAMILY.h5 --v1 DIR/formulas.json [--kmax 15] [--tol 2] \
        [--workers 8] --out DIR
    python -m src.discovery.short_formulas --render DIR --md QURS.md
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import time
from pathlib import Path

import numpy as np

import src.discovery.formulas as F1
from src.discovery.baseline import exponents, lstsq
from src.discovery.closed_form_quad import forward_select
from src.discovery.quad_scan import load

DEG = {2: 8, 3: 6, 4: 5}


def chart_values(logv, x0, chart):
    return logv - np.log(x0) if chart == "log" else np.exp(logv) / x0 - 1.0


def predict_log(f, logx: dict):
    """ln y of a short formula at the stars given by the logs of its inputs."""
    V = np.column_stack([chart_values(logx[n], f["x0"][n], c) for n, c in zip(f["inputs"], f["charts"])])
    P = F1.design(V, [tuple(t) for t in f["terms"]]) @ np.asarray(f["coef"])
    if f["dep_chart"] == "log":
        return P
    return np.log(f["y0"]) + np.log1p(np.clip(P, -0.999999, None))


def fit_short(task):
    v1, opt = task
    fam, dep, ins = v1["family"], v1["dep"], tuple(v1["inputs"])
    names = (dep,) + ins
    tr, eos_tr = F1.stars(names, "train", fam, opt["max_train"])
    te, eos_te = F1.stars(names, "test", fam)
    if len(eos_tr) < 1000 or len(eos_te) < 100:
        return None
    best = v1["engine_robust"]
    x0 = {n: F1.round_centre(tr[n]) for n in ins}
    y0 = F1.round_centre(tr[dep])
    pool = exponents(len(ins), DEG[len(ins)])
    kmax = min(opt["kmax"], len(pool))
    pareto = [np.inf] * kmax
    cands = []
    for charts in itertools.product(("log", "lin"), repeat=len(ins)):
        Vtr = np.column_stack([chart_values(tr[n], x0[n], c) for n, c in zip(ins, charts)])
        Vte = np.column_stack([chart_values(te[n], x0[n], c) for n, c in zip(ins, charts)])
        Ptr, Pte = F1.design(Vtr, pool), F1.design(Vte, pool)
        for dc in ("log", "lin"):
            ytr = tr[dep] if dc == "log" else np.exp(tr[dep]) / y0 - 1.0
            order = forward_select(Ptr, ytr, kmax)
            for k in range(1, len(order) + 1):
                cols = order[:k]
                c = lstsq(Ptr[:, cols], ytr)
                P = Pte[:, cols] @ c
                pl = P if dc == "log" else np.log(y0) + np.log1p(np.clip(P, -0.999999, None))
                e = F1.errs(te[dep], pl)
                pareto[k - 1] = min(pareto[k - 1], e["robust"])
                cands.append((k, e["robust"], charts, dc, [pool[j] for j in cols], c, e))
    ok = [x for x in cands if x[1] <= opt["tol"] * best]
    reached = bool(ok)
    k, rob, charts, dc, terms, c, e = (min(ok, key=lambda x: (x[0], x[1])) if ok else
                                       min([x for x in cands if x[0] == kmax] or cands, key=lambda x: x[1]))
    f = {"family": fam, "dep": dep, "inputs": list(ins), "charts": list(charts), "dep_chart": dc, "x0": x0, "y0": y0,
         "n_terms": k, "terms": [list(t) for t in terms], "coef": [float(v) for v in c], "test": e, "best": best,
         "within_tol": reached, "tol": opt["tol"], "pareto": [float(p) for p in pareto], "v1_terms": v1["n_terms"],
         "v1_robust": v1["test"]["robust"], "range": v1["range"], "n_test_eos": v1["n_test_eos"], "other": {},
         "shown_inputs": [n for j, n in enumerate(ins) if any(t[j] for t in terms)]}
    lo = {n: np.log(v1["range"][n][0]) for n in ins}
    hi = {n: np.log(v1["range"][n][1]) for n in ins}
    for g in opt["families"]:
        if g == fam:
            continue
        tg, _ = F1.stars(names, "test", g)
        if len(tg[dep]) < 100:
            continue
        inside = np.all([(tg[n] >= lo[n]) & (tg[n] <= hi[n]) for n in ins], axis=0)
        if inside.sum() < 100:
            continue
        f["other"][g] = {"inside": float(inside.mean()),
                         **F1.errs(tg[dep][inside], predict_log(f, {n: tg[n][inside] for n in ins}))}
    tags = [F1.FAMILY.get(fam, fam)]
    for g, s in f["other"].items():
        if s["robust"] <= 2 * e["robust"] and abs(s["bias"]) <= 2 * e["robust"]:
            tags.append(F1.FAMILY.get(g, g))
    f["tags"] = tags
    return f


def _run(task):
    return fit_short(task)


# ---------------------------------------------------------------------------------------------------------------

def var_text(n, chart):
    s = F1.SYMBOL[n]
    return f"ℓ_{s}" if chart == "log" else f"δ_{s}"


def term_text(t, f):
    parts = [var_text(n, c) + (f"^{p}" if p > 1 else "") for p, n, c in zip(t, f["inputs"], f["charts"]) if p]
    return "·".join(parts) or "1"


def formula_line(f):
    dep = F1.SYMBOL[f["dep"]]
    lhs = f"ln {dep}" if f["dep_chart"] == "log" else f"{dep} / {f['y0']:g} − 1"
    body = []
    for t, a in zip(f["terms"], f["coef"]):
        tt = term_text(t, f)
        body.append(f"{a:+.6g}" + ("" if tt == "1" else f" {tt}"))
    return lhs + " = " + " ".join(body).lstrip("+")


def defs(f):
    out = []
    for n, c in zip(f["inputs"], f["charts"]):
        if n not in f["shown_inputs"]:
            continue
        s = F1.SYMBOL[n]
        out.append(f"ℓ_{s} = ln({s}/{f['x0'][n]:g})" if c == "log" else f"δ_{s} = {s}/{f['x0'][n]:g} − 1")
    return ", ".join(out)


CANON_CHANNELS = ["M_over_MTOV", "R_e_over_RTOV", "Rp_over_Re", "chi", "eta", "I_bar", "Omega_over_OmegaK", "T_W",
                  "M0_over_M", "Q_bar", "Rp_circ_over_Re"]


def same_span(a, b):
    """Two input sets carry the same information when their log-exponent vectors span the same space (e.g. any three
    of C, sigma, chi, Ibar, since sigma = chi^2 / (Ibar^2 C^3))."""
    from src.discovery.engine import exponent_row
    A = np.array([exponent_row(n, CANON_CHANNELS) for n in a])
    B = np.array([exponent_row(n, CANON_CHANNELS) for n in b])
    r = np.linalg.matrix_rank
    return r(A) == r(B) == r(np.vstack([A, B]))


def merge_equivalent(formulas):
    """One formula per (family, dependent, input information): the most accurate; the other input sets in "equivalent"."""
    groups = []                                   # (family, dep, inputs) up to equivalent input sets
    for f in formulas:
        if not f:
            continue
        for g in groups:
            h = g[0]
            if h["family"] == f["family"] and h["dep"] == f["dep"] and same_span(h["shown_inputs"], f["shown_inputs"]):
                g.append(f)
                break
        else:
            groups.append([f])
    F = []
    for g in groups:
        best = min(g, key=lambda f: f["test"]["robust"])
        best["equivalent"] = sorted({tuple(f["shown_inputs"]) for f in g if tuple(f["shown_inputs"]) != tuple(best["shown_inputs"])})
        best["best"] = min(f["best"] for f in g)
        F.append(best)
    return F


def relation_text(f):
    return f"{F1.SYMBOL[f['dep']]}({', '.join(F1.SYMBOL[n] for n in f['shown_inputs'])})"


def formula_block(f):
    pct = F1.pct
    rng = ", ".join(f"{f['range'][n][0]:.4g} ≤ {F1.SYMBOL[n]} ≤ {f['range'][n][1]:.4g}" for n in f["shown_inputs"])
    eq = ("; same relation as " + ", ".join(f"({', '.join(F1.SYMBOL[n] for n in e)})" for e in f["equivalent"])) \
        if f.get("equivalent") else ""
    return [f"**{f['id']}** {relation_text(f)} [{', '.join(f['tags'])}]: robust {pct(f['test']['robust'])} %, "
            f"max {pct(f['test']['max'], '.2f')} %; {defs(f)}; valid for {rng}{eq}.", "", "    " + formula_line(f), ""]


MTOV_COLS = (("2-2.3", "M_TOV 2.0–2.3"), (">=2.3", "M_TOV ≥ 2.3"))


def render(formulas, meta, title="QURs per EOS family (short formulas)", note="", groups=None, old=None) -> str:
    """groups: relations of mtov_groups.json (adds the errors by M_TOV to the pQCD table); old: formulas of the catalogue
    for M_TOV >= 2.2 Msun, whose relations missing here are listed as holding for that family only."""
    pct = F1.pct
    fam_order = {"pqcd": 0, "eos106": 1}
    key = lambda f: (f["dep"], tuple(sorted(f["inputs"])))                       # noqa: E731
    by_mtov = {key(r): r["groups"] for r in groups or []}
    F = merge_equivalent(formulas)
    F.sort(key=lambda f: (fam_order.get(f["family"], 9), len(f["shown_inputs"]), f["test"]["robust"]))
    L = [f"# {title}", "", *( [note, ""] if note else [] ),
         f"Generated by `src/discovery/short_formulas.py`, {meta['date']} (PHASE7 §24). The long, more accurate "
         "formulas of v1 are in git tag `qur-catalog-v1`.", "",
         f"**Which relations.** In one EOS family: scatter below 1 % and at least 3× tighter than every relation among "
         f"a subset of its members (PHASE7 §24). A QUR only has to hold in one family; the tags list every family where "
         f"the same formula holds (scatter about the bias and the bias within 2× of its own scatter), and the offset in "
         f"the other family is always given.", "",
         f"**The formulas.** Each input enters as ℓ_x = ln(x/x₀) or δ_x = x/x₀ − 1, the dependent as ln y or y/y₀ − 1, "
         f"whichever gives the shortest formula; the fewest terms (at most {meta['kmax']}) whose scatter is within "
         f"{meta['tol']:g}× of the best fit of the relation. Where no formula of {meta['kmax']} terms gets there, the "
         f"entry says so. G = c = 1.", "",
         f"**Families.** pQCD: {meta.get('pqcd_text', 'pqcd_v1 and pqcd_v2')} (our sampler, pQCD imposed); EOS/106: piecewise c_s² (Musolino et al.). "
         "Stable, uniformly rotating stars with u ≥ 0.45, RNS 151 × 301; fitted on train EOSs, accuracy on test EOSs "
         "(relative error of y: robust σ, 99th percentile, maximum).", "",
         "**Observables.** " + "; ".join(f"{k}: {v}" for k, v in F1.MEANING.items()) + ".", ""]
    for fam in sorted({f["family"] for f in F}, key=lambda x: fam_order.get(x, 9)):
        G = [f for f in F if f["family"] == fam]
        n_ok = sum(f["within_tol"] for f in G)
        terms = np.array([f["n_terms"] for f in G])
        cols = MTOV_COLS if fam == "pqcd" and by_mtov else ()
        L += [f"## {F1.FAMILY.get(fam, fam)}: {len(G)} QURs", "",
              f"{n_ok} of {len(G)} within {meta['tol']:g}× of their best fit; median {np.median(terms):.0f} terms "
              f"(v1: {np.median([f['v1_terms'] for f in G]):.0f})."
              + (" Errors by the maximum mass of the EOS (M☉): offset (scatter) of the same formula." if cols else ""), "",
              "| id | relation | tags | terms | robust | P99 | max | best fit | v1 (terms, robust) | other family: offset (scatter) |"
              + "".join(f" {c[1]} |" for c in cols), "|---" * (10 + len(cols)) + "|"]
        for i, f in enumerate(G):
            f["id"] = f"{'P' if fam == 'pqcd' else 'G'}{i + 1:03d}"
            oth = "; ".join(f"{F1.FAMILY.get(g, g)} {pct(s['bias'], '+.3f')} ({pct(s['robust'])})"
                            for g, s in f["other"].items()) or "—"
            flag = "" if f["within_tol"] else " ⚠"
            e = [by_mtov[key(f)][g]["new formula"] for g, _ in cols]
            L.append(f"| {f['id']} | {relation_text(f)} | "
                     f"{', '.join(f['tags'])} | {f['n_terms']}{flag} | {pct(f['test']['robust'])} | {pct(f['test']['p99'])} | "
                     f"{pct(f['test']['max'], '.2f')} | {pct(f['best'])} | {f['v1_terms']}, {pct(f['v1_robust'])} | {oth} |"
                     + "".join(f" {pct(x['bias'], '+.3f')} ({pct(x['robust'])}) |" for x in e))
        L += ["", "⚠: no formula of at most " + f"{meta['kmax']} terms within {meta['tol']:g}× of the best fit; the most accurate "
              f"{meta['kmax']}-term one is given.", ""]
        for f in G:
            L += formula_block(f)
        if fam == "pqcd" and old:
            have = {key(f) for f in formulas if f and f["family"] == fam}
            O = sorted(merge_equivalent([f for f in old if f and f["family"] == fam and key(f) not in have]),
                       key=lambda f: (len(f["shown_inputs"]), f["test"]["robust"]))
            L += [f"### Only for EOSs with M_TOV ≥ 2.2 M☉: {len(O)} QURs", "",
                  "Below 1 % (best fit) for EOSs with M_TOV ≥ 2.2 M☉, slightly above it once EOSs down to 2.0 M☉ are included. The formulas "
                  "are fitted on M_TOV ≥ 2.2 M☉; the last column is their offset (scatter) for EOSs with M_TOV = 2.0–2.2 M☉.", "",
                  "| id | relation | tags | terms | robust | P99 | max | best fit | M_TOV 2.0–2.2 |", "|---" * 9 + "|"]
            for i, f in enumerate(O):
                f["id"], f["tags"] = f"H{i + 1:03d}", ["pQCD, M_TOV ≥ 2.2 M☉"] + [t for t in f["tags"] if t != F1.FAMILY.get(fam)]
                x = by_mtov[key(f)]["2-2.2"]["old formula"]
                L.append(f"| {f['id']} | {relation_text(f)} | {', '.join(f['tags'])} | {f['n_terms']} | {pct(f['test']['robust'])} | "
                         f"{pct(f['test']['p99'])} | {pct(f['test']['max'], '.2f')} | {pct(f['best'])} | {pct(x['bias'], '+.3f')} ({pct(x['robust'])}) |")
            L.append("")
            for f in O:
                L += formula_block(f)
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------------------------------------------------------

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frames")
    ap.add_argument("--v1", type=Path, help="formulas.json of formulas.py (the selection and the best fits)")
    ap.add_argument("--u-min", type=float, default=0.45)
    ap.add_argument("--kmax", type=int, default=15)
    ap.add_argument("--tol", type=float, default=2.0)
    ap.add_argument("--max-train", type=int, default=150_000)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--render", type=Path)
    ap.add_argument("--title", default="QURs per EOS family (short formulas)")
    ap.add_argument("--note", default="")
    ap.add_argument("--pqcd-text", default="", help="description of the pQCD sets in the catalogue's header")
    ap.add_argument("--md", type=Path)
    ap.add_argument("--groups", type=Path, help="with --render: mtov_groups.json, adds the errors by M_TOV")
    ap.add_argument("--old", type=Path, help="with --render: the catalogue for M_TOV >= 2.2 Msun; its relations missing here are listed apart")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args(argv)
    if a.render:
        res = json.loads((a.render / "short_formulas.json").read_text())
        (a.md or a.render / "QURS.md").write_text(
            render(res["formulas"], res["meta"] | ({"pqcd_text": a.pqcd_text} if a.pqcd_text else {}), a.title, a.note,
                   json.loads(a.groups.read_text())["relations"] if a.groups else None,
                   json.loads(a.old.read_text())["formulas"] if a.old else None))
        return 0
    from src.discovery.shape_relations import add_circ_logs
    data, lny, base = load(a.frames, a.u_min)
    add_circ_logs(lny, data)
    F1._CTX.update(data=data, lny=lny, base=base)
    v1 = [f for f in json.loads(a.v1.read_text())["formulas"] if f]
    fams = sorted({f["family"] for f in v1})
    opt = {"kmax": a.kmax, "tol": a.tol, "max_train": a.max_train, "families": fams}
    tasks = [(f, opt) for f in v1]
    print(f"{len(tasks)} relations, workers {a.workers}", flush=True)
    t0 = time.time()
    if a.workers > 1:
        import multiprocessing as mp
        with mp.get_context("fork").Pool(a.workers) as pool:
            out = list(pool.imap(_run, tasks, chunksize=1))
    else:
        out = [fit_short(t) for t in tasks]
    meta = {"frames": a.frames, "v1": str(a.v1), "kmax": a.kmax, "tol": a.tol, "u_min": a.u_min, "deg": DEG,
            "date": time.strftime("%Y-%m-%d"), "seconds": round(time.time() - t0, 1)}
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "short_formulas.json").write_text(json.dumps({"meta": meta, "formulas": out}, indent=1))
    (a.md or a.out / "QURS.md").write_text(render(out, meta))
    print(f"{sum(f is not None for f in out)} formulas in {time.time() - t0:.0f} s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
