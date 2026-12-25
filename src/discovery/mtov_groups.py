"""Errors of the QURs by the maximum mass of the EOS (PHASE7 §31).

The catalogues up to §25 rest on EOSs with M_TOV >= 2.2 Msun; J0740+6620 allows 2.0. For every relation of the old and the
new catalogue four predictions are scored on the test EOSs, split by M_TOV (and on every other family of the file):

    old best / new best       full polynomial of the engine's degree, fitted on the train EOSs with M_TOV >= --old-min / on all
    old formula / new formula the short formulas of the catalogues --old / --new, with their stored coefficients

Per group: robust scatter about the bias, bias, 99th percentile of |error| (relative errors of the dependent), and the share
of the stars inside the range of inputs the old fit was made on (`inside`).

    python -m src.discovery.mtov_groups --frames F.h5 --old OLD/short_formulas.json [--new NEW/short_formulas.json]
        [--family pqcd] [--edges 2.0 2.2 2.3] [--workers 12] --out DIR
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

import src.discovery.formulas as F1
from src.discovery.baseline import Polynomial
from src.discovery.engine import DEG
from src.discovery.quad_scan import load
from src.discovery.short_formulas import predict_log

_CTX = {}


def groups(ids, mtov, family, edges):
    """{label: EOS mask}: the family's M_TOV windows, each of its sub-families (tags FAMILY_x), every other family.

    edges a, b, c -> all, a-b, b-c, a-c, >= c."""
    tag = np.array([str(i).rsplit("_", 1)[0] for i in ids])
    fam = np.array([t == family or t.startswith(family + "_") for t in tag])
    a, b, c = edges
    f = lambda x: f"{x:g}"                                                       # noqa: E731
    out = {"all": fam, f"{f(a)}-{f(b)}": fam & (mtov < b), f"{f(b)}-{f(c)}": fam & (mtov >= b) & (mtov < c),
           f"{f(a)}-{f(c)}": fam & (mtov < c), f">={f(c)}": fam & (mtov >= c)}
    for t in sorted(set(tag[fam])):
        out[t] = tag == t
    for t in sorted(set(tag[~fam])):
        out[t] = tag == t
    return out


def _rows(names, eos, max_rows=0, seed=0):
    """Logs of the stars of the EOSs in the mask `eos`, and the EOS of each star."""
    M = _CTX["base"].copy()
    for n in names:
        M &= np.isfinite(_CTX["lny"][n])
    idx = np.flatnonzero(eos)
    k, ix, iu = np.nonzero(M[idx])
    if max_rows and len(k) > max_rows:
        s = np.sort(np.random.default_rng(seed).choice(len(k), max_rows, replace=False))
        k, ix, iu = k[s], ix[s], iu[s]
    return {n: _CTX["lny"][n][idx[k], ix, iu] for n in names}, idx[k]


def one(task):
    dep, ins, old, new, opt = task
    names = (dep,) + tuple(ins)
    split, mtov, G = _CTX["split"], _CTX["mtov"], _CTX["groups"]
    X = lambda d: np.column_stack([d[n] for n in ins])                            # noqa: E731
    pred, rng = {}, None
    for name, m in (("old best", G["all"] & (split == "train") & (mtov >= opt["old_min"])), ("new best", G["all"] & (split == "train"))):
        tr, _ = _rows(names, m, opt["max_train"])
        P = Polynomial(DEG[len(ins)][0]).fit(X(tr), tr[dep])
        pred[name] = lambda d, P=P: P.predict(X(d))
        rng = rng or {n: (tr[n].min(), tr[n].max()) for n in ins}
    if old:
        pred["old formula"] = lambda d: predict_log(old, d)
    if new:
        pred["new formula"] = lambda d: predict_log(new, d)
    out = {"dep": dep, "inputs": list(ins), "terms": {"old": old and old["n_terms"], "new": new and new["n_terms"]}, "groups": {}}
    for g, m in G.items():
        te, eos = _rows(names, m & (split == "test"))
        if len(eos) < 100:
            continue
        inside = np.all([(te[n] >= rng[n][0]) & (te[n] <= rng[n][1]) for n in ins], axis=0)
        out["groups"][g] = {"n": int(len(eos)), "n_eos": int(len(np.unique(eos))), "inside": float(inside.mean()),
                            **{k: F1.errs(te[dep], p(te)) for k, p in pred.items()}}
    return out


def relations(old, new, family):
    """Union of the two catalogues' relations of one family: [(dep, inputs, old formula or None, new formula or None)]."""
    key = lambda f: (f["dep"], tuple(sorted(f["inputs"])))                        # noqa: E731
    o, n = ({key(f): f for f in c if f and f["family"] == family} for c in (old, new))
    return [(k[0], tuple((o.get(k) or n[k])["inputs"]), o.get(k), n.get(k)) for k in sorted(set(o) | set(n), key=lambda k: (len(k[1]), k))]


def render(rows, meta) -> str:
    S = F1.SYMBOL
    G = [g for g in rows[0]["groups"]]
    pc = lambda e: f"{100 * e['robust']:.3g} ({100 * e['bias']:+.2g})"            # noqa: E731
    L = [f"# QUR errors by the maximum mass of the EOS ({meta['date']})", "",
         f"`{meta['frames']}`; robust scatter about the bias (bias) in %, test EOSs. Old: fitted on M_TOV ≥ {meta['old_min']} M☉; new: on all "
         f"M_TOV ≥ {meta['edges'][0]} M☉. Best: full polynomial; formula: the short formula of the catalogue.", ""]
    for kind in ("old best", "new best", "old formula", "new formula"):
        R = [r for r in rows if kind in r["groups"]["all"]]
        if not R:
            continue
        L += [f"## {kind}", "", "| relation | " + " | ".join(G) + " |", "|---" * (len(G) + 1) + "|"]
        L += [f"| {S[r['dep']]}({', '.join(S[n] for n in r['inputs'])}) | " + " | ".join(pc(r["groups"][g][kind]) if g in r["groups"] else "—" for g in G) + " |" for r in R]
        L.append("")
    return "\n".join(L)


def setup(frames, u_min, family, edges):
    """Load the frames into _CTX (inherited by the forked workers)."""
    from src.discovery.shape_relations import add_circ_logs
    data, lny, base = load(frames, u_min)
    add_circ_logs(lny, data)
    mtov = data.eos_features[:, data.feature_names.index("M_TOV")].astype(float)
    split = np.empty(len(mtov), dtype="U5")
    for s in ("train", "val", "test"):
        split[data.indices(s)] = s
    _CTX.update(lny=lny, base=base, mtov=mtov, split=split, groups=groups(data.eos_ids, mtov, family, edges))
    return data


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frames", required=True)
    ap.add_argument("--old", type=Path, required=True)
    ap.add_argument("--new", type=Path)
    ap.add_argument("--family", default="pqcd")
    ap.add_argument("--edges", type=float, nargs=3, default=(2.0, 2.2, 2.3))
    ap.add_argument("--old-min", type=float, default=2.199, help="M_TOV cut of the old catalogue (its RNS values start at 2.199)")
    ap.add_argument("--u-min", type=float, default=0.45)
    ap.add_argument("--max-train", type=int, default=200_000)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    setup(a.frames, a.u_min, a.family, a.edges)
    cat = [json.loads(p.read_text())["formulas"] if p else [] for p in (a.old, a.new)]
    tasks = [r + ({"old_min": a.old_min, "max_train": a.max_train},) for r in relations(*cat, a.family)]
    t0 = time.time()
    if a.workers > 1:
        import multiprocessing as mp
        with mp.get_context("fork").Pool(a.workers) as pool:
            rows = list(pool.imap(one, tasks, chunksize=1))
    else:
        rows = [one(t) for t in tasks]
    meta = {"frames": a.frames, "old": str(a.old), "new": str(a.new), "edges": list(a.edges), "old_min": a.old_min, "u_min": a.u_min,
            "date": time.strftime("%Y-%m-%d")}
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "mtov_groups.json").write_text(json.dumps({"meta": meta, "relations": rows}, indent=1))
    (a.out / "mtov_groups.md").write_text(render(rows, meta))
    print(f"{len(rows)} relations in {time.time() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
