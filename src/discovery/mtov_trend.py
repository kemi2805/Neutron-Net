"""Does the error of a QUR drift with the maximum mass of the EOS? (PHASE7 §31)

The fit of mtov_groups ("old best": full polynomial on the train EOSs of the old families, M_TOV >= --old-min) leaves one
median error per EOS. Its slope in M_TOV is measured in every family by itself, on EOSs the fit has not seen: the held-out
EOSs of the old families, all EOSs of the families added later, all of EOS/106. A drift that is real shows the same slope
everywhere, and the line through the old families' held-out EOSs, continued to lower M_TOV, gives the offset of the new ones.
Also: the EOS features that explain the per-EOS error best, and the errors of a fit made for the window a <= M_TOV < c only.

    python -m src.discovery.mtov_trend --frames F.h5 --old OLD/short_formulas.json [--new NEW/short_formulas.json]
        [--workers 12] --out DIR
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

import src.discovery.formulas as F1
import src.discovery.mtov_groups as MG
from src.discovery.baseline import Polynomial
from src.discovery.engine import DEG


def line(x, y):
    """Least-squares y = a + b (x - mean x): slope, its standard error, mean y, mean x, n."""
    n, xm, ym = len(x), x.mean(), y.mean()
    sxx = ((x - xm) ** 2).sum()
    b = ((x - xm) * (y - ym)).sum() / sxx
    r = y - ym - b * (x - xm)
    return {"slope": float(b), "se": float(np.sqrt((r ** 2).sum() / (n - 2) / sxx)), "mean": float(ym), "x": float(xm), "n": int(n)}


def per_eos(err, eos, min_stars=30):
    """Median error of each EOS with at least min_stars stars: (EOS indices, medians)."""
    o = np.argsort(eos, kind="stable")
    k, i = np.unique(eos[o], return_index=True)
    parts = np.split(err[o], i[1:])
    keep = np.array([len(p) >= min_stars for p in parts])
    return k[keep], np.array([np.median(p) for p in parts])[keep]


def one(task):
    dep, ins, opt = task
    C, names = MG._CTX, (dep,) + tuple(ins)
    split, mtov, G, feat = C["split"], C["mtov"], C["groups"], C["features"]
    X = lambda d: np.column_stack([d[n] for n in ins])                            # noqa: E731
    fit = lambda m: (lambda tr: Polynomial(DEG[len(ins)][0]).fit(X(tr), tr[dep]))(MG._rows(names, m & (split == "train"), opt["max_train"])[0])  # noqa: E731
    P = fit(G["all"] & (mtov >= opt["old_min"]))
    seen = G["all"] & (mtov >= opt["old_min"]) & (split == "train")
    d, eos = MG._rows(names, ~seen, opt["max_eval"], seed=1)
    k, r = per_eos(np.expm1(P.predict(X(d)) - d[dep]), eos)
    out = {"dep": dep, "inputs": list(ins), "families": {}}
    fams = [t for t in G if G[t].any() and t not in opt["windows"]]
    for t in fams:
        s = G[t][k]
        if s.sum() >= 20:
            out["families"][t] = line(mtov[k[s]], r[s])
    old = G["all"][k] & (mtov[k] >= opt["old_min"])
    L = line(mtov[k[old]], r[old])
    new = G["all"][k] & ~old
    out["old_line"] = L
    if new.sum() >= 20:
        x = mtov[k[new]].mean()
        out["offset"] = {"measured": float(r[new].mean()), "predicted": L["mean"] + L["slope"] * (x - L["x"]),
                         "predicted_se": float(np.hypot(L["se"] * (x - L["x"]), r[old].std() / np.sqrt(old.sum())))}
    s = G["all"][k]                                                               # variance of the per-EOS error explained by each feature alone
    F = feat[k[s]]
    r2 = {n: float(np.corrcoef(F[:, j][f], r[s][f])[0, 1] ** 2) for j, n in enumerate(C["feature_names"])
          for f in [np.isfinite(F[:, j])] if f.sum() > 50 and F[f, j].std() > 0}
    out["r2"] = dict(sorted(r2.items(), key=lambda t: -t[1]))
    a, b, c = opt["edges"]
    W = fit(G["all"] & (mtov < c))                                                # a fit for the window only
    out["window"] = {}
    for g in opt["windows"]:
        te, _ = MG._rows(names, G[g] & (mtov < c) & (split == "test"))
        if len(te[dep]) > 100:
            out["window"][g] = F1.errs(te[dep], W.predict(X(te)))
    return out


def render(rows, meta) -> str:
    S, F = F1.SYMBOL, list(rows[0]["families"])
    L = [f"# Drift of the QUR errors with M_TOV ({meta['date']})", "",
         f"`{meta['frames']}`; per-EOS median error of the fit on the train EOSs with M_TOV ≥ {meta['old_min']} M☉, EOSs the fit has not seen. "
         "Slope in % per 0.1 M☉ ± standard error; offset of the new EOSs in %: measured, and from the line through the old families continued.", "",
         "| relation | " + " | ".join(F) + " | offset measured | continued line | features (R²) |", "|---" * (len(F) + 4) + "|"]
    for r in rows:
        o = r.get("offset")
        L.append(f"| {S[r['dep']]}({', '.join(S[n] for n in r['inputs'])}) | "
                 + " | ".join(f"{10 * f['slope']:+.3f} ± {10 * f['se']:.3f}" for f in (r["families"][t] for t in F))
                 + (f" | {100 * o['measured']:+.3f} | {100 * o['predicted']:+.3f} ± {100 * o['predicted_se']:.3f}" if o else " | — | —")
                 + " | " + ", ".join(f"{n} {v:.2f}" for n, v in list(r["r2"].items())[:3]) + " |")
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frames", required=True)
    ap.add_argument("--old", type=Path, required=True)
    ap.add_argument("--new", type=Path)
    ap.add_argument("--family", default="pqcd")
    ap.add_argument("--edges", type=float, nargs=3, default=(2.0, 2.2, 2.3))
    ap.add_argument("--old-min", type=float, default=2.199)
    ap.add_argument("--u-min", type=float, default=0.45)
    ap.add_argument("--max-train", type=int, default=200_000)
    ap.add_argument("--max-eval", type=int, default=800_000)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    data = MG.setup(a.frames, a.u_min, a.family, a.edges)
    MG._CTX.update(features=data.eos_features.astype(float), feature_names=list(data.feature_names))
    cat = [json.loads(p.read_text())["formulas"] if p else [] for p in (a.old, a.new)]
    windows = [g for g in MG._CTX["groups"] if g == "all" or g[0] in "0123456789>"]
    opt = {k: getattr(a, k) for k in ("old_min", "max_train", "max_eval", "edges")} | {"windows": windows}
    tasks = [(r[0], r[1], opt) for r in MG.relations(*cat, a.family)]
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
    (a.out / "mtov_trend.json").write_text(json.dumps({"meta": meta, "relations": rows}, indent=1))
    (a.out / "mtov_trend.md").write_text(render(rows, meta))
    print(f"{len(rows)} relations in {time.time() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
