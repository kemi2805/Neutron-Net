"""Shape relations on our stars: the published input sets and forms against R_p/R_e(C, Ibar, T/W).
Network-free, on RNS frames (docs/literature.md §2.11 "Before writing it up", items 1-5; PHASE7 §20.7).

  1. The two-input set of every published shape function, R_p/R_e(C, sigma) with sigma = Omega^2 R_e^3 / M:
     our own polynomial, and the form of Papigkiotis, Vardakas, Likas & Stergioulas 2025, Eq. (25),
     sum_{n+m<=4} A_nm C^n sigma^m, refitted on our stars (their coefficients are for another radius definition).
  2. Gao, Shao & Steinhoff 2023, Eq. (12): e_i / (r_e Omega) = sum_{i,j<=3} A_ij chi^i ln^j Ibar with
     e_i = sqrt((r_e/r_p)^2 - 1) from coordinate radii, refitted on our stars, on their range 0.2 <= chi <= 0.6
     and on all stars; against a free polynomial in the same two inputs, a free fit of the same observable set
     r_p/r_e(C_i, Ibar, chi), and the same with T/W in place of chi.
  3. The candidate with the coordinate axis ratio r_p/r_e. (The circumferential-type polar radius is not stored.)
  4. Every row: robust sigma, P99 and max of the relative error, and of the error relative to the flattening
     1 - R_p/R_e (for the eccentricity fits: of e, and of the axis ratio that e implies).
  5. R_p/R_e(C, Ibar, chi, W/M): T/W = chi^2 / (2 Ibar W/M), so this set contains the candidate's. Is W/M, in that
     one combination, all that T/W adds to chi?

Fits use the train EOSs and are scored on the test EOSs, stable rotating stars with u >= U_MIN.
The frames keep the proper axis ratio and the circumferential R_e only. Coordinate radii come from the per-EOS
RNS tables of the run directories:

    python -m src.discovery.shape_relations aux --frames FRAMES.h5 --run [TAG=]RUN_DIR ... --out AUX.h5
    python -m src.discovery.shape_relations fit --frames FRAMES.h5 [--aux AUX.h5] [--u-min 0.45] --out DIR
    python -m src.discovery.shape_relations transfer --frames FRAMES.h5 [--aux AUX.h5] --rel rr:C,Ibar,chi@8 ... \
        --pair ALL:eos106 eos106:pqcd ... --out DIR

transfer: a relation fitted on the train EOSs of one family (ALL = every family) and scored on the test EOSs of
another, inside the fitted range (quad_scan.score), next to that family's own fit.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import numpy as np

from src.discovery.baseline import Polynomial, lstsq
from src.discovery.quad_scan import load, report as scan_report, report_transfer, robust, score, stars

FORMS = {
    # Papigkiotis et al. 2025, Eq. (25): inputs (C, sigma), 15 coefficients
    "PVLS25": lambda v: np.column_stack([v[0] ** n * v[1] ** m for n in range(5) for m in range(5 - n)]),
    # Gao, Shao & Steinhoff 2023, Eq. (12): inputs (spin variable, Ibar), 16 coefficients
    "GSS23": lambda v: np.column_stack([v[0] ** i * np.log(v[1]) ** j for i in range(4) for j in range(4)]),
}
RATIOS = ("Rp_Re", "rr")            # dependents that are axis ratios (proper, coordinate)


def build_aux(frames_path: str, runs: list, out: str) -> dict:
    """r_ratio = r_p/r_e (quasi-isotropic coordinate radii) and r_e / R_e (coordinate over circumferential) on the
    frames' grid. runs: "TAG=DIR" (ids TAG_NAME, merged frames) or "DIR" (ids NAME). The spin chi of each table
    is compared with the frames' as a check of the alignment."""
    import pandas as pd
    tags = sorted([(r.split("=", 1) if "=" in r else ("", r)) for r in runs], key=lambda t: -len(t[0]))
    with h5py.File(frames_path, "r") as h:
        ids = [s.decode() if isinstance(s, bytes) else str(s) for s in h["eos_ids"][()]]
        names = [n.decode() if isinstance(n, bytes) else str(n) for n in h.attrs["channel_names"]]
        chi_f = h["frames"][:, names.index("chi")].astype(float)
        valid = h["valid_mask"][()].astype(bool)
    rr = np.full(chi_f.shape, np.nan)
    rc = np.full(chi_f.shape, np.nan)
    worst, missing = 0.0, []
    for k, eid in enumerate(ids):
        tag, d = next(((t, d) for t, d in tags if t == "" or eid.startswith(t + "_")), (None, None))
        f = None if d is None else Path(d) / f"{eid[len(tag) + 1:] if tag else eid}.parquet"
        if f is None or not f.exists():
            missing.append(eid)
            continue
        t = pd.read_parquet(f, columns=["i_x", "j_u", "r_ratio", "r_e", "R_e", "chi"])
        ix, ju = t["i_x"].to_numpy(int), t["j_u"].to_numpy(int)
        rr[k, ix, ju] = t["r_ratio"].to_numpy(float)
        rc[k, ix, ju] = t["r_e"].to_numpy(float) / t["R_e"].to_numpy(float)
        chi_t = np.full(chi_f.shape[1:], np.nan)
        chi_t[ix, ju] = t["chi"].to_numpy(float)
        ok = valid[k] & np.isfinite(chi_t) & np.isfinite(chi_f[k])
        if ok.any():
            worst = max(worst, float(np.max(np.abs(chi_t[ok] - chi_f[k][ok]))))
    with h5py.File(out, "w") as g:
        g["eos_ids"] = np.array(ids, dtype="S")
        g["r_ratio"], g["re_over_Re"] = rr, rc
        g.attrs["frames"], g.attrs["runs"] = str(frames_path), json.dumps(runs)
        g.attrs["max_abs_chi_difference"], g.attrs["n_missing"] = worst, len(missing)
    return {"n_eos": len(ids), "missing": missing, "max_abs_chi_difference": worst,
            "nodes_with_values": int(np.isfinite(rr).sum())}


def add_coordinate_logs(lny: dict, data, aux_path: str) -> None:
    """ln of: rr = r_p/r_e, Ci = M/r_e, ei = sqrt((r_e/r_p)^2 - 1), g = e_i/(r_e Omega) (r_e Omega = chi/(Ibar C_i))."""
    with h5py.File(aux_path, "r") as h:
        pos = {(s.decode() if isinstance(s, bytes) else str(s)): i for i, s in enumerate(h["eos_ids"][()])}
        sel = np.array([pos[str(s)] for s in data.eos_ids])
        r, rc = h["r_ratio"][()][sel], h["re_over_Re"][()][sel]
    r = np.where((r > 0) & (r < 1), r, np.nan)
    lny["rr"] = np.log(r)
    lny["Ci"] = lny["C"] - np.log(rc)
    lny["ei"] = 0.5 * np.log(r ** -2 - 1.0)
    lny["g"] = lny["ei"] + lny["Ibar"] + lny["Ci"] - lny["chi"]


def stats(e, prefix=""):
    a = np.abs(e[np.isfinite(e)])
    if not len(a):
        return {}
    return {prefix + "robust": robust(e), prefix + "p99": float(np.quantile(a, 0.99)), prefix + "max": float(a.max())}


def measures(dep: str, true, pred, rr_true=None) -> dict:
    """Relative error pred/true - 1 of the dependent; for an axis ratio also relative to the flattening 1 - ratio;
    for the eccentricity forms (dep g or ei; relative errors of e) the same two for the ratio that e implies."""
    rel = pred / true - 1.0
    out = stats(rel)
    if dep in RATIOS:
        out.update(stats((pred - true) / (1.0 - true), "flat_"))
    elif rr_true is not None:
        e = np.sqrt(rr_true ** -2 - 1.0) * (1.0 + rel)
        rp = 1.0 / np.sqrt(1.0 + e ** 2)
        out.update(stats(rp / rr_true - 1.0, "ratio_"))
        out.update(stats((rp - rr_true) / (1.0 - rr_true), "flat_"))
    return out


def fit(data, lny, base, dep, ins, model, where=None, max_train=400_000, seed=0):
    """model: ("poly", degree), a polynomial in the logs for ln dep; or ("form", NAME), a linear fit of FORMS[NAME]
    in the plain inputs for dep itself. where: (observable, lo, hi), fit and score only stars inside."""
    rng = np.random.default_rng(seed)
    names = tuple(dict.fromkeys((dep,) + tuple(ins) + ((where[0],) if where else ())
                                + (("rr",) if dep in ("g", "ei") else ())))
    if any(n not in lny for n in names):
        return None
    sets = []
    for split, cap in (("train", max_train), ("test", 0)):
        v, eos, u = stars(data, lny, base, names, split, None, 0, rng)
        keep = np.ones(len(u), bool)
        if where:
            w = np.exp(v[where[0]])
            keep = (w >= where[1]) & (w <= where[2])
        if cap and keep.sum() > cap:
            keep[rng.choice(np.nonzero(keep)[0], keep.sum() - cap, replace=False)] = False
        sets.append(({n: a[keep] for n, a in v.items()}, eos[keep], u[keep]))
    (tr, _, _), (te, eos, u) = sets
    if len(tr[dep]) < 100 or len(te[dep]) < 100:
        return None
    if model[0] == "poly":
        P = Polynomial(model[1]).fit(np.column_stack([tr[n] for n in ins]), tr[dep])
        pred = {k: np.exp(P.predict(np.column_stack([s[n] for n in ins]))) for k, s in (("train", tr), ("test", te))}
        n_coef = len(P.coef)
    else:
        F = FORMS[model[1]]
        coef = lstsq(F([np.exp(tr[n]) for n in ins]), np.exp(tr[dep]))
        pred = {k: F([np.exp(s[n]) for n in ins]) @ coef for k, s in (("train", tr), ("test", te))}
        n_coef = len(coef)
    true = np.exp(te[dep])
    rel = pred["test"] / true - 1.0
    row = {"dep": dep, "inputs": list(ins), "model": f"degree {model[1]}" if model[0] == "poly" else model[1],
           "n_coef": int(n_coef), "where": list(where) if where else None, "n_train": int(len(tr[dep])),
           "n_test": int(len(true)), "n_test_eos": int(len(np.unique(eos))),
           "train_robust": robust(pred["train"] / np.exp(tr[dep]) - 1.0),
           "robust_u_lt_0.7": robust(rel[u < 0.7]), "robust_u_ge_0.7": robust(rel[u >= 0.7]),
           "range": {n: [float(np.exp(te[n].min())), float(np.exp(te[n].max()))] for n in names}}
    row.update(measures(dep, true, pred["test"], np.exp(te["rr"]) if "rr" in te and dep not in RATIOS else None))
    return row


def todo(lny, deg, deg2, deg4):
    T = [("Rp_Re", ("C", "sigma"), ("poly", deg2), None), ("Rp_Re", ("C", "sigma"), ("form", "PVLS25"), None),
         ("Rp_Re", ("C", "sigma"), ("form", "PVLS25"), ("sigma", 0.0, 0.25)),
         ("Rp_Re", ("C", "chi"), ("poly", deg2), None), ("Rp_Re", ("C", "TW"), ("poly", deg2), None),
         ("Rp_Re", ("C", "Ibar", "chi"), ("poly", deg), None), ("Rp_Re", ("C", "Ibar", "TW"), ("poly", deg), None)]
    for d in deg4:
        T += [("Rp_Re", ("C", "Ibar", "TW"), ("poly", d), None), ("Rp_Re", ("C", "Ibar", "chi", "WM"), ("poly", d), None)]
    gao = ("chi", 0.2, 0.6)
    T += [("rr", ("C", "sigma"), ("poly", deg2), None), ("rr", ("C", "sigma"), ("form", "PVLS25"), None),
          ("rr", ("C", "Ibar", "chi"), ("poly", deg), None), ("rr", ("C", "Ibar", "TW"), ("poly", deg), None),
          ("rr", ("Ci", "Ibar", "chi"), ("poly", deg), None), ("rr", ("Ci", "Ibar", "TW"), ("poly", deg), None)]
    for w in (gao, None):
        T += [("g", ("chi", "Ibar"), ("form", "GSS23"), w), ("g", ("chi", "Ibar"), ("poly", deg2), w),
              ("g", ("TW", "Ibar"), ("form", "GSS23"), w), ("g", ("TW", "Ibar"), ("poly", deg2), w),
              ("ei", ("Ci", "Ibar", "chi"), ("poly", deg), w), ("ei", ("Ci", "Ibar", "TW"), ("poly", deg), w)]
    seen, out = set(), []
    for t in T:
        if t not in seen and all(n in lny for n in (t[0],) + t[1]):
            seen.add(t)
            out.append(t)
    return out


def report(rows, frames, u_min) -> str:
    p = lambda r, k, f=".3f": format(100 * r[k], f) if k in r else "—"      # noqa: E731
    L = [f"# Shape relations: `{Path(frames).name}`, u ≥ {u_min}", "",
         "Fitted on the train EOSs, scored on the test EOSs; errors in %. Rp_Re: proper axis ratio; rr: coordinate "
         "axis ratio r_p/r_e; Ci = M/r_e; g = e_i/(r_e Ω) and ei, the eccentricity √((r_e/r_p)² − 1) (errors of e, "
         "then of the axis ratio it implies). \"flattening\": error divided by 1 − ratio.", "",
         "| relation | model (coefficients) | stars | n test | train robust | robust | P99 | max | u < 0.7 | u ≥ 0.7 | "
         "implied ratio: robust | P99 | max | flattening: robust | P99 | max |", "|---" * 16 + "|"]
    for r in rows:
        w = "all" if not r["where"] else f"{r['where'][1]:g} ≤ {r['where'][0]} ≤ {r['where'][2]:g}"
        L.append(f"| {r['dep']}({', '.join(r['inputs'])}) | {r['model']} ({r['n_coef']}) | {w} | {r['n_test']} | "
                 f"{p(r, 'train_robust')} | **{p(r, 'robust')}** | {p(r, 'p99')} | {p(r, 'max', '.2f')} | "
                 f"{p(r, 'robust_u_lt_0.7')} | {p(r, 'robust_u_ge_0.7')} | {p(r, 'ratio_robust')} | {p(r, 'ratio_p99')} | "
                 f"{p(r, 'ratio_max', '.2f')} | {p(r, 'flat_robust')} | {p(r, 'flat_p99', '.2f')} | {p(r, 'flat_max', '.1f')} |")
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a_ = sub.add_parser("aux")
    a_.add_argument("--frames", required=True)
    a_.add_argument("--run", nargs="+", required=True, metavar="[TAG=]DIR")
    a_.add_argument("--out", required=True)
    f_ = sub.add_parser("fit")
    f_.add_argument("--frames", required=True)
    f_.add_argument("--aux", default=None)
    f_.add_argument("--u-min", type=float, default=0.45)
    f_.add_argument("--c-min", type=float, default=None, help="only stars with C = M/R_e >= this, in fits and scores "
                    "(the published fits start at C = 0.088; our grids reach C ~ 0.01-0.02)")
    f_.add_argument("--deg", type=int, default=8, help="three inputs")
    f_.add_argument("--deg2", type=int, default=12, help="two inputs")
    f_.add_argument("--deg4", type=int, nargs="+", default=[6, 8], help="four inputs, and the candidate at the same degree")
    f_.add_argument("--out", type=Path, required=True)
    t_ = sub.add_parser("transfer")
    t_.add_argument("--frames", required=True)
    t_.add_argument("--aux", default=None)
    t_.add_argument("--u-min", type=float, default=0.45)
    t_.add_argument("--c-min", type=float, default=None)
    t_.add_argument("--rel", action="append", required=True, metavar="DEP:IN,IN[,IN...][@DEG]", help="default degree 8")
    t_.add_argument("--pair", nargs="+", required=True, metavar="FIT:EVAL", help="family prefixes; ALL = every family")
    t_.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    if a.cmd == "aux":
        print(json.dumps(build_aux(a.frames, a.run, a.out), indent=1))
        return 0
    data, lny, base = load(a.frames, a.u_min)
    if a.aux:
        add_coordinate_logs(lny, data, a.aux)
    if a.c_min:
        with np.errstate(invalid="ignore"):
            base = base & (lny["C"] >= np.log(a.c_min))
    if a.cmd == "transfer":
        rows = []
        for rel in a.rel:
            body, _, d = rel.partition("@")
            dep, ins = body.split(":")[0], tuple(body.split(":")[1].split(","))
            for pair in a.pair:
                f, e = (None if x == "ALL" else x for x in pair.split(":"))
                rows += [score(data, lny, base, dep, ins, int(d) if d else 8, fit_family=f, eval_family=e),
                         score(data, lny, base, dep, ins, int(d) if d else 8, fit_family=e, eval_family=e)]
                print(report_transfer(rows[-2:]).split("\n", 2)[2], flush=True)
        a.out.mkdir(parents=True, exist_ok=True)
        (a.out / "transfer.json").write_text(json.dumps({"frames": a.frames, "aux": a.aux, "u_min": a.u_min,
                                                         "c_min": a.c_min, "rows": rows}, indent=1))
        md = (f"# Shape relations between families: `{Path(a.frames).name}`, u ≥ {a.u_min}"
              + (f", C ≥ {a.c_min}" if a.c_min else "") + "\n\nEach pair: the fit of the first family scored on the second, "
              "then the second family's own fit. Relative error of the dependent member, %.\n\n" + report_transfer(rows)
              + "\n" + scan_report(rows))
        (a.out / "transfer.md").write_text(md)
        print(md)
        return 0
    rows = []
    for dep, ins, model, where in todo(lny, a.deg, a.deg2, a.deg4):
        r = fit(data, lny, base, dep, ins, model, where)
        if r is not None:
            rows.append(r)
            print(report([r], a.frames, a.u_min).splitlines()[-1], flush=True)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "shape_relations.json").write_text(json.dumps({"frames": a.frames, "aux": a.aux, "u_min": a.u_min,
                                                            "c_min": a.c_min, "rows": rows}, indent=1))
    md = report(rows, a.frames, a.u_min)
    if a.c_min:
        md = md.replace("\n", f", C ≥ {a.c_min}\n", 1)
    (a.out / "shape_relations.md").write_text(md)
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
