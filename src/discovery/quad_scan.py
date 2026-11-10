"""Four-observable relations y_dep(y_1, y_2, y_3) on the 2-D domain, model-free on RNS frames (PHASE7 §20).

composition.py found chi(Ibar, T/W, Qbar) about 6x tighter than any triple of the same observables.
This scan asks what that means:
  * is it converged in the polynomial degree (train against test), and how heavy are its tails
    (robust sigma / RMS / p99 / max, worst EOS, by u band)?
  * does it transfer between independent families (fit on one, score on another)?
  * is Qbar special, or does any EOS-sensitive fourth observable do the same? Controls replace Qbar by
    C, M0/M, R_p/R_e, M/M_TOV, R_e/R_TOV, and by the EOS constant ln C_TOV itself ("universal plus a
    correction in C_TOV").
  * the same relation written for W/M = chi^2/(2 Ibar T/W), the binding-energy-like quantity: W/M(Ibar, chi)
    is the top triple, W/M(Ibar, chi, Qbar) the four-observable form, W/M(Ibar, Qbar) its two-input part.
  * like for like with Papigkiotis, Vardakas & Stergioulas 2025 (PRD 113, 023018), whose four-observable
    fits add C to I-Q: Ibar(C, chi, Qbar) (their Eq. 15, D = 1/(2 pi Ibar)) and Qbar(C, chi, Ibar) (Eq. 17),
    against their parents Ibar(chi, Qbar), Qbar(chi, Ibar) and against T/W as the fourth member.
  * --published: Papigkiotis & Pappas 2023 (PRD 107, 103050) closed forms with their coefficients on our
    stars: T/|W| = E(chi, ln Qbar) (Eq. 14, Table VI), Ibar(chi, Qbar) (Eq. 16, Table X) and
    D(chi, ln Qbar) (Eq. 15, Table VIII), on all test stars and inside their fit range.
Relations are fitted on the train EOSs of FIT_FAMILY and scored on the test EOSs of EVAL_FAMILY
(prefixes; None = all), on stable rotating stars with u >= U_MIN (0.45 by default, where RNS resolves Qbar).

    python -m src.discovery.quad_scan --frames FRAMES.h5 [--u-min 0.45] [--deg 8 10] \
        [--transfer pqcd_v1:pqcd_v2 ...] --out DIR
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import numpy as np

from src.discovery.baseline import Polynomial

DEFAULT = [("chi", ("Ibar", "TW")), ("chi", ("TW", "Qbar")), ("Ibar", ("TW", "Qbar")),
           ("chi", ("Ibar", "TW", "Qbar")), ("Ibar", ("chi", "TW", "Qbar")),
           ("chi", ("Ibar", "TW", "C")), ("chi", ("Ibar", "TW", "M0_M")), ("chi", ("Ibar", "TW", "Rp_Re")),
           ("chi", ("Ibar", "TW", "M")), ("chi", ("Ibar", "TW", "R")), ("chi", ("Ibar", "TW", "lnCTOV")),
           ("WM", ("Ibar", "chi")), ("WM", ("Ibar", "Qbar")), ("WM", ("Ibar", "chi", "Qbar")),
           ("Ibar", ("chi", "Qbar")), ("Qbar", ("chi", "Ibar")),                     # the I-Q parents
           ("Ibar", ("C", "chi", "Qbar")), ("Qbar", ("C", "chi", "Ibar")),           # Papigkiotis et al. 2025
           ("Qbar", ("chi", "Ibar", "TW"))]                                          # ... with T/W instead of C

# Papigkiotis & Pappas 2023, coefficients a_nm of sum_{n+m<=k} a_nm chi^n y^m (rows n = 0, 1, ...;
# transcribed from arXiv:2303.04273v1, docs/literature.md §2): their Q_bar = -M2/(M^3 chi^2) with the
# Geroch-Hansen M2 (as ours), E = T/|W| with RNS's W (as ours), D = M f/chi = 1/(2 pi Ibar).
PP23 = {
    "TW": ("lnQ", [[-6.9786155e-3, -9.5138577e-3, -5.6766317e-4, 3.8583851e-3, -2.7620777e-3, 5.1787682e-4],
                   [1.2959001e-1, 1.1731501e-1, -4.9604453e-2, 2.8783020e-2, -4.3501526e-3],
                   [-7.0668356e-1, -1.4800551e-1, -1.1282566e-1, 5.3987682e-3],
                   [2.8942703, 4.2370939e-1, 8.3353042e-2],
                   [-4.1338397, -4.4797049e-1],
                   [2.3560209]]),
    "Ibar": ("Q", [[2.0783240, 2.1236130, -1.1322365e-1, 1.4017422e-2, -4.7146766e-4],
                   [-1.0681569, 3.6822470e-1, -6.4286919e-2, 3.2317173e-3],
                   [2.7069932e-1, 2.5042417, -9.8870123e-3],
                   [-5.9022158, -1.9102353e-1],
                   [4.1281492]]),
    "D": ("lnQ", [[4.0303260e-2, -2.19273872e-2, 5.0581320e-3, -1.5218766e-3, 3.2231043e-4],
                  [2.5119111e-3, -1.2777319e-2, 1.1903211e-2, -2.6225836e-3],
                  [-2.7619227e-3, -1.7579355e-2, 3.4932330e-3],
                  [1.4039214e-2, 7.5211686e-3],
                  [-1.4772850e-2]]),
}
PP23_RANGE = {"chi": (0.227, 0.799), "C": (0.085, 0.313), "TW": (0.012, 0.102)}   # T/|W|: their Eq. 14 data


def pp23(name, chi, qbar):
    var, a = PP23[name]
    y = np.log(qbar) if var == "lnQ" else qbar
    return sum(c * chi ** n * y ** m for n, row in enumerate(a) for m, c in enumerate(row))


def robust(r):
    r = r[np.isfinite(r)]
    return float(1.4826 * np.median(np.abs(r))) if len(r) else float("nan")


def load(frames_path: str, u_min: float, require_train: bool = True):
    from src.data.frames import load_frames
    from src.discovery.search import _data_logs, rotating_rows
    data = load_frames(frames_path, require_train=require_train)
    with h5py.File(frames_path, "r") as h:
        stable = h["stable_mask"][()].astype(bool)
    ln_ctov = np.log(data.eos_features[:, data.feature_names.index("C_TOV")].astype(float))
    lny = _data_logs(data.frames, data.channel_names, np.arange(len(data.eos_ids)), ln_ctov)
    lny["lnCTOV"] = np.broadcast_to(ln_ctov[:, None, None], lny["chi"].shape)   # an EOS constant, not a star
    # W/M = chi^2 / (2 Ibar T/W) exactly (RNS: T = J Omega / 2, W = M_p - M + T): chi(Ibar, T/W, .) is W/M(Ibar, chi, .)
    lny["WM"] = 2 * lny["chi"] - np.log(2.0) - lny["Ibar"] - lny["TW"]
    if "Qbar" in lny:                       # (W/M)/Qbar = W J^2 / (M^2 |M2|): a function of (Ibar, chi) to 0.06-0.08 %
        lny["WMQ"] = lny["WM"] - lny["Qbar"]
    rot = rotating_rows(data.u) & (data.u >= u_min - 1e-9)
    base = stable & data.valid_mask & rot[None, None, :]
    return data, lny, base


def stars(data, lny, base, names, split, family, max_rows, rng):
    M = base.copy()
    for n in names:
        M &= np.isfinite(lny[n])
    idx = data.indices(split)
    if family:
        idx = idx[np.array([str(data.eos_ids[i]).startswith(family + "_") for i in idx], bool)]
    k, ix, iu = np.nonzero(M[idx])
    if max_rows and len(k) > max_rows:
        sel = np.sort(rng.choice(len(k), max_rows, replace=False))
        k, ix, iu = k[sel], ix[sel], iu[sel]
    return {n: lny[n][idx[k], ix, iu] for n in names}, idx[k], data.u[iu]


def inside_range(Xtr, Xte, bins: int = 16, min_count: int = 5):
    """Test rows inside the training set's occupied region: their cell of a bins^k grid over the training range
    holds at least min_count training rows. A polynomial fitted on one EOS family is only scored there on
    another (outside it extrapolates)."""
    lo, hi = Xtr.min(0), Xtr.max(0)
    span = np.where(hi > lo, hi - lo, 1.0)
    k = Xtr.shape[1]

    def cell(X):
        c = np.clip(np.floor((X - lo) / span * bins).astype(int), 0, bins - 1)
        return np.ravel_multi_index(c.T, (bins,) * k), ((X >= lo) & (X <= hi)).all(1)
    cnt = np.bincount(cell(Xtr)[0], minlength=bins ** k)
    cte, inr = cell(Xte)
    return inr & (cnt[cte] >= min_count)


def score(data, lny, base, dep, ins, deg, fit_family=None, eval_family=None, max_train=400_000, seed=0):
    rng = np.random.default_rng(seed)
    names = (dep,) + tuple(ins)
    tr, _, _ = stars(data, lny, base, names, "train", fit_family, max_train, rng)
    te, eos, u = stars(data, lny, base, names, "test", eval_family, 0, rng)
    if len(tr[dep]) < 100 or len(te[dep]) < 100:
        return None
    P = Polynomial(deg).fit(np.column_stack([tr[n] for n in ins]), tr[dep])
    r_tr = tr[dep] - P.predict(np.column_stack([tr[n] for n in ins]))
    r = te[dep] - P.predict(np.column_stack([te[n] for n in ins]))
    ue, inv = np.unique(eos, return_inverse=True)
    per_eos = np.array([np.max(np.abs(r[inv == j])) for j in range(len(ue))])
    worst = np.argsort(-per_eos)[:3]
    a = np.abs(r)
    ins_m = inside_range(np.column_stack([tr[n] for n in ins]), np.column_stack([te[n] for n in ins]))
    inside = {"frac": float(ins_m.mean())}
    if ins_m.sum() > 100:
        inside.update({"robust": robust(r[ins_m] - np.median(r[ins_m])), "bias": float(np.median(r[ins_m])),
                       "p99": float(np.quantile(a[ins_m], 0.99)), "max": float(a[ins_m].max()),
                       "n_eos": int(len(np.unique(eos[ins_m])))})
    return {"dep": dep, "inputs": list(ins), "deg": deg, "fit_family": fit_family, "eval_family": eval_family, "inside": inside,
            "n_train": int(len(r_tr)), "n_test": int(len(r)), "n_test_eos": int(len(ue)),
            "train_robust": robust(r_tr), "robust": robust(r), "bias": float(np.median(r)), "mape": float(a.mean()),
            "rms": float(np.sqrt(np.mean(r ** 2))), "p99": float(np.quantile(a, 0.99)), "max": float(a.max()),
            "robust_u_lt_0.7": robust(r[u < 0.7]), "robust_u_ge_0.7": robust(r[u >= 0.7]),
            "p99_u_ge_0.95": float(np.quantile(a[u >= 0.95], 0.99)) if (u >= 0.95).sum() > 100 else None,
            "per_eos_max_median": float(np.median(per_eos)),
            "worst_eos": [[str(data.eos_ids[ue[j]]), float(per_eos[j])] for j in worst]}


def published(data, lny, base, family=None):
    """Papigkiotis & Pappas 2023 closed forms, their coefficients, on the test stars: all, and inside their range."""
    names = ("chi", "Qbar", "TW", "Ibar", "C")
    if any(n not in lny for n in names):
        return []
    te, _, u = stars(data, lny, base, names, "test", family, 0, np.random.default_rng(0))
    chi, q, c = np.exp(te["chi"]), np.exp(te["Qbar"]), np.exp(te["C"])
    inside = ((chi >= PP23_RANGE["chi"][0]) & (chi <= PP23_RANGE["chi"][1])
              & (c >= PP23_RANGE["C"][0]) & (c <= PP23_RANGE["C"][1]))
    out = []
    for form, true, pred in (("T/|W| = E(chi, ln Qbar), Eq. 14", np.exp(te["TW"]), pp23("TW", chi, q)),
                             ("Ibar(chi, Qbar), Eq. 16", np.exp(te["Ibar"]), pp23("Ibar", chi, q)),
                             ("Ibar = 1/(2 pi D(chi, ln Qbar)), Eq. 15", np.exp(te["Ibar"]),
                              1.0 / (2 * np.pi * pp23("D", chi, q)))):
        r = pred / true - 1.0
        regions = [("all", np.ones_like(inside)), ("their range", inside)]
        if form.startswith("T/|W|"):
            tw = np.exp(te["TW"])
            regions.append(("their range, T/|W| in theirs", inside & (tw >= PP23_RANGE["TW"][0]) & (tw <= PP23_RANGE["TW"][1])))
        for region, sel in regions:
            a = np.abs(r[sel])
            if len(a) < 10:
                continue
            out.append({"form": form, "family": family, "region": region, "n": int(sel.sum()),
                        "robust": robust(r[sel]), "bias": float(np.median(r[sel])), "mape": float(a.mean()),
                        "p99": float(np.quantile(a, 0.99)), "max": float(a.max())})
    return out


def report_published(rows) -> str:
    L = ["| published form (Papigkiotis & Pappas 2023) | family | stars | n | robust | bias | MAPE | p99 | max |",
         "|---" * 9 + "|"]
    for r in rows:
        L.append(f"| {r['form']} | {r['family'] or 'all'} | {r['region']} | {r['n']} | {r['robust']*100:.2f} | "
                 f"{r['bias']*100:+.2f} | {r['mape']*100:.2f} | {r['p99']*100:.2f} | {r['max']*100:.2f} |")
    return "\n".join(L) + "\n"


def report_transfer(rows) -> str:
    """Fits scored on another family, on the test stars inside the fitted range (inside_range)."""
    L = ["| relation | fit → scored | deg | all test stars: robust | bias | inside the fitted range: share of stars (EOSs) | "
         "robust about the bias | bias | p99 | max |", "|---" * 10 + "|"]
    for r in rows:
        if r is None or "inside" not in r:
            continue
        i = r["inside"]
        g = lambda k, f=".3f": format(i[k] * 100, f) if k in i else "—"      # noqa: E731
        L.append(f"| {label(r['dep'], r['inputs'])} | {r['fit_family'] or 'all'} → {r['eval_family'] or 'all'} | {r['deg']} | "
                 f"{r['robust']*100:.3f} | {r['bias']*100:+.3f} | {i['frac']:.2f} ({i.get('n_eos', 0)}) | **{g('robust')}** | "
                 f"{g('bias', '+.3f')} | {g('p99')} | {g('max', '.2f')} |")
    return "\n".join(L) + "\n"


def label(dep, ins):
    return f"{dep}({', '.join(ins)})"


def report(rows) -> str:
    L = ["| relation | fit → scored | deg | train robust | robust | bias | MAPE | RMS | p99 | max | u < 0.7 | u ≥ 0.7 | "
         "per-EOS max (median) | worst EOS |", "|---" * 14 + "|"]
    for r in rows:
        if r is None:
            continue
        w = r["worst_eos"][0]
        L.append(f"| {label(r['dep'], r['inputs'])} | {r['fit_family'] or 'all'} → {r['eval_family'] or 'all'} | {r['deg']} | "
                 f"{r['train_robust']*100:.3f} | **{r['robust']*100:.3f}** | {r['bias']*100:+.3f} | {r.get('mape', np.nan)*100:.3f} | "
                 f"{r['rms']*100:.3f} | "
                 f"{r['p99']*100:.3f} | {r['max']*100:.2f} | {r['robust_u_lt_0.7']*100:.3f} | {r['robust_u_ge_0.7']*100:.3f} | "
                 f"{r['per_eos_max_median']*100:.3f} | {w[0]} {w[1]*100:.2f} |")
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frames", required=True)
    ap.add_argument("--u-min", type=float, default=0.45)
    ap.add_argument("--deg", type=int, nargs="+", default=[8, 10])
    ap.add_argument("--transfer", nargs="*", default=[], help="FIT:EVAL family pairs (ALL = every family); with the "
                    "default relation list only the Qbar relations are transferred, with --rel all of them")
    ap.add_argument("--no-qbar", action="store_true", help="skip relations with Qbar (frames without it)")
    ap.add_argument("--rel", action="append", default=None, metavar="DEP:IN,IN[,IN]",
                    help="only these relations (repeatable), e.g. Ibar:C,chi,Qbar")
    ap.add_argument("--published", nargs="*", default=None, metavar="FAMILY",
                    help="also score Papigkiotis & Pappas 2023's closed forms (all test EOSs, and each FAMILY)")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    data, lny, base = load(a.frames, a.u_min)
    todo = DEFAULT if a.rel is None else [(r.split(":")[0], tuple(r.split(":")[1].split(","))) for r in a.rel]
    rels = [(d, i) for d, i in todo if d in lny and all(n in lny for n in i)]
    if a.no_qbar:
        rels = [(d, i) for d, i in rels if "Qbar" not in (d,) + tuple(i)]
    rows = []
    for dep, ins in rels:
        for deg in (a.deg if len(ins) == 3 else [12]):
            rows.append(score(data, lny, base, dep, ins, deg))
            print(report([rows[-1]]).splitlines()[-1], flush=True)
    trans = []
    for pair in a.transfer:
        f, e = (None if x == "ALL" else x for x in pair.split(":"))
        for dep, ins in rels:
            if a.rel is None and "Qbar" not in (dep,) + tuple(ins):       # default list: the Qbar relations only
                continue
            for deg in ([max(a.deg)] if len(ins) == 3 else [12]):
                pair_rows = [score(data, lny, base, dep, ins, deg, fit_family=f, eval_family=e),
                             score(data, lny, base, dep, ins, deg, fit_family=e, eval_family=e)]
                rows += pair_rows
                trans += pair_rows
                print(report_transfer(pair_rows).split("\n", 2)[2], flush=True)
    pub = []
    if a.published is not None:
        for fam in [None] + list(a.published):
            pub += published(data, lny, base, fam)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "quad_scan.json").write_text(json.dumps({"frames": a.frames, "u_min": a.u_min, "rows": rows,
                                                      "published": pub}, indent=1))
    md = f"# Four-observable relations: `{Path(a.frames).name}`, u ≥ {a.u_min}\n\nRelative error of the dependent member, %.\n\n" + report(rows)
    if any(r is not None for r in trans):
        md += ("\nFits scored on another family (and that family's own fit as the reference), inside the fitted range:\n\n"
               + report_transfer(trans))
    if pub:
        md += "\nPublished closed forms with their own coefficients, relative error (pred/true − 1), %:\n\n" + report_published(pub)
    (a.out / "quad_scan.md").write_text(md)
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
