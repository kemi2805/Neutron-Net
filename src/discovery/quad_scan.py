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
           ("WM", ("Ibar", "chi")), ("WM", ("Ibar", "Qbar")), ("WM", ("Ibar", "chi", "Qbar"))]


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
    return {"dep": dep, "inputs": list(ins), "deg": deg, "fit_family": fit_family, "eval_family": eval_family,
            "n_train": int(len(r_tr)), "n_test": int(len(r)), "n_test_eos": int(len(ue)),
            "train_robust": robust(r_tr), "robust": robust(r), "bias": float(np.median(r)),
            "rms": float(np.sqrt(np.mean(r ** 2))), "p99": float(np.quantile(a, 0.99)), "max": float(a.max()),
            "robust_u_lt_0.7": robust(r[u < 0.7]), "robust_u_ge_0.7": robust(r[u >= 0.7]),
            "p99_u_ge_0.95": float(np.quantile(a[u >= 0.95], 0.99)) if (u >= 0.95).sum() > 100 else None,
            "per_eos_max_median": float(np.median(per_eos)),
            "worst_eos": [[str(data.eos_ids[ue[j]]), float(per_eos[j])] for j in worst]}


def label(dep, ins):
    return f"{dep}({', '.join(ins)})"


def report(rows) -> str:
    L = ["| relation | fit → scored | deg | train robust | robust | bias | RMS | p99 | max | u < 0.7 | u ≥ 0.7 | "
         "per-EOS max (median) | worst EOS |", "|---" * 13 + "|"]
    for r in rows:
        if r is None:
            continue
        w = r["worst_eos"][0]
        L.append(f"| {label(r['dep'], r['inputs'])} | {r['fit_family'] or 'all'} → {r['eval_family'] or 'all'} | {r['deg']} | "
                 f"{r['train_robust']*100:.3f} | **{r['robust']*100:.3f}** | {r['bias']*100:+.3f} | {r['rms']*100:.3f} | "
                 f"{r['p99']*100:.3f} | {r['max']*100:.2f} | {r['robust_u_lt_0.7']*100:.3f} | {r['robust_u_ge_0.7']*100:.3f} | "
                 f"{r['per_eos_max_median']*100:.3f} | {w[0]} {w[1]*100:.2f} |")
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frames", required=True)
    ap.add_argument("--u-min", type=float, default=0.45)
    ap.add_argument("--deg", type=int, nargs="+", default=[8, 10])
    ap.add_argument("--transfer", nargs="*", default=[], help="FIT:EVAL family pairs for the Qbar relations")
    ap.add_argument("--no-qbar", action="store_true", help="skip relations with Qbar (frames without it)")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    data, lny, base = load(a.frames, a.u_min)
    rels = [(d, i) for d, i in DEFAULT if d in lny and all(n in lny for n in i)]
    if a.no_qbar:
        rels = [(d, i) for d, i in rels if "Qbar" not in (d,) + tuple(i)]
    rows = []
    for dep, ins in rels:
        for deg in (a.deg if len(ins) == 3 else [12]):
            rows.append(score(data, lny, base, dep, ins, deg))
            print(report([rows[-1]]).splitlines()[-1], flush=True)
    for pair in a.transfer:
        f, e = pair.split(":")
        for dep, ins in rels:
            if "Qbar" not in (dep,) + tuple(ins):
                continue
            for deg in ([max(a.deg)] if len(ins) == 3 else [12]):
                rows.append(score(data, lny, base, dep, ins, deg, fit_family=f, eval_family=e))
                rows.append(score(data, lny, base, dep, ins, deg, fit_family=e, eval_family=e))
                print("\n".join(report(rows[-2:]).splitlines()[-2:]), flush=True)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "quad_scan.json").write_text(json.dumps({"frames": a.frames, "u_min": a.u_min, "rows": rows}, indent=1))
    md = f"# Four-observable relations: `{Path(a.frames).name}`, u ≥ {a.u_min}\n\nRelative error of the dependent member, %.\n\n" + report(rows)
    (a.out / "quad_scan.md").write_text(md)
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
