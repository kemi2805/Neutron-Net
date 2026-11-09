"""Conditioning of the polynomial fits on real frames: the search's model-free control and the W/M closed form.

    python scripts/control_conditioning.py --ref frames_eos106_64x32.h5 --pqcd frames_pqcd_v1v2_64x32.h5 \
        [--old-v1 frames_pqcd_v1_64x32.h5]

1. chi(Ibar, T/W), the control of src.discovery.search (src.discovery.baseline.fit_relation), on the
   stable rotating stars: degree 6 / 9 / 12 / 15, with the search's <= 400k training stars and with all
   of them, per family and across families. A converged control is flat in degree and in star count.
2. ln W/M = poly(ln Ibar, chi^2), the closed form of src.discovery.closed_forms (degree 6 and 8): its
   own standardised monomials and lstsq against the Chebyshev fit of baseline.Polynomial (same space),
   in family and transferred between the families, with the condition number of the column-scaled
   monomial design. Equal numbers mean the closed forms were not affected by the conditioning.
"""
from __future__ import annotations

import argparse

import h5py
import numpy as np

from src.discovery import closed_forms as cf
from src.discovery.baseline import Polynomial, fit_relation
from src.discovery.search import _data_logs, rotating_rows


def _s(v):
    return np.array([x.decode() if isinstance(x, bytes) else str(x) for x in np.asarray(v).ravel()])


def search_stars(path):
    with h5py.File(path, "r") as h:
        F = h["frames"][()]
        M = h["stable_mask"][()].astype(bool) & h["valid_mask"][()].astype(bool)
        names, u = list(_s(h.attrs["channel_names"])), h["u"][()]
        ids, split = _s(h["eos_ids"][()]), _s(h["split"][()])
        fn = list(_s(h["eos_features"].attrs["feature_names"]))
        ct = h["eos_features"][:, fn.index("C_TOV")].astype(float)
    L = _data_logs(F, names, np.arange(len(ids)), np.log(ct))
    return {"L": L, "M": M & rotating_rows(u)[None, None, :], "ids": ids, "split": split,
            "family": np.array([i.split("_SMP")[0] if "_SMP" in i else "" for i in ids])}


def take(d, eos, cap=None):
    k, ix, iu = np.nonzero(d["M"] & eos[:, None, None])
    if cap:                                      # the search's thinning of the training stars
        st = max(1, len(k) // cap + 1)
        k, ix, iu = k[::st], ix[::st], iu[::st]
    return {n: d["L"][n][k, ix, iu] for n in ("chi", "Ibar", "TW")}


def chi_control(tr, te, deg):
    b = fit_relation(tr["chi"], np.column_stack([tr["Ibar"], tr["TW"]]), te["chi"],
                     np.column_stack([te["Ibar"], te["TW"]]), deg)
    return 100 * 1.4826 * b["test_median_abs"], b["n_train"]


def part1(ref, pqcd, old_v1=None):
    print("## 1. chi(Ibar, T/W), model-free control (robust sigma of ln chi, %)\n")
    print("| train -> test | stars | deg 6 | deg 9 | deg 12 | deg 15 |\n|---|---|---|---|---|---|")
    e, m = search_stars(ref), search_stars(pqcd)
    tr, te, fam = m["split"] == "train", m["split"] == "test", m["family"]
    cases = [("EOS/106 train -> test", e, e["split"] == "train", e, e["split"] == "test", 400_000),
             ("pQCD v1+v2 train -> test", m, tr, m, te, 400_000),
             ("pQCD v1+v2 train -> test", m, tr, m, te, None)]
    for a in ("pqcd_v1", "pqcd_v2"):
        for b in ("pqcd_v1", "pqcd_v2"):
            cases.append((f"{a} train -> {b} test", m, tr & (fam == a), m, te & (fam == b), 400_000))
    if old_v1:
        o = search_stars(old_v1)
        v1 = dict(zip([i.replace("pqcd_v1_", "") for i in m["ids"][fam == "pqcd_v1"]], m["split"][fam == "pqcd_v1"]))
        osp = np.array([v1[i] for i in o["ids"]])
        cases.append(("old pqcd_v1 frames, same split", o, osp == "train", o, osp == "test", 400_000))
    for tag, dtr, mtr, dte, mte, cap in cases:
        A, B = take(dtr, mtr, cap), take(dte, mte)
        vals = [chi_control(A, B, d) for d in (6, 9, 12, 15)]
        print(f"| {tag} | {'all' if cap is None else '≤ 400k'} ({vals[0][1]}) | " +
              " | ".join(f"{v:.4f}" for v, _ in vals) + " |", flush=True)


def wm_tables(path, which):
    data, stable, ln_ctov = cf.load_family(path)
    m2d, _, _ = cf._region_masks(data, stable)
    idx = np.arange(data.n_eos) if which == "all" else data.indices(which)
    sel = m2d & np.isin(np.arange(data.n_eos), idx)[:, None, None]
    T = cf.star_table(data.frames, data.channel_names, ln_ctov, sel)
    return T, data.u[T["iu"]]


def wm_fit(T_tr, T_ev, deg, how):
    X = lambda t: np.column_stack([np.log(t["Ibar"]), t["chi"] ** 2])
    ytr = np.log(T_tr["WM"])
    Xtr, Xev = X(T_tr), X(T_ev)
    ok = np.isfinite(ytr) & np.isfinite(Xtr).all(1)
    if how == "cheb":
        return np.exp(Polynomial(deg).fit(Xtr[ok], ytr[ok]).predict(Xev)), None
    mu, sd = Xtr[ok].mean(0), Xtr[ok].std(0)                     # closed_forms.scan_wm, unchanged
    A = cf._mono([(Xtr[:, j] - mu[j]) / sd[j] for j in range(2)], deg)
    coef, *_ = np.linalg.lstsq(A[ok], ytr[ok], rcond=None)
    As = A[ok] / np.linalg.norm(A[ok], axis=0)
    pred = cf._mono([(Xev[:, j] - mu[j]) / sd[j] for j in range(2)], deg) @ coef
    return np.exp(pred), float(np.linalg.cond(As))


def part2(ref, pqcd):
    print("\n## 2. ln W/M = poly(ln Ibar, chi^2): closed_forms' monomials vs Chebyshev (robust sigma / bias of W/M, %)\n")
    print("| fit -> scored on | degree | monomials (closed_forms) | Chebyshev | cond(scaled monomials) |\n|---|---|---|---|---|")
    E_tr, _ = wm_tables(ref, "train")
    E_te, uE = wm_tables(ref, "test")
    E_all, uEa = wm_tables(ref, "all")
    P_tr, _ = wm_tables(pqcd, "train")
    P_te, uP = wm_tables(pqcd, "test")
    for tag, Ttr, Tev, uev in (("EOS/106 train -> EOS/106 test", E_tr, E_te, uE),
                               ("pQCD train -> pQCD test", P_tr, P_te, uP),
                               ("EOS/106 train -> pQCD test", E_tr, P_te, uP),
                               ("pQCD train -> all EOS/106", P_tr, E_all, uEa)):
        for deg in (6, 8):
            pm, cond = wm_fit(Ttr, Tev, deg, "mono")
            pc, _ = wm_fit(Ttr, Tev, deg, "cheb")
            a, b = cf.rel_metrics(pm, Tev["WM"], uev)["all"], cf.rel_metrics(pc, Tev["WM"], uev)["all"]
            print(f"| {tag} | {deg} | {100 * a['robust']:.4f} / {100 * a['bias']:+.4f} | "
                  f"{100 * b['robust']:.4f} / {100 * b['bias']:+.4f} | {cond:.1e} |", flush=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ref", required=True, help="frames of the comparison family (EOS/106)")
    ap.add_argument("--pqcd", required=True, help="frames of the merged pQCD families")
    ap.add_argument("--old-v1", help="the pqcd_v1 frames before the rerun (optional)")
    a = ap.parse_args(argv)
    part1(a.ref, a.pqcd, a.old_v1)
    part2(a.ref, a.pqcd)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
