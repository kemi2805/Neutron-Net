"""Is the scatter of the four-observable relations the EOS or RNS's numerics? (PHASE7 §20.1)

chi(Ibar, T/W, Qbar) scatters by 1.8e-4 over the pQCD EOSs. That is close to RNS's own truncation error
(masses ~2e-4, Qbar 1e-4 to 1e-3 between 151x301 and 201x401, Something_with_rns VERIFICATION.md §4).
So the same test EOSs are rerun with the production RNS source at other resolutions (and with denser
EOS tables). Every relation is fitted once, on the train EOSs of the production frames, and evaluated
on the same stars (EOS, x node, u node) of the production run and of each variant:

  * r_prod, r_var: the residual of the dependent member (relative, ln y) in the two runs.
  * Delta = r_var - r_prod. Its median over all stars is a common offset, which any fit absorbs.
    Its EOS-dependent part, Delta minus its median over the EOSs at the same node, is what the
    numerics could add to the scatter between EOSs. Compare its robust sigma with that of r_prod.
  * For a resolution sequence (coarse, production, fine), second-order convergence gives
    Delta(coarse) / Delta(fine) = (1/c^2 - 1/m^2) / (1/m^2 - 1/f^2) (2.84 for 101, 151, 201), and the
    production value's own error is about Delta(fine) / (1 - m^2/f^2) (2.30 Delta for 151 -> 201).

Nodes sit at x = e_c / e_TOV of each run, and e_TOV, the vertex of a parabola through RNS's static
masses, moves slightly with the resolution. The star at a node then moves along its own family by
d ln e_c = d ln e_TOV; its effect on r, (dr / d ln x) d ln e_TOV, is estimated and reported.

    python -m src.discovery.resolution_check --frames PROD.h5 \
        --variant r201=A.h5:pqcd_v1_,B.h5:pqcd_v2_ --variant r101=C.h5:pqcd_v1_,D.h5:pqcd_v2_ \
        [--sequence r101:101 r201:201 --mid 151] [--aux FRAMES.h5=AUX.h5 ...] --out DIR

PREFIX + the variant's EOS id must be the production id (frames of one family carry bare ids).
--aux: coordinate radii of a frames file (shape_relations aux), for relations with rr = r_p/r_e or Ci = M/r_e.
Rpc (circumferential-type axis ratio) is available whenever the frames carry Rp_circ_over_Re.
"""
from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import numpy as np

from src.discovery.baseline import Polynomial
from src.discovery.quad_scan import label as _label, load, robust, stars


def label(dep, ins, deg=None):
    return _label(dep, ins) + (f", degree {deg}" if deg is not None else "")

RELATIONS = [("chi", ("Ibar", "TW", "Qbar"), 10), ("WM", ("Ibar", "chi", "Qbar"), 10),
             ("Ibar", ("chi", "TW", "Qbar"), 10),
             ("chi", ("Ibar", "TW"), 12), ("WM", ("Ibar", "chi"), 12), ("Ibar", ("Qbar", "chi"), 12),
             ("chi", ("TW", "Qbar"), 12), ("WMQ", ("Ibar", "chi"), 5), ("WMQ", ("Ibar", "chi"), 6)]
OBS = ("M", "R", "chi", "Ibar", "TW", "Qbar", "WM", "WMQ", "C", "Rp_Re", "rr", "Rpc", "sigma")
U_BANDS = ((0.45, 0.6), (0.6, 0.8), (0.8, 0.95), (0.95, 1.01))
MIN_EOS_PER_NODE = 5
REFIT_FOLDS = 4
REFIT_BOOT = 200
REFIT_BANDS = ((0.0, 0.7), (0.7, 1.01))     # spin bands of the refit (u)
SMOOTH_DEGREES = (0, 1, 2, 4, 6)             # degrees of the smooth part of Delta removed (plus the relation's own)


def load_logs(path, u_min, aux=None, **kw):
    """quad_scan.load, plus the circumferential-type axis ratio Rpc where the frames carry it (schema 4) and the
    coordinate-radius logs when the frames file has an aux file."""
    from src.discovery.shape_relations import add_circ_logs
    d, l, b = load(path, u_min, **kw)
    add_circ_logs(l, d)
    if aux and str(path) in aux:
        from src.discovery.shape_relations import add_coordinate_logs
        add_coordinate_logs(l, d, aux[str(path)])
    return d, l, b


def ln_etov(data):
    if "log10_e_TOV" not in data.feature_names:
        return None
    return np.log(10.0) * data.eos_features[:, data.feature_names.index("log10_e_TOV")].astype(float)


def parse_variant(text):
    name, specs = text.split("=", 1)
    out = []
    for s in specs.split(","):
        path, _, prefix = s.partition(":")
        out.append((path, prefix))
    return name, out


def assemble(prod, specs, u_min, aux=None):
    """Production and variant log observables on the variant's EOSs, aligned EOS by EOS."""
    pdata, plny, pbase = prod
    pid = {str(e): i for i, e in enumerate(pdata.eos_ids)}
    kp, ids, parts = [], [], []
    for path, prefix in specs:
        d, l, b = load_logs(path, u_min, aux, require_train=False)
        if d.x.shape != pdata.x.shape or not (np.allclose(d.x, pdata.x) and np.allclose(d.u, pdata.u)):
            raise ValueError(f"{path}: grid differs from the production frames")
        these = [prefix + str(e) for e in d.eos_ids]
        missing = [i for i in these if i not in pid]
        if missing:
            raise ValueError(f"{path}: EOS {missing[:3]} not in the production frames (prefix {prefix!r}?)")
        kp += [pid[i] for i in these]
        ids += these
        parts.append((l, b, ln_etov(d)))
    names = set(plny).intersection(*(set(l) for l, _, _ in parts))
    kp = np.array(kp)
    V = {n: np.concatenate([np.asarray(l[n]) for l, _, _ in parts]) for n in names}
    P = {n: np.asarray(plny[n])[kp] for n in names}
    bV = np.concatenate([b for _, b, _ in parts])
    e_p = ln_etov(pdata)
    d_e = None
    if e_p is not None and all(e is not None for _, _, e in parts):
        d_e = np.concatenate([e for _, _, e in parts]) - e_p[kp]
    return {"ids": ids, "kp": kp, "P": P, "bP": pbase[kp], "V": V, "bV": bV, "d_ln_etov": d_e}


def residual_field(P, lny, dep, ins):
    X = np.stack([lny[n] for n in ins], -1)
    r = np.full(lny[dep].shape, np.nan)
    m = np.isfinite(lny[dep]) & np.isfinite(X).all(-1)
    r[m] = lny[dep][m] - P.predict(X[m])
    return r


def summary(a):
    a = a[np.isfinite(a)]
    if not len(a):
        return {"n": 0}
    b = np.abs(a)
    return {"n": int(len(a)), "median": float(np.median(a)), "robust": robust(a),
            "robust_centered": robust(a - np.median(a)),
            "rms": float(np.sqrt(np.mean(a ** 2))), "p99": float(np.quantile(b, 0.99)), "max": float(b.max())}


def eos_dependent(D):
    """D minus its median over the EOSs at each node; nodes with fewer than MIN_EOS_PER_NODE EOSs -> NaN."""
    n = np.isfinite(D).sum(0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        med = np.nanmedian(D, axis=0)
    med[n < MIN_EOS_PER_NODE] = np.nan
    return D - med[None]


def compare(A, fits, ln_x, u, k_rich=None, keep=None):
    """Residuals of every fitted relation in the production run and the variant, on the same stars.
    k_rich (a variant of a resolution sequence): also the scatter with the EOS-dependent change extrapolated
    to infinite resolution, r_prod + k Delta_EOS with k = 1 / (1 - (m/v)^2) (2.30 for 151 -> 201,
    -0.81 for 151 -> 101: the two sides of the sequence give independent estimates), and at the variant's
    resolution, r_prod + Delta_EOS (both without the common change, which a refit absorbs).
    keep: dict filled with {relation: {EOS id: Delta_EOS field}} for the star-by-star sequence check."""
    U = np.broadcast_to(u[None, None, :], A["bP"].shape)
    out = []
    for (dep, ins, deg), P in fits.items():
        if dep not in A["P"] or any(n not in A["P"] for n in ins):
            continue
        rp, rv = residual_field(P, A["P"], dep, ins), residual_field(P, A["V"], dep, ins)
        m = A["bP"] & A["bV"] & np.isfinite(rp) & np.isfinite(rv)
        D = np.where(m, rv - rp, np.nan)
        De = eos_dependent(D)
        if keep is not None:
            keep[(dep, tuple(ins), deg)] = {i: De[k] for k, i in enumerate(A["ids"])}
        row = {"dep": dep, "inputs": list(ins), "deg": deg, "n_stars": int(m.sum()),
               "r_prod_eos_nodes": summary(rp[m & np.isfinite(De)]),
               "n_eos": int(m.any((1, 2)).sum()), "r_prod": summary(rp[m]), "r_var": summary(rv[m]),
               "delta": summary(D[m]), "delta_eos": summary(De[m]),
               "corr": float(np.corrcoef(rp[m], rv[m])[0, 1]) if m.sum() > 2 else None,
               "by_u": {}}
        for lo, hi in ((0.45, 0.7), (0.7, 1.01)):
            b = m & (U >= lo - 1e-9) & (U < hi)
            row["by_u"][f"{lo}-{min(hi, 1.0)}"] = {"r_prod_robust": robust(rp[b]), "delta_eos_robust": robust(De[b])}
        if k_rich is not None:
            e = m & np.isfinite(De)
            row["r_at_variant"] = summary((rp + De)[e])
            row["r_converged"] = summary((rp + k_rich * De)[e])
            row["k_rich"] = k_rich
            row["corr_delta_eos_r_prod"] = float(np.corrcoef(De[e], rp[e])[0, 1])
        if A["d_ln_etov"] is not None:     # the node's star moves along its family by d ln e_TOV
            g = np.gradient(np.where(m, rp, np.nan), ln_x, axis=1)
            shift = g * A["d_ln_etov"][:, None, None]
            row["node_shift"] = summary(shift[m])
            row["d_ln_etov"] = summary(A["d_ln_etov"])
        rms_p = np.sqrt(np.nanmean(np.where(m, rp, np.nan) ** 2, axis=(1, 2)))
        rms_v = np.sqrt(np.nanmean(np.where(m, rv, np.nan) ** 2, axis=(1, 2)))
        max_p = np.nanmax(np.abs(np.where(m, rp, np.nan)), axis=(1, 2))
        max_v = np.nanmax(np.abs(np.where(m, rv, np.nan)), axis=(1, 2))
        max_d = np.nanmax(np.abs(De), axis=(1, 2))
        ok = np.isfinite(rms_p) & np.isfinite(rms_v)
        row["per_eos_rms_corr"] = float(np.corrcoef(rms_p[ok], rms_v[ok])[0, 1]) if ok.sum() > 2 else None
        row["per_eos"] = [[A["ids"][k], float(rms_p[k]), float(rms_v[k]), float(max_p[k]), float(max_v[k]),
                           float(max_d[k]) if np.isfinite(max_d[k]) else None] for k in np.where(ok)[0]]
        out.append(row)
    return out


def refit(A, relations, k_rich=None, folds=REFIT_FOLDS, n_boot=REFIT_BOOT, u=None):
    """Each relation refitted in each run, on the variant's EOSs alone (same stars and same EOS folds in both runs).
    compare() keeps the production fit, so it counts as EOS-dependent any change that is a smooth function of the
    inputs: stars at one node of different EOSs sit at different inputs. A refit absorbs such a change, so this is
    the scatter one would quote from data at the variant's resolution.
      * In sample: robust sigma in both runs and their difference, with a bootstrap over EOSs (paired: the same
        resampled EOSs in both runs). With k_rich (a resolution sequence), the scatter extrapolated to infinite
        resolution for an error that adds in quadrature and converges at second order,
        s_inf^2 = s_p^2 - (s_p^2 - s_v^2) / (1 - (m/v)^4), (m/v)^2 = 1 - 1/k.
      * Out of fold: every EOS scored by a fit to the other folds (stars inside their input range only), so no fit
        absorbs an EOS's own error. A fit to 15 of 20 EOSs is poorly constrained off their sheets in input space, so
        small data changes move its predictions for the others: a check of the level, not of small changes.
      * u (the frames' u nodes): the in-sample numbers also by spin band (REFIT_BANDS), from the same global fit."""
    fold = np.arange(len(A["ids"])) % folds
    out = []
    for dep, ins, deg in relations:
        if any(n not in A["P"] or n not in A["V"] for n in (dep,) + tuple(ins)):
            continue
        X = {t: np.stack([L[n] for n in ins], -1) for t, L in (("prod", A["P"]), ("var", A["V"]))}
        y = {"prod": A["P"][dep], "var": A["V"][dep]}
        m = A["bP"] & A["bV"]
        for t in X:
            m = m & np.isfinite(y[t]) & np.isfinite(X[t]).all(-1)
        F = np.broadcast_to(fold[:, None, None], m.shape)
        r_in = {t: np.full(m.shape, np.nan) for t in X}
        r_cv = {t: np.full(m.shape, np.nan) for t in X}
        scored = np.zeros(m.shape, bool)
        for f in range(folds):
            tr, te = m & (F != f), m & (F == f)
            if tr.sum() < 10 or not te.any():
                continue
            inside = np.ones(m.shape, bool)
            for t in X:
                lo, hi = X[t][tr].min(0), X[t][tr].max(0)
                inside &= ((X[t] >= lo) & (X[t] <= hi)).all(-1)
            scored |= te & inside
        for t in X:
            r_in[t][m] = y[t][m] - Polynomial(deg).fit(X[t][m], y[t][m]).predict(X[t][m])
            for f in range(folds):
                tr, te = m & (F != f), m & (F == f) & scored
                if tr.sum() < 10 or not te.any():
                    continue
                r_cv[t][te] = y[t][te] - Polynomial(deg).fit(X[t][tr], y[t][tr]).predict(X[t][te])
        D = r_cv["var"] - r_cv["prod"]
        row = {"dep": dep, "inputs": list(ins), "deg": deg, "folds": folds, "n_stars": int(m.sum()),
               "n_scored": int(scored.sum()), "in_sample": {t: summary(r_in[t][m]) for t in X},
               "out_of_fold": {t: summary(r_cv[t][scored]) for t in X}, "delta_out_of_fold": summary(D[scored])}
        kk = 1.0 / (1.0 - (1.0 - 1.0 / k_rich) ** 2) if k_rich is not None else None
        U = np.broadcast_to(np.asarray(u)[None, None, :], m.shape) if u is not None else np.zeros(m.shape)
        bands = [(None, np.ones(m.shape, bool))] + ([(f"{lo}-{min(hi, 1.0)}", (U >= lo - 1e-9) & (U < hi))
                                                     for lo, hi in REFIT_BANDS] if u is not None else [])
        for name, sel in bands:
            ms = m & sel
            per = [(r_in["prod"][e][ms[e]], r_in["var"][e][ms[e]]) for e in range(len(m))]
            if not any(len(a) for a, _ in per):
                continue
            rng = np.random.default_rng(0)

            def stats(idx):
                a = np.concatenate([per[e][0] for e in idx])
                b = np.concatenate([per[e][1] for e in idx])
                sp, sv = robust(a), robust(b)
                conv = np.sqrt(max(sp ** 2 - kk * (sp ** 2 - sv ** 2), 0.0)) if kk is not None else np.nan
                return sv - sp, conv - sp, sp
            boot = np.array([stats(rng.integers(0, len(per), len(per))) for _ in range(n_boot)])
            d0, c0, sp0 = stats(range(len(per)))
            tgt = row if name is None else row.setdefault("by_u", {}).setdefault(name, {"n_stars": int(ms.sum())})
            if name is not None:
                tgt["in_sample_prod_robust"] = float(sp0)
            tgt["in_sample_difference"] = {"value": float(d0), "boot_std": float(boot[:, 0].std())}
            if kk is not None:          # the correction converged - production and its spread (not the EOS sampling)
                tgt["converged_in_sample"] = {"value": float(sp0 + c0), "correction": float(c0),
                                              "boot_std": float(boot[:, 1].std())}
        if kk is not None:
            row["k_rich"] = k_rich
        out.append(row)
    return out


def smooth_corrected(A, fits, u, k_rich=None, degrees=SMOOTH_DEGREES, n_boot=REFIT_BOOT):
    """The production (population) fit kept, and from Delta = r_var - r_prod only a smooth function of the inputs
    removed: a polynomial g of degree d in the production inputs, fitted on these EOSs to Delta itself. The fixed fit
    removes the node median of Delta (a function of the node, not of the inputs), so it counts the relation's own
    smooth shift as EOS-dependent; the refit removes a fit to r, so with few EOSs it also absorbs part of the EOS
    scatter (in-sample sigma below the population's). This one leaves r_prod, the population's residuals, alone.
    Delta' = Delta - g(X); scatter at the variant robust(r_prod + Delta'), its change, and with k_rich the scatter
    extrapolated in quadrature at second order, as in refit(); paired bootstrap over EOSs (g kept). Reported for
    d in `degrees` and the relation's degree: where Delta' stops falling with d, the smooth shift is removed and the
    rest is the EOS-dependent numerical change."""
    U = np.broadcast_to(np.asarray(u)[None, None, :], A["bP"].shape)
    kk = 1.0 / (1.0 - (1.0 - 1.0 / k_rich) ** 2) if k_rich is not None else None
    bands = [("all", np.ones(U.shape, bool))] + [(f"{lo}-{min(hi, 1.0)}", (U >= lo - 1e-9) & (U < hi))
                                                for lo, hi in REFIT_BANDS]
    out = []
    for (dep, ins, deg), P in fits.items():
        if any(n not in A["P"] or n not in A["V"] for n in (dep,) + tuple(ins)):
            continue
        rp, rv = residual_field(P, A["P"], dep, ins), residual_field(P, A["V"], dep, ins)
        X = np.stack([A["P"][n] for n in ins], -1)
        m = A["bP"] & A["bV"] & np.isfinite(rp) & np.isfinite(rv) & np.isfinite(X).all(-1)
        D = rv - rp
        row = {"dep": dep, "inputs": list(ins), "deg": deg, "n_stars": int(m.sum()), "by_degree": {}}
        for d in sorted({g for g in degrees if g <= deg} | {deg}):
            Dc = np.full(m.shape, np.nan)
            Dc[m] = D[m] - Polynomial(d).fit(X[m], D[m]).predict(X[m])
            q = {"delta_robust": robust(Dc[m]), "delta_p99": float(np.quantile(np.abs(Dc[m]), 0.99))}
            for name, sel in bands:
                ms = m & sel
                per = [(rp[e][ms[e]], (rp + Dc)[e][ms[e]]) for e in range(len(m))]
                if not any(len(a) for a, _ in per):
                    continue
                rng = np.random.default_rng(0)

                def stats(idx):
                    a = np.concatenate([per[e][0] for e in idx])
                    b = np.concatenate([per[e][1] for e in idx])
                    sp, sv = robust(a), robust(b)
                    conv = np.sqrt(max(sp ** 2 - kk * (sp ** 2 - sv ** 2), 0.0)) if kk is not None else np.nan
                    return sv - sp, conv - sp, sp
                boot = np.array([stats(rng.integers(0, len(per), len(per))) for _ in range(n_boot)])
                d0, c0, sp0 = stats(range(len(per)))
                b = {"prod": float(sp0), "difference": {"value": float(d0), "boot_std": float(boot[:, 0].std())}}
                if kk is not None:
                    b["converged"] = {"value": float(sp0 + c0), "correction": float(c0), "boot_std": float(boot[:, 1].std())}
                q[name] = b
            row["by_degree"][str(d)] = q
        if kk is not None:
            row["k_rich"] = k_rich
        out.append(row)
    return out


def channel_diffs(A, u):
    """Relative change of each observable between the runs at the same node, by u band."""
    U = np.broadcast_to(u[None, None, :], A["bP"].shape)
    out = {}
    for n in OBS:
        if n not in A["P"]:
            continue
        d = A["V"][n] - A["P"][n]
        m = A["bP"] & A["bV"] & np.isfinite(d)
        De = eos_dependent(np.where(m, d, np.nan))
        out[n] = {}
        for lo, hi in U_BANDS:
            b = m & (U >= lo - 1e-9) & (U < hi)
            if b.sum():
                a = np.abs(d[b])
                out[n][f"{lo}-{min(hi, 1.0)}"] = {"median_abs": float(np.median(a)), "p99": float(np.quantile(a, 0.99)),
                                                   "max": float(a.max()), "eos_robust": robust(De[b])}
    return out


def star_by_star(fc, ff, c, m, f):
    """Second order star by star: Delta_EOS(coarse) = s Delta_EOS(fine) with s = (1/c^2 - 1/m^2) / (1/f^2 - 1/m^2)
    (-2.84 for 101, 151, 201). Then both sides extrapolate each star to the same converged residual, and their
    difference k_f Delta_f - k_c Delta_c is small against the correction k_f Delta_f itself."""
    s_exp = (1 / c ** 2 - 1 / m ** 2) / (1 / f ** 2 - 1 / m ** 2)
    kc, kf = 1 / (1 - m ** 2 / c ** 2), 1 / (1 - m ** 2 / f ** 2)
    out = {}
    for key, dc in fc.items():
        df = ff.get(key)
        if df is None:
            continue
        ids = [i for i in dc if i in df]
        a = np.concatenate([dc[i].ravel() for i in ids])
        b = np.concatenate([df[i].ravel() for i in ids])
        ok = np.isfinite(a) & np.isfinite(b)
        a, b = a[ok], b[ok]
        if len(a) < 10:
            continue
        diff = kf * b - kc * a
        big = np.abs(b) > max(np.median(np.abs(b)), 1e-12)        # ratios of the larger changes only
        out[key] = {"n": int(len(a)), "corr": float(np.corrcoef(a, b)[0, 1]), "slope": float((a @ b) / (b @ b)),
                    "slope_robust": float(np.median(a[big] / b[big])),
                    "slope_expected": s_exp, "correction_robust": robust(kf * b),
                    "difference_robust": robust(diff), "difference_over_correction": robust(diff) / robust(kf * b)}
    return out


def sequence(rows, coarse, fine, c, m, f, sbs=None):
    """Convergence order from Delta_EOS(coarse) / Delta_EOS(fine), and the production value's own error."""
    expect = (1 / c ** 2 - 1 / m ** 2) / (1 / m ** 2 - 1 / f ** 2)
    k = 1.0 / (1.0 - m ** 2 / f ** 2)
    out = []
    for rc in rows[coarse]:
        rf = next((r for r in rows[fine] if r["dep"] == rc["dep"] and r["inputs"] == rc["inputs"]
                   and r["deg"] == rc["deg"]), None)
        if rf is None:
            continue
        sc, sf = rc["delta_eos"]["robust"], rf["delta_eos"]["robust"]
        st = (sbs or {}).get((rc["dep"], tuple(rc["inputs"]), rc["deg"]), {})
        out.append({"dep": rc["dep"], "inputs": rc["inputs"], "deg": rc["deg"], "ratio": sc / sf if sf else None, "star_by_star": st,
                    "ratio_offset": abs(rc["delta"]["median"]) / abs(rf["delta"]["median"]) if rf["delta"]["median"] else None,
                    "expected": expect, "prod_error_eos_robust": k * sf, "scatter": rf["r_prod"]["robust"],
                    "prod_error_over_scatter": k * sf / rf["r_prod"]["robust"]})
    return out


def pct(v, f=".4f"):
    return "—" if v is None or not np.isfinite(v) else format(100 * v, f)


def report(res) -> str:
    L = [f"# RNS resolution check: `{Path(res['frames']).name}`, u ≥ {res['u_min']}", "",
         "Residuals in % of the dependent member. Each relation is fitted once on the production train EOSs. "
         "Δ = r(variant) − r(production) at the same star. Δ_EOS is Δ minus its median over the EOSs at the same node: "
         "the part that could change the scatter between EOSs.", ""]
    for v, rows in res["variants"].items():
        L += [f"## {v}", "", "| relation | stars / EOS | scatter, production | scatter, variant (about its median) | offset (median Δ) | "
              "Δ robust | **Δ_EOS robust** | Δ_EOS p99 | Δ_EOS max | Δ_EOS / scatter | corr | node shift p99 |",
              "|---" * 12 + "|"]
        for r in rows:
            ns = r.get("node_shift", {}).get("p99")
            L.append(f"| {label(r['dep'], r['inputs'], r['deg'])} | {r['n_stars']} / {r['n_eos']} | {pct(r['r_prod']['robust'])} | "
                     f"{pct(r['r_var']['robust'])} ({pct(r['r_var']['robust_centered'])}) | {pct(r['delta']['median'], '+.4f')} | {pct(r['delta']['robust'])} | "
                     f"**{pct(r['delta_eos']['robust'])}** | {pct(r['delta_eos']['p99'])} | {pct(r['delta_eos']['max'])} | "
                     f"{r['delta_eos']['robust'] / r['r_prod']['robust']:.3f} | {r['corr']:.4f} | {pct(ns)} |")
        L.append("")
        if rows and "r_converged" in rows[0]:
            L += [f"Scatter without the common change (robust σ, p99, max; stars at nodes with ≥ {MIN_EOS_PER_NODE} EOSs): "
                  f"production; at {v}'s resolution (r_prod + Δ_EOS); extrapolated to infinite resolution "
                  f"(r_prod + {rows[0]['k_rich']:.2f} Δ_EOS, second order).", "",
                  "| relation | production | at this resolution | converged | corr(Δ_EOS, r_prod) |", "|---|---|---|---|---|"]
            for r in rows:
                f3 = lambda q: f"{pct(q['robust'])} / {pct(q['p99'], '.3f')} / {pct(q['max'], '.3f')}"
                L.append(f"| {label(r['dep'], r['inputs'], r['deg'])} | {f3(r['r_prod_eos_nodes'])} | {f3(r['r_at_variant'])} | "
                         f"**{f3(r['r_converged'])}** | {r['corr_delta_eos_r_prod']:+.2f} |")
            L.append("")
    for v, rows in res.get("refit", {}).items():
        if not rows:
            continue
        conv = "converged_in_sample" in rows[0]
        n_eos = res["variants"][v][0]["n_eos"] if res["variants"].get(v) else "the"
        L += [f"## {v}, each run refitted on these EOSs", "",
              f"The relation fitted anew in each run on the {n_eos} EOSs of this check (a refit absorbs a numerical change "
              "that is a smooth function of the inputs, which the production fit above counts as EOS-dependent). "
              "In sample: robust σ in %, difference variant − production ± bootstrap over EOSs (paired)" +
              (", and extrapolated to infinite resolution (error in quadrature, second order; ± of the correction)"
               if conv else "") +
              f". Out of fold ({rows[0]['folds']} folds by EOS, each EOS scored by the fit to the others inside their "
              "input range; robust σ / p99 / max): a check of the level only, since a fit to 15 EOSs moves with small "
              "data changes.", "",
              "| relation | in sample: production | variant | difference |" + (" **converged** |" if conv else "") +
              " out of fold: production | variant | stars scored |",
              "|---" * (8 if conv else 7) + "|"]
        f3 = lambda q: f"{pct(q['robust'])} / {pct(q['p99'], '.3f')} / {pct(q['max'], '.3f')}"
        for r in rows:
            di, ci = r["in_sample_difference"], r.get("converged_in_sample")
            L.append(f"| {label(r['dep'], r['inputs'], r['deg'])} | {pct(r['in_sample']['prod']['robust'])} | "
                     f"{pct(r['in_sample']['var']['robust'])} | {pct(di['value'], '+.4f')} ± {pct(di['boot_std'])} |" +
                     (f" **{pct(ci['value'])} ± {pct(ci['boot_std'])}** |" if conv else "") +
                     f" {f3(r['out_of_fold']['prod'])} | {f3(r['out_of_fold']['var'])} | {r['n_scored']} of {r['n_stars']} |")
        L.append("")
        names = list(rows[0].get("by_u", {}))
        if names:
            L += ["By spin (same fit, in sample): production, difference ± bootstrap" + (", converged ± (correction)" if conv else "") +
                  "; robust σ in %.", "",
                  "| relation | " + " | ".join(f"u {b}: production | difference" + (" | converged" if conv else "") for b in names) + " |",
                  "|---" * (1 + len(names) * (3 if conv else 2)) + "|"]
            for r in rows:
                cells = []
                for b in names:
                    q = r["by_u"].get(b)
                    if q is None:
                        cells += ["—"] * (3 if conv else 2)
                        continue
                    di, ci = q["in_sample_difference"], q.get("converged_in_sample")
                    cells += [pct(q["in_sample_prod_robust"]), f"{pct(di['value'], '+.4f')} ± {pct(di['boot_std'])}"]
                    if conv:
                        cells.append(f"**{pct(ci['value'])} ± {pct(ci['boot_std'])}**")
                L.append(f"| {label(r['dep'], r['inputs'], r['deg'])} | " + " | ".join(cells) + " |")
            L.append("")
    for v, rows in res.get("smooth", {}).items():
        if not rows:
            continue
        conv = "k_rich" in rows[0]
        L += [f"## {v}, production fit, smooth part of Δ removed", "",
              "The population fit kept (its residuals are the scatter above); from Δ only a polynomial of degree d in the "
              "production inputs removed, fitted to Δ on these EOSs (d = 0: the common offset). Δ' robust, and the "
              "scatter with r_prod + Δ': production, difference ± bootstrap" +
              (", extrapolated (quadrature, second order; ± of the correction), overall and by spin" if conv else "") +
              "; robust σ in %. Where Δ' stops falling with d, the relation's own smooth shift is removed.", "",
              "| relation | d | Δ' robust | Δ' p99 | production | difference |" +
              (" **converged** | u < 0.7: production, converged | u ≥ 0.7: production, converged |" if conv else "") ,
              "|---" * (9 if conv else 6) + "|"]
        for r in rows:
            for d, q in r["by_degree"].items():
                a = q["all"]
                cells = [pct(q["delta_robust"]), pct(q["delta_p99"]), pct(a["prod"]),
                         f"{pct(a['difference']['value'], '+.4f')} ± {pct(a['difference']['boot_std'])}"]
                if conv:
                    cells.append(f"**{pct(a['converged']['value'])} ± {pct(a['converged']['boot_std'])}**")
                    for bn in (f"{lo}-{min(hi, 1.0)}" for lo, hi in REFIT_BANDS):
                        bq = q.get(bn)
                        cells.append(f"{pct(bq['prod'])}, {pct(bq['converged']['value'])} ± {pct(bq['converged']['boot_std'])}"
                                     if bq else "—")
                L.append(f"| {label(r['dep'], r['inputs'], r['deg'])} | {d} | " + " | ".join(cells) + " |")
        L.append("")
    if res.get("sequence"):
        s0 = res["sequence_spec"]
        L += [f"## Convergence ({s0['coarse']} → {s0['mid']} → {s0['fine']})", "",
              "| relation | Δ_EOS(coarse) / Δ_EOS(fine) | offset ratio | 2nd order expects | production error, EOS part | scatter | ratio | "
              "star by star: corr | slope (robust) | expected | two-sided difference / correction |",
              "|---" * 11 + "|"]
        for s in res["sequence"]:
            L.append(f"| {label(s['dep'], s['inputs'], s.get('deg'))} | {s['ratio']:.2f} | "
                     f"{s['ratio_offset']:.2f} | {s['expected']:.2f} | {pct(s['prod_error_eos_robust'])} | "
                     f"{pct(s['scatter'])} | {s['prod_error_over_scatter']:.3f} | " +
                     (f"{s['star_by_star']['corr']:+.2f} | {s['star_by_star']['slope']:.2f} ({s['star_by_star']['slope_robust']:.2f}) | "
                      f"{s['star_by_star']['slope_expected']:.2f} | {s['star_by_star']['difference_over_correction']:.2f} |"
                      if s.get("star_by_star") else "— | — | — | — |"))
        L.append("")
    for v, ch in res["channels"].items():
        L += [f"## Observables, {v}: |Δ ln y| at the same node", "",
              "| observable | u band | median | p99 | max | EOS part, robust |", "|---" * 6 + "|"]
        for n, bands in ch.items():
            for band, s in bands.items():
                L.append(f"| {n} | {band} | {s['median_abs']:.1e} | {s['p99']:.1e} | {s['max']:.1e} | {s['eos_robust']:.1e} |")
        L.append("")
    main = res["variants"][next(iter(res["variants"]))]
    if main:
        r0 = main[0]
        L += [f"## Per EOS, {label(r0['dep'], r0['inputs'])}: max |r| (%)", "",
              "| EOS | production | " + " | ".join(res["variants"]) + " | " +
              " | ".join(f"max Δ_EOS {v}" for v in res["variants"]) + " |", "|---" * (2 + 2 * len(res["variants"])) + "|"]
        per = {v: {e[0]: e for e in next((r for r in rows if r["dep"] == r0["dep"] and r["inputs"] == r0["inputs"]),
                                         {"per_eos": []})["per_eos"]} for v, rows in res["variants"].items()}
        for e in r0["per_eos"]:
            cells = [pct(per[v].get(e[0], [None] * 6)[4], ".3f") for v in res["variants"]]
            dcells = [pct(per[v].get(e[0], [None] * 6)[5], ".4f") for v in res["variants"]]
            L.append(f"| {e[0]} | {pct(e[3], '.3f')} | " + " | ".join(cells) + " | " + " | ".join(dcells) + " |")
        L.append("")
    return "\n".join(L) + "\n"


def run(frames, variants, u_min=0.45, seq=None, mid=151, max_train=400_000, relations=RELATIONS, aux=None):
    prod = load_logs(frames, u_min, aux)
    data, lny, base = prod
    rng = np.random.default_rng(0)
    fits = {}
    for dep, ins, deg in relations:
        names = (dep,) + tuple(ins)
        if any(n not in lny for n in names):
            continue
        tr, _, _ = stars(data, lny, base, names, "train", None, max_train, rng)
        fits[(dep, tuple(ins), deg)] = Polynomial(deg).fit(np.column_stack([tr[n] for n in ins]), tr[dep])
    res = {"frames": str(frames), "u_min": u_min, "variants": {}, "channels": {}}
    ks = {n: 1.0 / (1.0 - mid ** 2 / v ** 2) for n, v in seq} if seq else {}
    fields = {}
    for name, specs in variants:
        A = assemble(prod, specs, u_min, aux)
        k = ks.get(name)
        fields[name] = {}
        res["variants"][name] = compare(A, fits, np.log(data.x), data.u, k, keep=fields[name])
        res.setdefault("refit", {})[name] = refit(A, relations, k, u=data.u)
        res.setdefault("smooth", {})[name] = smooth_corrected(A, fits, data.u, k)
        res["channels"][name] = channel_diffs(A, data.u)
        res.setdefault("specs", {})[name] = [list(s) for s in specs]
    if seq:
        (c_name, c), (f_name, f) = seq
        res["sequence_spec"] = {"coarse": f"{c_name} ({c})", "mid": f"production ({mid})", "fine": f"{f_name} ({f})"}
        sbs = star_by_star(fields[c_name], fields[f_name], c, mid, f)
        res["sequence"] = sequence(res["variants"], c_name, f_name, c, mid, f, sbs)
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frames", required=True, help="production frames (with train EOSs)")
    ap.add_argument("--variant", action="append", required=True, help="NAME=PATH[:PREFIX][,PATH[:PREFIX]...]")
    ap.add_argument("--u-min", type=float, default=0.45)
    ap.add_argument("--sequence", nargs=2, default=None, metavar="NAME:MDIV",
                    help="coarse and fine variants of a resolution sequence, e.g. r101:101 r201:201")
    ap.add_argument("--mid", type=int, default=151, help="MDIV of the production run")
    ap.add_argument("--rel", action="append", default=None, metavar="DEP:IN,IN[,IN][@DEG]",
                    help="relations to check instead of the default list (repeatable); default degree 8")
    ap.add_argument("--aux", action="append", default=[], metavar="FRAMES.h5=AUX.h5",
                    help="coordinate radii of a frames file, production or variant (repeatable)")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    seq = None
    if a.sequence:
        seq = [(s.split(":")[0], int(s.split(":")[1])) for s in a.sequence]
    rels = RELATIONS
    if a.rel:
        rels = []
        for r in a.rel:
            body, _, d = r.partition("@")
            dep, ins = body.split(":")
            rels.append((dep, tuple(ins.split(",")), int(d) if d else 8))
    res = run(a.frames, [parse_variant(v) for v in a.variant], a.u_min, seq, a.mid, relations=rels,
              aux=dict(x.split("=", 1) for x in a.aux))
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "resolution_check.json").write_text(json.dumps(res, indent=1))
    md = report(res)
    (a.out / "resolution_check.md").write_text(md)
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
