"""Closed forms for the Phase 7 candidates, fitted and scored directly on RNS frames (plan, Phase 7.6-7.7).

No network: every number here comes from the RNS grid. Forms are fitted on the train EOS and scored
on the test EOS (frames' split), by the relative error of the dependent quantity: robust sigma
(1.4826 median |r|), RMS, P99 and max, overall and split into the bulk (0.2 <= u <= 0.95) and the
mass-shedding edge (u > 0.95, the Kepler row included). Published relations are evaluated on the
same stars as references. `--eval-frames` scores the train fits on another EOS family (out of family).

Quantities (G = c = 1; RNS defines T = J Omega / 2 and W = M_p - M + T exactly, rns.c):
    W/M  = (T/M)/(T/W) = chi^2 / (2 I_bar T/W)           binding energy per mass
    BE/M = M_0/M - 1                                      BR16's binding energy (baryon - gravitational)
    C    = M/R_e = (M~/R~) C_TOV,  sigma = chi^2/(I_bar^2 C^3),  M Omega = chi/I_bar

Forms (all linear in their coefficients):
  W/M(I_bar, chi), the round-1 top candidate (chi(I_bar, T/W) with scatter in chi = half that in W/M):
    WM_Ibar_only_d4/d8  ln W/M = poly(ln I_bar): does chi carry information at all?
    WM_jiang_chi2       (W/M)^-2 = sum_{i<=1, j<=2} a_ij I_bar^i chi^(2j): Jiang, Wen & Chen's static
                        I_bar = 0.1806 (W/M)^-2 + 9.314 with chi-dependent coefficients (6)
    WM_jiang2_chi2      same with i <= 2 (9)
    WM_logpoly3/4       ln W/M = poly(ln I_bar, chi^2), total degree 3 (10) / 4 (15)
  BE/M (M_0/M):
    BE_BR16             BE/M = d1 (1 + a j + b j^2) C + d2 (1 + g j + e j^2) C^2, j = chi (BR16 Eq. 22-23),
                        refitted (6, linear in d1, d1 a, d1 b, d2, d2 g, d2 e)
    BE_logpoly_C_chi    ln BE/M = poly(ln C, chi), degree 4 (15)
    BE_logpoly_Ibar_C   ln BE/M = poly(ln I_bar, ln C), degree 4 (15): round 1's M_0/M(I_bar, C)
  R_p/R_e (proper):
    RpRe_C_sigma        sum_{n+m<=4} A_nm C^n sigma^m: Papigkiotis et al. 2025 Eq. 25, refitted (15)
    RpRe_TW_BE          sum_{n+m<=4} B_nm (T/W)^n (BE/M)^m: round 1's R_p/R_e(T/W, M_0/M) (15)
  Kepler row: M Omega_K = k C^(3/2) (Koliogiannis & Moustakidis 2020: k = 0.972 at the maximum-mass model).

    python -m src.discovery.closed_forms --frames frames.h5 [--eval-frames other.h5 ...] [--out DIR]
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import h5py
import numpy as np

U_FIRST, U_BULK = 0.2, 0.95
BR16_ROT = {"d1": 0.619, "d2": 0.1359, "a": -0.01966, "b": 0.4272, "g": 0.446, "e": -7.603}
BR16_STATIC = {"c1": 0.6213, "c2": 0.1941}
JIANG = {"a": 0.1806, "b": 9.314}
KM20_K = 0.972


def star_table(frames, names, ln_ctov, mask, m_tov=None):
    """Observables of the stars in `mask` (K, Nx, Nu) as 1-D arrays, plus their EOS and grid indices."""
    k, ix, iu = np.nonzero(mask)
    ch = {n: frames[k, names.index(n), ix, iu].astype(float) for n in
          ("M_over_MTOV", "R_e_over_RTOV", "Rp_over_Re", "chi", "I_bar", "T_W", "M0_over_M")}
    t = {"k": k, "ix": ix, "iu": iu, "chi": ch["chi"], "Ibar": ch["I_bar"], "TW": ch["T_W"],
         "Rp_Re": ch["Rp_over_Re"], "M0_M": ch["M0_over_M"]}
    t["C"] = ch["M_over_MTOV"] / ch["R_e_over_RTOV"] * np.exp(ln_ctov[k])
    t["BEM"] = ch["M0_over_M"] - 1.0
    if m_tov is not None:
        t["M_sun"] = ch["M_over_MTOV"] * m_tov[k]
    with np.errstate(divide="ignore", invalid="ignore"):
        t["WM"] = ch["chi"] ** 2 / (2.0 * ch["I_bar"] * ch["T_W"])
        t["sigma"] = ch["chi"] ** 2 / (ch["I_bar"] ** 2 * t["C"] ** 3)
        t["MOmega"] = ch["chi"] / ch["I_bar"]
    return t


def _mono(cols, deg):
    """All monomials of total degree <= deg of the given columns (raw, no standardisation)."""
    n = len(cols[0])
    out = [np.ones(n)]
    for d in range(1, deg + 1):
        for comb in itertools.combinations_with_replacement(range(len(cols)), d):
            out.append(np.prod([cols[i] for i in comb], axis=0))
    return np.stack(out, 1)


def _std(x, ref):
    return (x - ref.mean()) / ref.std()


# each form: dependent y; design(t, ref) -> (A, target in fit space); back(pred, t) -> y; weight(t) or None
def _forms():
    lnI = lambda t: np.log(t["Ibar"])
    F = {}
    F["WM_Ibar_only_d4"] = ("WM", lambda t, r: (_mono([_std(lnI(t), lnI(r))], 4), np.log(t["WM"])),
                            lambda p, t: np.exp(p), None)
    F["WM_Ibar_only_d8"] = ("WM", lambda t, r: (_mono([_std(lnI(t), lnI(r))], 8), np.log(t["WM"])),
                            lambda p, t: np.exp(p), None)
    F["WM_jiang_chi2"] = ("WM", lambda t, r: (np.column_stack([t["chi"] ** (2 * j) * t["Ibar"] ** i
                                                               for j in range(3) for i in range(2)]), t["WM"] ** -2.0),
                          lambda p, t: np.where(p > 0, p, np.nan) ** -0.5, lambda t: t["WM"] ** 2)
    F["WM_jiang2_chi2"] = ("WM", lambda t, r: (np.column_stack([t["chi"] ** (2 * j) * t["Ibar"] ** i
                                                                for j in range(3) for i in range(3)]), t["WM"] ** -2.0),
                           lambda p, t: np.where(p > 0, p, np.nan) ** -0.5, lambda t: t["WM"] ** 2)
    for d in (3, 4):
        F[f"WM_logpoly{d}"] = ("WM", lambda t, r, d=d: (_mono([_std(lnI(t), lnI(r)), _std(t["chi"] ** 2, r["chi"] ** 2)], d),
                                                         np.log(t["WM"])), lambda p, t: np.exp(p), None)
    F["BE_BR16"] = ("BEM", lambda t, r: (np.column_stack([t["C"] * t["chi"] ** j for j in range(3)] +
                                                         [t["C"] ** 2 * t["chi"] ** j for j in range(3)]), t["BEM"]),
                    lambda p, t: p, lambda t: 1.0 / t["BEM"])
    F["BE_logpoly_C_chi"] = ("BEM", lambda t, r: (_mono([_std(np.log(t["C"]), np.log(r["C"])), _std(t["chi"], r["chi"])], 4),
                                                  np.log(t["BEM"])), lambda p, t: np.exp(p), None)
    F["BE_logpoly_Ibar_C"] = ("BEM", lambda t, r: (_mono([_std(lnI(t), lnI(r)), _std(np.log(t["C"]), np.log(r["C"]))], 4),
                                                   np.log(t["BEM"])), lambda p, t: np.exp(p), None)
    F["RpRe_C_sigma"] = ("Rp_Re", lambda t, r: (_mono([t["C"], t["sigma"]], 4), t["Rp_Re"]), lambda p, t: p, None)
    F["RpRe_TW_BE"] = ("Rp_Re", lambda t, r: (_mono([t["TW"], t["BEM"]], 4), t["Rp_Re"]), lambda p, t: p, None)
    return F


FORMS = _forms()


def fit_form(name, tr, ref=None):
    """Least-squares coefficients of a form on the train stars (weighted where the fit space is not
    already relative)."""
    _, design, _, weight = FORMS[name]
    ref = tr if ref is None else ref
    A, y = design(tr, ref)
    ok = np.isfinite(y) & np.isfinite(A).all(1)
    w = np.ones(ok.sum()) if weight is None else weight(_sub(tr, ok))
    coef, *_ = np.linalg.lstsq(A[ok] * w[:, None], y[ok] * w, rcond=None)
    return coef


def predict_form(name, coef, t, ref):
    dep, design, back, _ = FORMS[name]
    A, _ = design(t, ref)
    return back(A @ coef, t)


def _sub(t, sel):
    return {k: v[sel] for k, v in t.items()}


def rel_metrics(pred, true, u=None) -> dict:
    r = pred / true - 1.0
    ok = np.isfinite(r)

    def m(sel):
        a = np.abs(r[sel])
        if len(a) < 10:
            return None
        return {"robust": float(1.4826 * np.median(np.abs(r[sel] - np.median(r[sel])))),
                "bias": float(np.median(r[sel])), "rms": float(np.sqrt(np.mean(r[sel] ** 2))),
                "p99": float(np.quantile(a, 0.99)), "max": float(a.max()), "n": int(sel.sum())}
    out = {"all": m(ok)}
    if u is not None:
        out["bulk"] = m(ok & (u <= U_BULK + 1e-9))
        out["edge"] = m(ok & (u > U_BULK + 1e-9))
    return out


def published(t, u) -> dict:
    """Published relations on these stars (their coefficients, our data)."""
    out = {}
    p = BR16_ROT
    j = t["chi"]
    be = p["d1"] * (1 + p["a"] * j + p["b"] * j**2) * t["C"] + p["d2"] * (1 + p["g"] * j + p["e"] * j**2) * t["C"] ** 2
    out["BE_BR16_published"] = rel_metrics(be, t["BEM"], u)
    out["M0M_BR16_published"] = rel_metrics(1 + be, t["M0_M"], u)
    slow = np.isclose(u, U_FIRST)                      # slowest rotating row: closest to Jiang's static limit
    wm_j = np.sqrt(JIANG["a"] / np.where(t["Ibar"] > JIANG["b"], t["Ibar"] - JIANG["b"], np.nan))
    out["WM_Jiang_static_on_u0.2"] = rel_metrics(wm_j[slow], t["WM"][slow])
    return out


def _region_masks(data, stable):
    u = data.u
    rot = u >= U_FIRST - 1e-9
    return data.valid_mask & stable & rot[None, None, :], data.valid_mask & stable & (u == 0)[None, None, :], \
        data.valid_mask & (u == 1.0)[None, None, :]


def load_family(path, require_train=True):
    from src.data.frames import load_frames
    data = load_frames(path, require_train=require_train)
    with h5py.File(path, "r") as h:
        stable = h["stable_mask"][()]
    ln_ctov = np.log(data.eos_features[:, data.feature_names.index("C_TOV")].astype(float))
    return data, stable, ln_ctov


def run(frames_path, eval_paths=()) -> dict:
    data, stable, ln_ctov = load_family(frames_path)
    names = data.channel_names
    m2d, mstat, mkep = _region_masks(data, stable)
    tr, te = data.indices("train"), data.indices("test")
    sel = lambda m, idx: m & np.isin(np.arange(data.n_eos), idx)[:, None, None]
    m_tov = data.eos_features[:, data.feature_names.index("M_TOV")].astype(float)
    T_tr = star_table(data.frames, names, ln_ctov, sel(m2d, tr), m_tov)
    T_te = star_table(data.frames, names, ln_ctov, sel(m2d, te), m_tov)
    u_te = data.u[T_te["iu"]]
    res = {"frames": str(frames_path), "n_train_eos": len(tr), "n_test_eos": len(te),
           "n_train_stars": int(len(T_tr["k"])), "n_test_stars": int(len(T_te["k"])), "forms": {}, "published": {},
           "out_of_family": {}}
    coefs = {}
    for name in FORMS:
        coef = fit_form(name, T_tr)
        coefs[name] = coef
        dep = FORMS[name][0]
        res["forms"][name] = {"dependent": dep, "n_coef": int(len(coef)), "coef": coef.tolist(),
                              "test": rel_metrics(predict_form(name, coef, T_te, T_tr), T_te[dep], u_te),
                              "train": rel_metrics(predict_form(name, coef, T_tr, T_tr), T_tr[dep])["all"]}
        if dep == "BEM":                                # the same fit, as an error in M_0/M
            res["forms"][name]["test_M0M"] = rel_metrics(1 + predict_form(name, coef, T_te, T_tr), T_te["M0_M"], u_te)
    res["published"] = published(T_te, u_te)
    ok_j = T_te["Ibar"] > 12                            # Jiang's static fit has a pole at I_bar = 9.314
    slow = np.isclose(u_te, U_FIRST) & ok_j
    wm_j = np.sqrt(JIANG["a"] / (T_te["Ibar"][slow] - JIANG["b"]))
    res["published"]["WM_Jiang_static_on_u0.2_Ibar>12"] = rel_metrics(wm_j, T_te["WM"][slow])
    preds = {}
    res["wm_scan"] = scan_wm(T_tr, T_te, u_te, keep=preds)
    res["sun20"] = sun_comparison(T_tr, T_te, u_te, preds["lnWM(lnI, chi2) deg 6"])
    res["wm_structured"] = scan_structured(T_tr, T_te, u_te)
    res["ibar_reference"] = scan_reference(T_tr, T_te, u_te)
    x_te = data.x[T_te["ix"]]
    res["residual_profiles"] = {}
    for name in ("WM_logpoly4", "WM_Ibar_only_d4", "RpRe_TW_BE", "RpRe_C_sigma", "BE_logpoly_Ibar_C"):
        dep = FORMS[name][0]
        r = predict_form(name, coefs[name], T_te, T_tr) / T_te[dep] - 1
        prof = residual_profile(r, u_te, x_te, T_te["k"])
        prof["worst_eos"] = [[str(data.eos_ids[w[0]]), w[1], w[2]] for w in prof["worst_eos"]]
        res["residual_profiles"][name] = prof
    # static row: BR16 static BE/M(C)
    S = star_table(data.frames, names, ln_ctov, sel(mstat, te))
    be_s = BR16_STATIC["c1"] * S["C"] / (1 - BR16_STATIC["c2"] * S["C"])
    res["published"]["BE_BR16_static_published"] = rel_metrics(be_s, S["BEM"])
    # Kepler row: M Omega_K = k C^(3/2), and k(C) linear
    K_tr, K_te = (star_table(data.frames, names, ln_ctov, sel(mkep, idx)) for idx in (tr, te))
    lk = np.log(K_tr["MOmega"]) - 1.5 * np.log(K_tr["C"])
    k0 = float(np.exp(np.nanmedian(lk)))
    ok = np.isfinite(lk)
    c1 = np.polyfit(K_tr["C"][ok], np.exp(lk[ok]), 1)
    res["kepler"] = {"k_const": k0, "k_linear_in_C": c1.tolist(),
                     "test_k_const": rel_metrics(k0 * K_te["C"] ** 1.5, K_te["MOmega"]),
                     "test_k_linear": rel_metrics(np.polyval(c1, K_te["C"]) * K_te["C"] ** 1.5, K_te["MOmega"]),
                     "test_KM20_0.972": rel_metrics(KM20_K * K_te["C"] ** 1.5, K_te["MOmega"])}
    for p in eval_paths:
        res["out_of_family"][str(p)] = out_of_family(p, T_tr, T_te, u_te, coefs, k0)
    return res


def inside_range(t_ref, t, bin_key, val, n_bins=40, min_ref=20):
    """Stars of t whose val(t) lies within the min..max of val(t_ref) in the same bin of t[bin_key]
    (bins with fewer than min_ref reference stars count as outside)."""
    a_ref, a = t_ref[bin_key], t[bin_key]
    edges = np.linspace(min(np.nanmin(a_ref), np.nanmin(a)), max(np.nanmax(a_ref), np.nanmax(a)) + 1e-12, n_bins + 1)
    br, bt = np.digitize(a_ref, edges), np.digitize(a, edges)
    vr, vt = val(t_ref), val(t)
    out = np.zeros(len(a), bool)
    for b in np.unique(bt):
        s = (br == b) & np.isfinite(vr)
        if s.sum() < min_ref:
            continue
        st = bt == b
        out[st] = (vt[st] >= vr[s].min()) & (vt[st] <= vr[s].max())
    return out


def _cat(a, b):
    return {k: np.concatenate([a[k], b[k]]) for k in a if k in b}


def out_of_family(path, T_tr, T_te, u_te, coefs, k_kep, seed=0) -> dict:
    """Another EOS family (every EOS in it unseen), three ways, so that a shifted relation and a wider
    one can be told apart:
      transfer  the EOS/106 train fits applied to all of its EOS (the out-of-family test proper);
      own       refitted on a random half of its EOS, scored on the other half (its own scatter);
      joint     fitted on EOS/106 train + that half, scored on the other half and on EOS/106 test
                (does one relation serve both families?).
    'transfer' is also given on the same half, so that the three are on identical stars."""
    d2, st2, lc2 = load_family(path, require_train=False)
    m2, _, mk2 = _region_masks(d2, st2)
    mt2 = d2.eos_features[:, d2.feature_names.index("M_TOV")].astype(float)
    T2 = star_table(d2.frames, d2.channel_names, lc2, m2, mt2)
    u2 = d2.u[T2["iu"]]
    o = {"n_eos": int(d2.n_eos), "n_stars": int(len(T2["k"])),
         "forms": {n: rel_metrics(predict_form(n, coefs[n], T2, T_tr), T2[FORMS[n][0]], u2) for n in FORMS},
         "published": published(T2, u2)}
    keep = {}
    o["wm_scan"] = scan_wm(T_tr, T2, u2, keep=keep)
    o["wm_structured"] = scan_structured(T_tr, T2, u2)
    o["ibar_reference"] = scan_reference(T_tr, T2, u2)
    o["sun20"] = sun_comparison(T_tr, T2, u2, keep["lnWM(lnI, chi2) deg 6"])
    x2 = d2.x[T2["ix"]]
    o["residual_profiles"] = {}
    for name, r in (("lnWM(lnI, chi2) deg 6", keep["lnWM(lnI, chi2) deg 6"] / T2["WM"] - 1),
                    ("WM_Ibar_only_d4", predict_form("WM_Ibar_only_d4", coefs["WM_Ibar_only_d4"], T2, T_tr) / T2["WM"] - 1)):
        prof = residual_profile(r, u2, x2, T2["k"])
        prof["worst_eos"] = [[str(d2.eos_ids[w[0]]), w[1], w[2]] for w in prof["worst_eos"]]
        o["residual_profiles"][name] = prof
    # the transfer within the range the EOS/106 fits saw (outside it the polynomials extrapolate)
    inside_wm = inside_range(T_tr, T2, "chi", lambda t: np.log(t["Ibar"]))
    inside_ic = inside_range(T_tr, T2, "chi", lambda t: np.log(t["C"]))
    o["inside_train_range"] = {
        "rule": "per chi bin (40 bins), the second input within the EOS/106 train min..max of that bin",
        "fraction_chi_lnIbar": float(inside_wm.mean()), "fraction_chi_lnC": float(inside_ic.mean()),
        "lnWM(lnI, chi2) deg 6": rel_metrics(keep["lnWM(lnI, chi2) deg 6"][inside_wm], T2["WM"][inside_wm], u2[inside_wm]),
        "lnWM(lnI, chi2) deg 6, outside": rel_metrics(keep["lnWM(lnI, chi2) deg 6"][~inside_wm], T2["WM"][~inside_wm]),
        "WM_Ibar_only_d4": rel_metrics(predict_form("WM_Ibar_only_d4", coefs["WM_Ibar_only_d4"], _sub(T2, inside_wm), T_tr),
                                       T2["WM"][inside_wm], u2[inside_wm]),
        "lnIbar(lnC, chi) deg 6": scan_reference(T_tr, _sub(T2, inside_ic), u2[inside_ic], degrees=(6,))["lnIbar(lnC, chi) deg 6"],
        "Ibar range": {"train": [float(np.nanmin(T_tr["Ibar"])), float(np.nanmax(T_tr["Ibar"]))],
                       "other": [float(np.nanmin(T2["Ibar"])), float(np.nanmax(T2["Ibar"]))]}}
    perm = np.random.default_rng(seed).permutation(d2.n_eos)
    inA = np.isin(T2["k"], perm[: d2.n_eos // 2])
    TA, TB = _sub(T2, inA), _sub(T2, ~inA)
    uB = d2.u[TB["iu"]]
    TJ = _cat(T_tr, TA)
    deg_wm, deg_i = (4, 6), (6, 8)
    o["half_split"] = {"seed": seed, "n_eos_fit": int(d2.n_eos // 2), "n_eos_score": int(d2.n_eos - d2.n_eos // 2)}
    for tag, Tfit in (("transfer", T_tr), ("own", TA), ("joint", TJ)):
        o["half_split"][tag] = {"wm_scan": scan_wm(Tfit, TB, uB, degrees=deg_wm),
                                "ibar_reference": scan_reference(Tfit, TB, uB, degrees=deg_i)}
    o["half_split"]["joint_on_eos106_test"] = {"wm_scan": scan_wm(TJ, T_te, u_te, degrees=deg_wm),
                                               "ibar_reference": scan_reference(TJ, T_te, u_te, degrees=deg_i)}
    K2 = star_table(d2.frames, d2.channel_names, lc2, mk2)
    o["kepler"] = {"k_const_eos106": rel_metrics(k_kep * K2["C"] ** 1.5, K2["MOmega"]),
                   "KM20_0.972": rel_metrics(KM20_K * K2["C"] ** 1.5, K2["MOmega"])}
    return o


# --- W/M(I_bar, chi): which chart and how many coefficients, and where the large errors sit -------------
WM_CHARTS = {
    # name: (inputs(t), fitted target(t), back to W/M(pred, t))
    "lnWM(lnI, chi2)": (lambda t: [np.log(t["Ibar"]), t["chi"] ** 2], lambda t: np.log(t["WM"]), lambda p, t: np.exp(p)),
    "lnWM(lnI, lnchi)": (lambda t: [np.log(t["Ibar"]), np.log(t["chi"])], lambda t: np.log(t["WM"]), lambda p, t: np.exp(p)),
    "lnWM(1/I, chi2)": (lambda t: [1.0 / t["Ibar"], t["chi"] ** 2], lambda t: np.log(t["WM"]), lambda p, t: np.exp(p)),
    # the search's chart: ln chi(ln I_bar, ln T/W), mapped back to W/M = chi^2/(2 I_bar T/W)
    "lnchi(lnI, lnTW)": (lambda t: [np.log(t["Ibar"]), np.log(t["TW"])], lambda t: np.log(t["chi"]),
                         lambda p, t: np.exp(2 * p) / (2 * t["Ibar"] * t["TW"])),
}


def scan_wm(T_tr, T_te, u_te, degrees=(2, 3, 4, 5, 6, 8), keep=None) -> dict:
    """keep: optional dict that receives the W/M predictions of every chart and degree (by name)."""
    out = {}
    for chart, (inp, tgt, back) in WM_CHARTS.items():
        Xtr, Xte = inp(T_tr), inp(T_te)
        mu = [x.mean() for x in Xtr]
        sd = [x.std() for x in Xtr]
        z = lambda X: [(x - m) / s for x, m, s in zip(X, mu, sd)]
        ytr = tgt(T_tr)
        for d in degrees:
            A = _mono(z(Xtr), d)
            ok = np.isfinite(ytr) & np.isfinite(A).all(1)
            coef, *_ = np.linalg.lstsq(A[ok], ytr[ok], rcond=None)
            pred = back(_mono(z(Xte), d) @ coef, T_te)
            out[f"{chart} deg {d}"] = {"n_coef": int(A.shape[1]), **rel_metrics(pred, T_te["WM"], u_te)}
            if keep is not None:
                keep[f"{chart} deg {d}"] = pred
    return out


SUN20_A = (3.013, -1.515, 0.6256, -0.1361, 0.0107)     # log10[(|E_g|/M)^-2] = sum A_n x^n, x = M/chi in M_sun


def sun_comparison(T_tr, T_te, u_te, wm_pred_te) -> dict:
    """Sun, Wen & Wang 2020: one variable x = M/chi (M in M_sun), |E_g| = M_p - M = W - T, fitted as
    log10[(|E_g|/M)^-2] = poly4(x) over 0.1 <= x <= 5 M_sun. Their coefficients, their form refitted on
    our train stars, and our two-variable W/M(I_bar, chi) mapped to |E_g|/M = W/M - chi^2/(2 I_bar)."""
    eg = lambda t: t["WM"] - t["chi"] ** 2 / (2 * t["Ibar"])
    x = lambda t: t["M_sun"] / t["chi"]
    out = {}
    rng_te = (x(T_te) >= 0.1) & (x(T_te) <= 5.0)
    Y = np.polyval(SUN20_A[::-1], x(T_te))
    out["published, 0.1 <= x <= 5"] = rel_metrics((10 ** Y) ** -0.5 * np.where(rng_te, 1, np.nan), eg(T_te), u_te)
    rng_tr = (x(T_tr) >= 0.1) & (x(T_tr) <= 5.0)
    yt = np.log10(eg(T_tr) ** -2.0)
    ok = rng_tr & np.isfinite(yt)
    for d in (4, 8):
        c = np.polyfit(x(T_tr)[ok], yt[ok], d)
        pred = (10 ** np.polyval(c, x(T_te))) ** -0.5
        out[f"Sun form refitted (deg {d}), 0.1 <= x <= 5"] = rel_metrics(np.where(rng_te, pred, np.nan), eg(T_te), u_te)
    pred2 = wm_pred_te - T_te["chi"] ** 2 / (2 * T_te["Ibar"])
    out["ours: W/M(Ibar, chi) deg 6, as |E_g|/M, 0.1 <= x <= 5"] = rel_metrics(np.where(rng_te, pred2, np.nan), eg(T_te), u_te)
    out["ours: W/M(Ibar, chi) deg 6, as |E_g|/M, all stars"] = rel_metrics(pred2, eg(T_te), u_te)
    out["fraction of test stars with 0.1 <= x <= 5"] = float(np.mean(rng_te))
    return out


def scan_structured(T_tr, T_te, u_te, shapes=((3, 2), (4, 2), (4, 3), (5, 3), (6, 3))) -> dict:
    """ln W/M = sum_{i<=a, j<=b} c_ij X^i chi^(2j), X = standardised ln I_bar: a polynomial in chi^2 whose
    coefficients depend on I_bar, so chi = 0 gives a static relation W/M(I_bar) (compared with Jiang et al.)."""
    lnI_tr, lnI_te = np.log(T_tr["Ibar"]), np.log(T_te["Ibar"])
    mu, sd = lnI_tr.mean(), lnI_tr.std()
    T = lambda lnI, chi, a, b: np.stack([((lnI - mu) / sd) ** i * chi ** (2 * j) for j in range(b + 1) for i in range(a + 1)], 1)
    Ig = np.array([6.0, 8.0, 10.0, 12.0, 15.0, 20.0, 25.0])
    out = {}
    for a, b in shapes:
        A = T(lnI_tr, T_tr["chi"], a, b)
        y = np.log(T_tr["WM"])
        ok = np.isfinite(y) & np.isfinite(A).all(1)
        coef, *_ = np.linalg.lstsq(A[ok], y[ok], rcond=None)
        pred = np.exp(T(lnI_te, T_te["chi"], a, b) @ coef)
        static = np.exp(T(np.log(Ig), np.zeros_like(Ig), a, b) @ coef)
        jiang = np.sqrt(JIANG["a"] / np.where(Ig > JIANG["b"], Ig - JIANG["b"], np.nan))
        out[f"lnWM = sum (lnI)^i chi^2j, i<={a}, j<={b}"] = {
            "n_coef": int(A.shape[1]), **rel_metrics(pred, T_te["WM"], u_te), "coef": coef.tolist(),
            "lnI_mean_sd": [float(mu), float(sd)],
            "static_limit": {"Ibar": Ig.tolist(), "WM_ours_chi0": static.tolist(), "WM_Jiang": jiang.tolist()}}
    return out


def scan_reference(T_tr, T_te, u_te, degrees=(4, 6, 8)) -> dict:
    """BR16's I_bar(C, chi) with the same machinery: ln I_bar = poly(ln C, chi), total degree d."""
    out = {}
    X = lambda t: [np.log(t["C"]), t["chi"]]
    Xtr, Xte = X(T_tr), X(T_te)
    mu, sd = [x.mean() for x in Xtr], [x.std() for x in Xtr]
    z = lambda Xs: [(x - m) / s for x, m, s in zip(Xs, mu, sd)]
    for d in degrees:
        A = _mono(z(Xtr), d)
        y = np.log(T_tr["Ibar"])
        ok = np.isfinite(y) & np.isfinite(A).all(1)
        coef, *_ = np.linalg.lstsq(A[ok], y[ok], rcond=None)
        out[f"lnIbar(lnC, chi) deg {d}"] = {"n_coef": int(A.shape[1]),
                                            **rel_metrics(np.exp(_mono(z(Xte), d) @ coef), T_te["Ibar"], u_te)}
    return out


def residual_profile(r, u, x, k):
    """Where the relative errors sit: robust sigma and max by u row and by x band, and the worst EOS."""
    prof = {"by_u": [], "by_x": [], "worst_eos": []}
    for uu in np.unique(u):
        s = (u == uu) & np.isfinite(r)
        if s.sum() >= 10:
            prof["by_u"].append([float(uu), float(1.4826 * np.median(np.abs(r[s] - np.median(r[s])))), float(np.abs(r[s]).max())])
    for lo, hi in ((0.3, 0.5), (0.5, 0.7), (0.7, 0.9), (0.9, 1.31)):
        s = (x >= lo) & (x < hi) & np.isfinite(r)
        if s.sum() >= 10:
            prof["by_x"].append([lo, hi, float(1.4826 * np.median(np.abs(r[s] - np.median(r[s])))), float(np.abs(r[s]).max())])
    worst = sorted({int(kk) for kk in k}, key=lambda kk: -np.nanmax(np.abs(r[k == kk])))[:5]
    prof["worst_eos"] = [[kk, float(np.nanmax(np.abs(r[k == kk]))), float(np.nanmedian(np.abs(r[k == kk])))] for kk in worst]
    return prof


def _fmt(m):
    if not m:
        return "—"
    return f"{100 * m['robust']:.3f} / {100 * m['p99']:.2f} / {100 * m['max']:.2f}"


def report(res: dict, out: Path) -> str:
    L = [f"# Closed forms on RNS frames: `{Path(res['frames']).name}`\n",
         f"- fitted on {res['n_train_eos']} train EOS ({res['n_train_stars']} stars), scored on {res['n_test_eos']} "
         f"test EOS ({res['n_test_stars']} stable stars, 0.2 ≤ u ≤ 1)\n",
         "Relative error of the dependent quantity, in %: robust σ / p99 / max.\n",
         "| form | dependent | coefficients | all | bulk (u ≤ 0.95) | edge (u > 0.95) | train robust σ |",
         "|---|---|---|---|---|---|---|"]
    for n, f in res["forms"].items():
        L.append(f"| {n} | {f['dependent']} | {f['n_coef']} | {_fmt(f['test']['all'])} | {_fmt(f['test']['bulk'])} | "
                 f"{_fmt(f['test']['edge'])} | {100 * f['train']['robust']:.3f} |")
        if "test_M0M" in f:
            L.append(f"| ↳ as M₀/M | M0_M | | {_fmt(f['test_M0M']['all'])} | {_fmt(f['test_M0M']['bulk'])} | "
                     f"{_fmt(f['test_M0M']['edge'])} | |")
    L += ["", "Published relations (their coefficients) on the same test stars:\n", "| relation | all | bulk | edge |",
          "|---|---|---|---|"]
    for n, m in res["published"].items():
        L.append(f"| {n} | {_fmt(m.get('all'))} | {_fmt(m.get('bulk'))} | {_fmt(m.get('edge'))} |")
    k = res["kepler"]
    L += ["", f"Kepler row: M Ω_K = k C^(3/2) with k = {k['k_const']:.4f} (train median): {_fmt(k['test_k_const']['all'])}; "
          f"k linear in C: {_fmt(k['test_k_linear']['all'])}; published k = 0.972: {_fmt(k['test_KM20_0.972']['all'])} "
          f"(bias {100 * k['test_KM20_0.972']['all']['bias']:+.2f} %)\n"]
    L += ["## W/M(Ī, χ): chart and degree scan (test EOS; robust σ / p99 / max in %)\n",
          "| chart, degree | coefficients | all | bulk | edge |", "|---|---|---|---|---|"]
    for n, m in res.get("wm_scan", {}).items():
        L.append(f"| {n} | {m['n_coef']} | {_fmt(m['all'])} | {_fmt(m['bulk'])} | {_fmt(m['edge'])} |")
    L += ["", "Structured form, a polynomial in χ² with Ī-dependent coefficients (χ = 0: a static W/M(Ī)):\n",
          "| form | coefficients | all | bulk | edge |", "|---|---|---|---|---|"]
    for n, m in res.get("wm_structured", {}).items():
        L.append(f"| {n} | {m['n_coef']} | {_fmt(m['all'])} | {_fmt(m['bulk'])} | {_fmt(m['edge'])} |")
    for n, m in res.get("wm_structured", {}).items():
        sl = m["static_limit"]
        L.append(f"\nstatic limit of `{n}`: Ī = " + ", ".join(
            f"{i:g}: ours {w:.4f} / Jiang {j:.4f}" for i, w, j in zip(sl["Ibar"], sl["WM_ours_chi0"], sl["WM_Jiang"])))
    if "sun20" in res:
        L += ["", f"Sun, Wen & Wang 2020, |E_g|/M = (W − T)/M against x = M/χ (M in M☉); "
              f"{100 * res['sun20']['fraction of test stars with 0.1 <= x <= 5']:.0f} % of test stars lie in their range:\n",
              "| form | all | bulk | edge |", "|---|---|---|---|"]
        for n, m in res["sun20"].items():
            if isinstance(m, dict):
                L.append(f"| {n} | {_fmt(m['all'])} | {_fmt(m['bulk'])} | {_fmt(m['edge'])} |")
    L += ["", "Reference with the same machinery, BR16's Ī(C, χ) (error in Ī):\n",
          "| form | coefficients | all | bulk | edge |", "|---|---|---|---|---|"]
    for n, m in res.get("ibar_reference", {}).items():
        L.append(f"| {n} | {m['n_coef']} | {_fmt(m['all'])} | {_fmt(m['bulk'])} | {_fmt(m['edge'])} |")
    L.append("")
    for n, prof in res.get("residual_profiles", {}).items():
        L += [f"### Residual profile: {n}\n",
              "by u (robust σ / max, %): " + ", ".join(f"{u:.2f}: {100 * a:.2f}/{100 * b:.1f}" for u, a, b in prof["by_u"]),
              "\nby x: " + ", ".join(f"[{lo}, {hi}): {100 * a:.2f}/{100 * b:.1f}" for lo, hi, a, b in prof["by_x"]),
              "\nworst EOS (max %, median |r| %): " + ", ".join(f"{e} {100 * a:.1f}/{100 * b:.2f}" for e, a, b in prof["worst_eos"]), ""]
    for p, o in res["out_of_family"].items():
        L += report_out_of_family(p, o, res)
    text = "\n".join(L) + "\n"
    (out / "closed_forms.md").write_text(text)
    return text


def report_out_of_family(p, o, res) -> list:
    """Markdown lines of one out-of-family block (out_of_family()), with the in-family numbers alongside."""
    L = [f"## Out of family: `{Path(p).name}` ({o['n_eos']} EOS, {o['n_stars']} stable stars, every EOS unseen)\n",
         "Transfer: EOS/106 train fits applied unchanged (robust σ / p99 / max in %; in-family = EOS/106 test).\n",
         "| form | in-family all | out of family all | bulk | edge | bias (all) |", "|---|---|---|---|---|---|"]
    rows = [(n, res["forms"][n]["test"], m) for n, m in o["forms"].items()]
    rows += [(n, res["wm_scan"].get(n), m) for n, m in o["wm_scan"].items() if n.startswith("lnWM(lnI, chi2)")]
    rows += [(n, res["ibar_reference"].get(n), m) for n, m in o["ibar_reference"].items()]
    for n, ref, m in rows:
        ref_all = ref.get("all") if ref else None
        bias = f"{100 * m['all']['bias']:+.3f}" if m.get("all") else "—"
        L.append(f"| {n} | {_fmt(ref_all)} | {_fmt(m.get('all'))} | {_fmt(m.get('bulk'))} | {_fmt(m.get('edge'))} | {bias} |")
    for n, m in o["published"].items():
        L.append(f"| {n} (published) | {_fmt(res['published'].get(n, {}).get('all'))} | {_fmt(m.get('all'))} | "
                 f"{_fmt(m.get('bulk'))} | {_fmt(m.get('edge'))} | |")
    for n, m in o.get("sun20", {}).items():
        if isinstance(m, dict):
            L.append(f"| Sun 2020: {n} | {_fmt(res['sun20'].get(n, {}).get('all'))} | {_fmt(m.get('all'))} | "
                     f"{_fmt(m.get('bulk'))} | {_fmt(m.get('edge'))} | |")
    ins = o.get("inside_train_range")
    if ins:
        L += ["", f"Within the EOS/106 train range ({ins['rule']}): {100 * ins['fraction_chi_lnIbar']:.1f} % of the stars "
              f"in (χ, ln Ī), {100 * ins['fraction_chi_lnC']:.1f} % in (χ, ln C); Ī {ins['Ibar range']['train'][0]:.2f}–"
              f"{ins['Ibar range']['train'][1]:.1f} in EOS/106 train, {ins['Ibar range']['other'][0]:.2f}–"
              f"{ins['Ibar range']['other'][1]:.1f} here.\n", "| form | inside: all | bulk | edge | bias |", "|---|---|---|---|---|"]
        for n in ("lnWM(lnI, chi2) deg 6", "WM_Ibar_only_d4", "lnIbar(lnC, chi) deg 6"):
            m = ins[n]
            L.append(f"| {n} | {_fmt(m['all'])} | {_fmt(m.get('bulk'))} | {_fmt(m.get('edge'))} | {100 * m['all']['bias']:+.3f} |")
        m = ins["lnWM(lnI, chi2) deg 6, outside"]["all"]
        L.append(f"| lnWM(lnI, chi2) deg 6, the stars outside | {_fmt(m)} | | | {100 * m['bias']:+.3f} |")
    k = o["kepler"]
    L += ["", f"Kepler row, M Ω_K = k C^(3/2): EOS/106 k: {_fmt(k['k_const_eos106']['all'])} "
          f"(bias {100 * k['k_const_eos106']['all']['bias']:+.2f} %); k = 0.972: {_fmt(k['KM20_0.972']['all'])}\n"]
    h = o["half_split"]
    L += [f"Shifted or wider? Scored on the same {h['n_eos_score']} EOS (a random half, seed {h['seed']}): "
          f"transfer = EOS/106 train fit; own = refitted on the other {h['n_eos_fit']} EOS of this family; "
          "joint = EOS/106 train + those EOS (also scored on EOS/106 test).\n",
          "| relation | transfer | own | joint | joint on EOS/106 test |", "|---|---|---|---|---|"]
    for key in ("wm_scan", "ibar_reference"):
        for n in h["own"][key]:
            L.append(f"| {n} | {_fmt(h['transfer'][key][n]['all'])} | {_fmt(h['own'][key][n]['all'])} | "
                     f"{_fmt(h['joint'][key][n]['all'])} | {_fmt(h['joint_on_eos106_test'][key][n]['all'])} |")
    L.append("")
    for n, prof in o.get("residual_profiles", {}).items():
        L += [f"### Out of family, residual profile: {n}\n",
              "by u (robust σ / max, %): " + ", ".join(f"{u:.2f}: {100 * a:.2f}/{100 * b:.1f}" for u, a, b in prof["by_u"]),
              "\nby x: " + ", ".join(f"[{lo}, {hi}): {100 * a:.2f}/{100 * b:.1f}" for lo, hi, a, b in prof["by_x"]),
              "\nworst EOS (max %, median |r| %): " + ", ".join(f"{e} {100 * a:.1f}/{100 * b:.2f}" for e, a, b in prof["worst_eos"]), ""]
    return L


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frames", required=True)
    ap.add_argument("--eval-frames", nargs="*", default=[])
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    res = run(a.frames, a.eval_frames)
    (a.out / "closed_forms.json").write_text(json.dumps(res, indent=1))
    print(report(res, a.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

