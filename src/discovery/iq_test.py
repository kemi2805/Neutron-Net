"""The I-Q tests: which third observable makes the Ibar-Qbar relation of rotating stars universal?

    python -m src.discovery.iq_test RUN_DIR [--deg 12] [--out DIR] [--device cpu]

RUN_DIR is a decoder trained on frames with the Q_bar channel (schema 3). Three triples on the 2-D
domain, scored on the stable rotating stars of the test EOS with u >= U_MIN["Qbar"] (RNS resolves Q_bar
there):

    {Ibar, Qbar, chi}     universal at fixed spin (Chakrabarti et al. 2014; Pappas & Apostolatos 2014)
    {Ibar, Qbar, MOmega}  the SAME surface in other coordinates (MOmega = chi/Ibar exactly), so it must
                          score like the first; with Qbar dependent, both hold (Ibar, chi) fixed and the
                          scatter is identical star by star. A check of the method, not a second test.
    {Ibar, Qbar, f}       f = Omega/2pi in Hz, a dimensional frequency (Doneva et al. 2014: not universal
                          across EOSs at fixed f, up to 15 % at 800 Hz).

f needs the EOS's mass scale: f = F0 MOmega / M[M_sun] with M = (M/M_TOV) M_TOV and
F0 = c^3 / (2 pi G M_sun) = 32.3 kHz. The frames do not carry that scale: they are normalised by
M_TOV and R_TOV, and rescaling an EOS (p, e -> lambda p, lambda e) changes M_TOV but no frame. So
ln M_TOV is not a function of the code (a quadratic head on the codes reaches R^2 ~ 0.6 on pqcd, against
0.9-0.99 for the dimensionless C_TOV), and the EOS gets one more coordinate: s = ln M_TOV, appended to
z with the population covariance of (z, s) over the train EOS. Dimensionless observables do not
depend on s; d ln f / d s = -1. A test EOS's s is its own M_TOV, as its z is its own fitted code.

For each triple and each member as the dependent: the latent scatter (median over the stars where
that member is resolvable), the model-free robust sigma (degree-`deg` polynomial fitted on the train
EOS's RNS stars, scored on the test EOS's) and the decoder floor (RMS reconstruction error of the
member at the scored stars). Model-free residuals of Ibar at fixed (Qbar, f) and at fixed (Qbar, chi)
are also reported in bands of f and of chi, the form in which the papers state the result.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import numpy as np

from src.discovery.baseline import fit_relation, poly_fit_predict
from src.discovery.observables import U_MIN
from src.discovery.score import observable_logs, sqrtm_psd, triple_score
from src.discovery.search import N_MIN, _data_logs, fit_ctov_head, rotating_rows

F0_HZ = 2.99792458e8 ** 3 / (6.67430e-11 * 1.98841e30) / (2 * np.pi)      # c^3/(2 pi G M_sun) = 32.3 kHz
TRIPLES = {"chi": ("Ibar", "Qbar", "chi"), "MOmega": ("Ibar", "Qbar", "MOmega"), "f": ("Ibar", "Qbar", "f")}
F_BANDS = (0, 300, 600, 900, 1200, 1e9)                                  # Hz
CHI_BANDS = (0, 0.2, 0.3, 0.4, 0.5, 0.6, 1.0)


def ln_f_hz(ln_momega, ln_m_over_mtov, ln_mtov):
    """ln of the rotation frequency in Hz from ln(M Omega), ln(M/M_TOV) and ln(M_TOV / M_sun)."""
    return ln_momega - ln_m_over_mtov - ln_mtov + np.log(F0_HZ)


def _robust(r):
    r = r[np.isfinite(r)]
    return float(1.4826 * np.median(np.abs(r - np.median(r)))) if len(r) > 10 else float("nan")


def run(rep, frames_path: str, deg: int = 12, cap: int = 400_000) -> dict:
    data = rep.data
    with h5py.File(frames_path, "r") as h:
        stable = h["stable_mask"][()].astype(bool)
    names = rep.channel_names
    if "Q_bar" not in names:
        raise ValueError("frames have no Q_bar channel (schema 3 needed)")
    feat = data.feature_names
    ln_ctov = np.log(data.eos_features[:, feat.index("C_TOV")].astype(float))
    ln_mtov = np.log(data.eos_features[:, feat.index("M_TOV")].astype(float))
    pos = {e: i for i, e in enumerate(data.eos_ids)}
    tr = np.array([pos[e] for e in rep.train_ids])
    te = np.array([pos[e] for e in rep.test_ids])
    Z, Zte = rep.Z, rep.Zte
    Sh = sqrtm_psd(np.cov(np.column_stack([Z, ln_mtov[tr]]), rowvar=False))     # code + scale s = ln M_TOV
    heads = {}                     # diagnostic only: how much of each EOS constant the code determines
    for key, lnc in (("C_TOV", ln_ctov), ("M_TOV", ln_mtov)):
        f, _, cv = fit_ctov_head(Z, lnc[tr])
        heads[key] = {"cv_r2_train": cv, "r2_test": float(1 - np.var(lnc[te] - f(Zte)) / np.var(lnc[te]))}

    u = data.u
    M = stable & data.valid_mask & (rotating_rows(u) & (u >= U_MIN["Qbar"] - 1e-9))[None, None, :]
    k, ix, iu = np.nonzero(M[te])
    vals, J = rep.log_jacobians(k, ix, iu)
    base = ["Ibar", "Qbar", "chi", "MOmega", "M"]                 # none of them needs C_TOV
    zero = np.zeros(len(k))
    L = observable_logs(vals, J, names, zero, np.zeros((len(k), Z.shape[1])), base)
    L = {n: (ly, np.column_stack([Jy, zero])) for n, (ly, Jy) in L.items()}   # d/ds = 0
    Jf = L["MOmega"][1] - L["M"][1]
    Jf[:, -1] = -1.0
    L["f"] = (ln_f_hz(L["MOmega"][0], L["M"][0], ln_mtov[te[k]]), Jf)

    # RNS (true) logs of the same observables, every EOS
    T = _data_logs(data.frames, names, np.arange(data.n_eos), ln_ctov)
    T["f"] = ln_f_hz(T["MOmega"], T["M"], ln_mtov[:, None, None])
    true_te = {n: T[n][te[k], ix, iu] for n in L}
    floor = {n: float(np.sqrt(np.nanmean((L[n][0] - true_te[n]) ** 2))) for n in L}
    floor_robust = {n: _robust(L[n][0] - true_te[n]) for n in L}
    kt, ixt, iut = np.nonzero(M[tr])
    st = max(1, len(kt) // cap + 1)
    kt, ixt, iut = kt[::st], ixt[::st], iut[::st]
    true_tr = {n: T[n][tr[kt], ixt, iut] for n in L}

    res = {"run": rep.label, "frames": str(frames_path), "deg": deg, "n_test_eos": int(len(te)),
           "n_stars": int(len(k)), "u_min": U_MIN["Qbar"], "f0_hz": F0_HZ,
           "heads": {key: {kk: v for kk, v in h.items() if kk in ("cv_r2_train", "r2_test")} for key, h in heads.items()},
           "floor": floor, "floor_robust": floor_robust, "triples": {}}
    for key, S in TRIPLES.items():
        sc = triple_score([L[n][1] for n in S], Sh)
        good = np.isfinite(sc["disp"]) & (sc["sv_ratio"] > 1e-3)
        for n in S:                                       # only where the RNS data define every member
            good &= np.isfinite(true_te[n])
        rows = {}
        for i, dep in enumerate(S):
            rb = good & (sc["n_abs"][:, i] >= N_MIN)
            others = [n for n in S if n != dep]
            mf = fit_relation(true_tr[dep], np.column_stack([true_tr[o] for o in others]),
                              true_te[dep], np.column_stack([true_te[o] for o in others]), deg)
            rows[dep] = {"latent_scatter": float(np.nanmedian(sc["scatter"][rb, i])) if rb.sum() > 10 else None,
                         "latent_p90": float(np.nanquantile(sc["scatter"][rb, i], 0.9)) if rb.sum() > 10 else None,
                         "resolvable_frac": float(rb.mean()), "model_free": 1.4826 * mf["test_median_abs"],
                         "model_free_rms": mf["test_rms"], "model_free_p95": mf["test_p95"],
                         "fit_floor_train": 1.4826 * mf["train_median_abs"], "decoder_floor": floor[dep],
                         "decoder_floor_robust": floor_robust[dep]}
        res["triples"][key] = {"subset": list(S), "members": rows,
                               "sv_ratio_median": float(np.nanmedian(sc["sv_ratio"])),
                               "latent_disp_median": float(np.nanmedian(sc["disp"][good]))}

    # the papers' form: Ibar at fixed (Qbar, third), model-free, in bands of the third
    bands = {}
    for key, edges, xval in (("f", F_BANDS, np.exp(true_te["f"])), ("chi", CHI_BANDS, np.exp(true_te["chi"]))):
        pred = poly_fit_predict(true_tr["Ibar"], np.column_stack([true_tr["Qbar"], true_tr[key]]),
                                np.column_stack([true_te["Qbar"], true_te[key]]), deg)
        r = true_te["Ibar"] - pred
        rows = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            s = (xval >= lo) & (xval < hi) & np.isfinite(r)
            if s.sum() > 10:
                rows.append({"lo": float(lo), "hi": float(hi), "n": int(s.sum()), "robust": _robust(r[s]),
                             "p95": float(np.quantile(np.abs(r[s]), 0.95)), "max": float(np.abs(r[s]).max())})
        bands[key] = rows
    res["bands"] = bands
    fhz = np.exp(true_te["f"])
    res["f_range_hz"] = [float(np.nanmin(fhz)), float(np.nanmedian(fhz)), float(np.nanmax(fhz))]
    return res


def report(res: dict) -> str:
    p = lambda v: "—" if v is None else f"{100 * v:.3f}"
    L = [f"# I-Q tests: `{res['run']}`", "",
         f"- {res['n_test_eos']} test EOS, {res['n_stars']} stable rotating stars with u >= {res['u_min']}; "
         f"model-free degree {res['deg']}; f = {res['f_range_hz'][0]:.0f}–{res['f_range_hz'][2]:.0f} Hz "
         f"(median {res['f_range_hz'][1]:.0f})",
         "- how much the code fixes each EOS constant (quadratic head, R² on test EOS): " +
         ", ".join(f"ln {k} {v['r2_test']:.4f}" for k, v in res["heads"].items()) + "; s = ln M_TOV enters as a coordinate",
         "", "Scatter of the dependent member at fixed other two (relative, %); decoder floor RMS / robust:", "",
         "| triple | dependent | latent | latent p90 | resolvable | model-free | model-free p95 | decoder floor |",
         "|---|---|---|---|---|---|---|---|"]
    for key, t in res["triples"].items():
        for dep, r in t["members"].items():
            L.append(f"| {', '.join(t['subset'])} | {dep} | {p(r['latent_scatter'])} | {p(r['latent_p90'])} | "
                     f"{r['resolvable_frac']:.2f} | {p(r['model_free'])} | {p(r['model_free_p95'])} | "
                     f"{p(r['decoder_floor'])} / {p(r['decoder_floor_robust'])} |")
    for key, unit in (("f", "Hz"), ("chi", "")):
        L += ["", f"Ibar at fixed (Qbar, {key}), model-free on RNS stars, by {key} (robust σ / p95 / max, %):", "",
              f"| {key} {unit} | stars | robust σ | p95 | max |", "|---|---|---|---|---|"]
        for b in res["bands"][key]:
            hi = "∞" if b["hi"] > 1e8 else f"{b['hi']:g}"
            L.append(f"| {b['lo']:g}–{hi} | {b['n']} | {100 * b['robust']:.3f} | {100 * b['p95']:.2f} | {100 * b['max']:.2f} |")
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", type=Path)
    ap.add_argument("--frames")
    ap.add_argument("--deg", type=int, default=12)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--family", help="one family of a multi-family run (EOS ids FAMILY_...)")
    a = ap.parse_args(argv)
    from src.data.frames import load_frames
    from src.discovery.representations import DecoderRep
    from src.train import load_model
    frames = a.frames or load_model(a.run / "last.pt")[1]["config"]["data"]["path"]
    rep = DecoderRep(a.run, load_frames(frames), a.device)
    if a.family:
        from src.discovery.search import restrict_family
        restrict_family(rep, a.family)
    out = a.out or a.run / ("iq_test" + (f"_{a.family}" if a.family else ""))
    out.mkdir(parents=True, exist_ok=True)
    res = run(rep, frames, a.deg)
    (out / "iq_test.json").write_text(json.dumps(res, indent=1))
    md = report(res)
    (out / "iq_test.md").write_text(md)
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
