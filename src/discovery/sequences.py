"""Krueger-Celato normalised constant-e_c sequences as rank-1 pairs (plan, Phase 7.2; lit review §2.3).

Along a constant-e_c sequence (one frame column, fixed x), from the static star (u = 0) to mass
shedding (u = 1):

    Q_n = (Q - Q_*) / (Q_K - Q_*),      Omega_n = Omega / Omega_K

with * the static star and K the Kepler model of the same column. Krueger & Celato (2025) fit one
function Q_n = f(Omega_n) for every sequence of every EOS. Within one EOS the stars of all columns
lie close to one curve (the within-EOS map has rank ~ 1), so the pair breaks in two ways:

  * by the EOS, at fixed x: the latent score with the column direction d/du as the tangent,
    scatter of ln Q_n at fixed Omega_n = |n^T (dy/dz) Sigma^(1/2)| / |n_Q|;
  * by x, within one EOS: curves of different columns lie apart. To first order the spread is
    |n^T dy/ds| / |n_Q| (per unit ln x) times the spread of ln x over the columns.

Model-free control from the RNS frames, same stars: a polynomial ln Q_n(ln Omega_n) fitted on the
train EOS (all columns: "total"; per column: "at fixed x"; per test EOS over its own columns:
"within EOS"), robust scatter (1.4826 median |r|) on the test EOS. The published f of Krueger &
Celato is evaluated on the same stars.

Quantities (constants of the EOS cancel in Q_n): M ~ M~, M_0 ~ (M_0/M) M~, R_e ~ R~, T/W (static
value 0 by definition) and the proper R_p/R_e (static value 1 by definition; Krueger & Celato use
the coordinate ratio, so their f is not compared). Omega ~ chi/(I_bar M~). I needs the static I_bar,
which the frames mask at u = 0, so it is left out.

Columns x <= 1 (Krueger & Celato stop at the static maximum), stable nodes only; rows
0.2 <= u <= 0.9956 (at u = 1, Q_n = Omega_n = 1 by construction; the u = 0.9989 node is within RNS
precision of the Kepler model).

    python -m src.discovery.sequences RUN_DIR [--pca k] [--device cpu] [--out DIR]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import numpy as np

from src.discovery.baseline import fit_relation
from src.discovery.score import sqrtm_psd

# name -> (channel exponents, static value by definition or None, published (nu, c2, c4, c6, c8) or None)
KC = {
    "M": ({"M_over_MTOV": 1}, None, (None, 0.510789, 0.485213, -0.502541, 0.506540)),
    "M0": ({"M_over_MTOV": 1, "M0_over_M": 1}, None, (None, 0.505145, 0.489682, -0.509044, 0.514217)),
    "R_e": ({"R_e_over_RTOV": 1}, None, (2.178385, 0.031602, -0.127447, 0.078108, 0.019801)),
    "T_W": ({"T_W": 1}, 0.0, (None, 0.752448, 0.252474, -0.223819, 0.218898)),
    "Rp_Re": ({"Rp_over_Re": 1}, 1.0, None),
}
OMEGA = {"chi": 1, "I_bar": -1, "M_over_MTOV": -1}       # Omega up to the EOS constant M_TOV
U_FIRST, U_LAST = 0.2, 0.9956


def kc_published(name: str, Wn):
    """Krueger & Celato (2025) Eqs. (33)-(35): f(Omega_n)."""
    nu, *c = KC[name][2]
    Wn = np.asarray(Wn, float)
    f = sum(ck * Wn ** (2 * (k + 1)) for k, ck in enumerate(c))
    if nu is not None:
        f = f + 1.0 - (1.0 - Wn ** nu) ** (1.0 / nu)
    return f


def _mono(fr, names, expo):
    """Monomial of channels: fr (..., C, Nx, Nu) -> (..., Nx, Nu)."""
    out = 1.0
    for c, a in expo.items():
        out = out * fr[..., names.index(c), :, :] ** a
    return out


def sequence_domain(x, u, valid, stable):
    """Mask (K, Nx, Nu) of the stars scored: x <= 1, interior rows, stable, both column ends valid."""
    cols = x <= 1.0 + 1e-9
    rows = (u >= U_FIRST - 1e-9) & (u <= U_LAST + 1e-9)
    i0, i1 = int(np.argmin(u)), int(np.argmax(u))
    ends = valid[:, :, i0] & valid[:, :, i1]
    return valid & stable & cols[None, :, None] & rows[None, None, :] & ends[:, :, None]


def data_sequences(frames, names, u, mask):
    """ln Q_n per quantity and ln Omega_n from the RNS frames, NaN outside `mask`."""
    i0, i1 = int(np.argmin(u)), int(np.argmax(u))
    with np.errstate(divide="ignore", invalid="ignore"):
        w = _mono(frames, names, OMEGA)
        lnW = np.log(w / w[:, :, i1:i1 + 1])
        out = {}
        for q, (expo, q_static, _) in KC.items():
            v = _mono(frames, names, expo)
            v0 = q_static if q_static is not None else v[:, :, i0:i0 + 1]
            Qn = (v - v0) / (v[:, :, i1:i1 + 1] - v0)
            out[q] = np.where(mask & (Qn > 0), np.log(Qn), np.nan)
    return out, np.where(mask & np.isfinite(lnW), lnW, np.nan)


def _lin(vals, J, names, expo):
    """ln of a channel monomial and its Jacobian, from channel values and log-Jacobians."""
    a = np.array([float(expo.get(c, 0)) for c in names])
    use = a != 0
    with np.errstate(divide="ignore", invalid="ignore"):
        lq = np.log(np.where(vals[:, use] > 0, vals[:, use], np.nan)) @ a[use]
    return lq, np.einsum("c,pck->pk", a[use], J[:, use])


def latent_sequences(rep, k_te, ix, iu, i0, i1):
    """ln Q_n, ln Omega_n and their Jacobians (P, 2 + d) w.r.t. (s, u, z) from a representation."""
    names = rep.channel_names
    v, J = rep.log_jacobians(k_te, ix, iu)
    v0, J0 = rep.log_jacobians(k_te, ix, np.full_like(iu, i0))
    v1, J1 = rep.log_jacobians(k_te, ix, np.full_like(iu, i1))
    J0, J1 = J0.copy(), J1.copy()
    J0[:, :, 1] = 0.0                                   # the column ends sit at fixed u
    J1[:, :, 1] = 0.0
    lw, dlw = _lin(v, J, names, OMEGA)
    lw1, dlw1 = _lin(v1, J1, names, OMEGA)
    out = {"Omega_n": (lw - lw1, dlw - dlw1)}
    for q, (expo, q_static, _) in KC.items():
        lq, dlq = _lin(v, J, names, expo)
        lq1, dlq1 = _lin(v1, J1, names, expo)
        qq, q1 = np.exp(lq), np.exp(lq1)
        if q_static is None:
            lq0, dlq0 = _lin(v0, J0, names, expo)
            q0 = np.exp(lq0)
            dq0 = q0[:, None] * dlq0
        else:
            q0, dq0 = np.full_like(qq, q_static), np.zeros_like(dlq)
        num, den = qq - q0, q1 - q0
        with np.errstate(divide="ignore", invalid="ignore"):
            ln_qn = np.where(num / den > 0, np.log(np.abs(num)) - np.log(np.abs(den)), np.nan)
            d = (qq[:, None] * dlq - dq0) / num[:, None] - (q1[:, None] * dlq1 - dq0) / den[:, None]
        out[q] = (ln_qn, d)
    return out


def rank1_score(JQ, JW, sigma_half):
    """Score of the pair (ln Q_n, ln Omega_n) with the column (d/du) as the tangent.

    Returns the EOS scatter of ln Q_n at fixed Omega_n and fixed x, the x-slope of ln Q_n at fixed
    Omega_n (per unit ln x) and the whitened normal response g (P, d)."""
    tQ, tW = JQ[:, 1], JW[:, 1]
    nrm = np.hypot(tQ, tW)
    nQ, nW = -tW / nrm, tQ / nrm
    g = (nQ[:, None] * JQ[:, 2:] + nW[:, None] * JW[:, 2:]) @ sigma_half
    h = nQ * JQ[:, 0] + nW * JW[:, 0]
    with np.errstate(divide="ignore", invalid="ignore"):
        return {"eos": np.linalg.norm(g, axis=1) / np.abs(nQ), "x_slope": np.abs(h) / np.abs(nQ), "g": g}


def _robust(r):
    r = np.asarray(r)[np.isfinite(r)]
    return float(1.4826 * np.median(np.abs(r - np.median(r))))


def data_scores(lnQ, lnW, tr, te, deg: int = 8, deg_sub: int = 6) -> dict:
    """Model-free scatters of ln Q_n(ln Omega_n): total, at fixed x (per column), within one EOS."""
    def flat(idx, sl=np.s_[:]):
        a, b = lnQ[idx][:, sl].ravel(), lnW[idx][:, sl].ravel()
        ok = np.isfinite(a) & np.isfinite(b)
        return a[ok], b[ok][:, None]
    ytr, Xtr = flat(tr)
    yte, Xte = flat(te)
    tot = fit_relation(ytr, Xtr, yte, Xte, deg)
    per_x = []
    for ix in range(lnQ.shape[1]):
        a, A = flat(tr, ix)
        b, B = flat(te, ix)
        if len(a) >= 50 and len(b) >= 20:
            per_x.append(1.4826 * fit_relation(a, A, b, B, deg_sub)["test_median_abs"])
    per_e = []
    for k in te:
        a, A = flat(np.array([k]))
        if len(a) >= 50:
            per_e.append(1.4826 * fit_relation(a, A, a, A, deg_sub)["train_median_abs"])
    return {"total": 1.4826 * tot["test_median_abs"], "at_fixed_x": float(np.median(per_x)),
            "within_eos": float(np.median(per_e)), "n_test_stars": int(len(yte))}


def run(rep, frames_path: str) -> dict:
    data = rep.data
    with h5py.File(frames_path, "r") as h:
        stable = h["stable_mask"][()]
    names = rep.channel_names
    x, u = data.x, data.u
    i0, i1 = int(np.argmin(u)), int(np.argmax(u))
    pos = {e: i for i, e in enumerate(data.eos_ids)}
    tr = np.array([pos[e] for e in rep.train_ids])
    te = np.array([pos[e] for e in rep.test_ids])
    mask = sequence_domain(x, u, data.valid_mask, stable)
    lnQ, lnW = data_sequences(data.frames, names, u, mask)
    Sh = sqrtm_psd(np.cov(rep.Z, rowvar=False))
    s_spread = float(np.std(np.log(x[x <= 1.0 + 1e-9])))

    k_te, ix, iu = np.nonzero(np.isfinite(lnW[te]))
    lat = latent_sequences(rep, k_te, ix, iu, i0, i1)
    lnW_dec, JW = lat["Omega_n"]
    res = {"run": rep.label, "representation": rep.kind, "n_test_eos": len(te), "n_stars": int(len(k_te)),
           "ln_x_spread": s_spread, "omega_n_floor": float(np.sqrt(np.nanmean((lnW_dec - lnW[te][k_te, ix, iu]) ** 2))),
           "quantities": {}}
    for q in KC:
        lnq_dec, JQ = lat[q]
        sc = rank1_score(JQ, JW, Sh)
        dat = lnQ[q][te][k_te, ix, iu]
        ok = np.isfinite(sc["eos"]) & np.isfinite(dat)
        within_lat = sc["x_slope"] * s_spread
        row = {"latent_eos_at_fixed_x": float(np.median(sc["eos"][ok])),
               "latent_eos_p90": float(np.quantile(sc["eos"][ok], 0.9)),
               "latent_within_eos": float(np.median(within_lat[ok])),
               "latent_total": float(np.median(np.hypot(sc["eos"], within_lat)[ok])),
               "decoder_floor": float(np.sqrt(np.nanmean((lnq_dec - dat) ** 2)))}
        row.update({f"data_{k}": v for k, v in data_scores(lnQ[q], lnW, tr, te).items()})
        if KC[q][2] is not None:                       # the published relation on our test stars
            Wn, Qn = np.exp(lnW[te]), np.exp(lnQ[q][te])
            okp = np.isfinite(Wn) & np.isfinite(Qn)
            f = kc_published(q, Wn[okp])
            row["kc_published_median_abs"] = float(np.median(np.abs(Qn[okp] - f)))
            row["kc_published_p99_rel"] = float(np.quantile(np.abs(Qn[okp] / f - 1), 0.99))
            row["kc_published_robust_rel"] = _robust(np.log(Qn[okp] / f))
        res["quantities"][q] = row
    return res


def report(res: dict, out: Path) -> str:
    L = [f"# Krüger–Celato sequences: `{res['run']}`\n",
         f"- test EOS {res['n_test_eos']}, stars {res['n_stars']} (x ≤ 1, stable, 0.2 ≤ u ≤ 0.9956); "
         f"spread of ln x over the columns {res['ln_x_spread']:.3f}; floor of ln Ω_n {res['omega_n_floor']:.1e}\n",
         "Relative scatter of Q_n at fixed Ω_n (latent: median over stars; model-free: robust σ of a polynomial fit).\n",
         "| Q | latent EOS (fixed x) | data EOS (fixed x) | latent within EOS | data within EOS | latent total | data total | decoder floor | K&C published: robust rel. / p99 rel. |",
         "|---|---|---|---|---|---|---|---|---|"]
    for q, r in res["quantities"].items():
        pub = (f"{r['kc_published_robust_rel']:.2e} / {r['kc_published_p99_rel']:.2e}"
               if "kc_published_p99_rel" in r else "—")
        L.append(f"| {q} | {r['latent_eos_at_fixed_x']:.2e} | {r['data_at_fixed_x']:.2e} | {r['latent_within_eos']:.2e} | "
                 f"{r['data_within_eos']:.2e} | {r['latent_total']:.2e} | {r['data_total']:.2e} | {r['decoder_floor']:.1e} | {pub} |")
    text = "\n".join(L) + "\n"
    (out / "sequences.md").write_text(text)
    return text


def plot(rep, frames_path: str, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    data = rep.data
    with h5py.File(frames_path, "r") as h:
        stable = h["stable_mask"][()]
    pos = {e: i for i, e in enumerate(data.eos_ids)}
    te = np.array([pos[e] for e in rep.test_ids])
    mask = sequence_domain(data.x, data.u, data.valid_mask, stable)
    lnQ, lnW = data_sequences(data.frames, rep.channel_names, data.u, mask)
    fig, ax = plt.subplots(1, len(KC), figsize=(4 * len(KC), 3.6))
    w = np.linspace(0.05, 1, 200)
    for a, q in zip(ax, KC):
        Wn, Qn = np.exp(lnW[te]).ravel(), np.exp(lnQ[q][te]).ravel()
        a.plot(Wn, Qn, ",", alpha=0.3)
        if KC[q][2] is not None:
            a.plot(w, kc_published(q, w), "k-", lw=1, label="Krüger & Celato")
            a.legend(fontsize=7)
        a.set(xlabel=r"$\Omega/\Omega_K$", ylabel=f"{q}$_n$", title=q)
    fig.tight_layout()
    fig.savefig(out / "sequences.png", dpi=130)
    plt.close(fig)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", type=Path)
    ap.add_argument("--pca", type=int, default=0)
    ap.add_argument("--frames")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args(argv)
    from src.data.frames import load_frames
    from src.discovery.representations import DecoderRep, PCARep
    from src.train import load_model
    ck = load_model(a.run / "last.pt")[1]
    frames = a.frames or ck["config"]["data"]["path"]
    rep = DecoderRep(a.run, load_frames(frames), a.device)
    if a.pca:
        rep = PCARep(rep, a.pca)
    out = a.out or a.run / ("sequences" if not a.pca else f"sequences_pca{a.pca}")
    out.mkdir(parents=True, exist_ok=True)
    res = run(rep, frames)
    (out / "sequences.json").write_text(json.dumps(res, indent=1))
    print(report(res, out))
    plot(rep, frames, out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
