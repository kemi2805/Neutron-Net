"""Phase 7 search: rank observable subsets by universality, from the latent model and from the data.

    python -m src.discovery.search RUN_DIR [--frames F] [--out DIR] [--device auto] [--subsample 1]

RUN_DIR is a trained auto-decoder with test_predictions.npz (src.eval.capacity_sweep). Scored on
the TEST EOS (codes fitted on all their stars), on stable valid stars only (frames' stable_mask):

  * triples on the 2-D domain (rotating stars, first rotating row u = 0.2 to the last node below the
    Kepler row), every subset of OBSERVABLES except exact ones;
  * pairs along the static row (u = 0) and along the Kepler row (u = 1).

For every candidate: the latent scatter (src/discovery/score.py; RMS over stars of the population
standard deviation of member i at fixed others, best-conditioned member reported), the naive spread
of that member alone, the model-free scatter of a polynomial relation fitted on the train EOS of the
RNS frames and scored on the test EOS (src/discovery/baseline.py), and the decoder's own
reconstruction error of the dependent member as a floor. C_TOV enters through compactness; the
decoder world uses a linear head ln C_TOV(z) fitted on the train codes (its accuracy is reported).
Writes OUT/search.json, OUT/search.md and OUT/latent_vs_data.png.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import numpy as np

from src.data.frames import load_frames
from src.discovery.baseline import fit_relation
from src.discovery.observables import U_MIN, available, candidate_subsets, static_names, u_min
from src.discovery.score import (decoder_log_jacobians, observable_logs, pair_score_row, sqrtm_psd,
                                 triple_score)

U_FIRST, U_LAST = 0.2, 0.9956            # first rotating row; last node below the Kepler row
N_MIN = 0.1        # a member is "resolvable" at a star if its normal component |n_i| >= N_MIN: there it is
                   # locally a function of the others; where |n_i| -> 0 the scatter-at-fixed-others diverges


def rotating_rows(u: np.ndarray) -> np.ndarray:
    """Rows of the 2-D domain by index: the first rotating row to the last interior row, i.e. without
    the static row, the node within RNS precision of mass shedding and the Kepler row. On the u grid
    this is 0.2 <= u <= 0.9956; on a resampled (x, eta) grid the same rows (src/data/resample_eta.py)."""
    if not (u[0] == 0 and u[-1] == 1.0 and len(u) >= 5):
        raise ValueError("grid must start at the static row (0) and end at the Kepler row (1)")
    rot = np.zeros(len(u), bool)
    rot[1:len(u) - 2] = True
    return rot


def _data_logs(frames, names, idx, ln_ctov):
    """ln y of each observable from the RNS frames: dict name -> (K, Nx, Nu)."""
    from src.discovery.observables import exponents
    lnf = np.log(np.where(frames > 0, frames, np.nan))
    out = {}
    for n in available(names):
        a, b = exponents(n, names)
        a = np.asarray(a)
        use = a != 0                       # 0 * ln(0) would be NaN on the static row
        out[n] = np.einsum("c,kcxu->kxu", a[use], lnf[idx][:, use]) + b * ln_ctov[idx][:, None, None]
    return out


def fit_ctov_head(Z: np.ndarray, y: np.ndarray, lams=(1e-4, 1e-3, 1e-2, 1e-1, 1.0), folds: int = 5):
    """ln C_TOV as a quadratic function of the code (ridge, lambda by k-fold CV on the train codes).
    Returns (value_fn, grad_fn, cv_r2). The latent world needs C_TOV(z) for compactness; a linear head
    (R^2 ~ 0.98) left errors of ~1 % in its gradient that leaked into every relation with C."""
    d = Z.shape[1]
    iu = np.triu_indices(d)
    mu, sd = Z.mean(0), Z.std(0)

    def feats(Zq):
        X = (Zq - mu) / sd
        return np.column_stack([np.ones(len(X)), X, (X[:, :, None] * X[:, None, :])[:, iu[0], iu[1]]])

    F = feats(Z)
    rng = np.random.default_rng(0)
    fold = rng.permutation(len(Z)) % folds
    best = None
    for lam in lams:
        pred = np.empty(len(Z))
        for f in range(folds):
            tr, te = fold != f, fold == f
            A = F[tr].T @ F[tr] + lam * len(F[tr]) * np.diag(np.r_[0, np.ones(F.shape[1] - 1)])
            pred[te] = F[te] @ np.linalg.solve(A, F[tr].T @ y[tr])
        r2 = 1 - np.var(y - pred) / np.var(y)
        if best is None or r2 > best[1]:
            best = (lam, r2)
    lam, r2 = best
    A = F.T @ F + lam * len(F) * np.diag(np.r_[0, np.ones(F.shape[1] - 1)])
    w = np.linalg.solve(A, F.T @ y)
    wl, Wq = w[1:1 + d], np.zeros((d, d))
    Wq[iu] = w[1 + d:]

    def grad(Zq):                                      # d/dz of w0 + wl.X + X^T Wq X, X = (z - mu)/sd
        X = (Zq - mu) / sd
        return (wl + X @ (Wq + Wq.T)) / sd

    return (lambda Zq: feats(Zq) @ w), grad, float(r2)


def _spearman(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    ra, rb = np.argsort(np.argsort(a[ok])), np.argsort(np.argsort(b[ok]))
    return float(np.corrcoef(ra, rb)[0, 1]) if ok.sum() > 2 else float("nan")


def run(rep, frames_path: str, subsample: int = 1, deg_triple: int = 6, deg_pair: int = 8,
        control_train: str = "run") -> dict:
    """rep: a representation from src/discovery/representations.py (decoder or PCA). The model-free
    control is fitted on the representation's train EOS (control_train = "run") or on every EOS of
    the frames' train split ("all"; the same reference for runs trained on subsets)."""
    data = rep.data
    with h5py.File(frames_path, "r") as h:
        stable = h["stable_mask"][()] if "stable_mask" in h else None
    if stable is None:
        raise ValueError("frames file has no stable_mask (schema >= 2 needed)")
    names = rep.channel_names
    pos = {e: i for i, e in enumerate(data.eos_ids)}
    fi = data.feature_names.index("C_TOV")
    ln_ctov_true = np.log(data.eos_features[:, fi].astype(float))

    # codes, population covariance, C_TOV head
    Z = rep.Z
    tr_idx = np.array([pos[e] for e in rep.train_ids])
    Sigma = np.cov(Z, rowvar=False)
    Sh = sqrtm_psd(Sigma)
    head, head_grad, head_cv_r2 = fit_ctov_head(Z, ln_ctov_true[tr_idx])
    te_ids = rep.test_ids
    te_idx = np.array([pos[e] for e in te_ids])
    Zte = rep.Zte
    ln_ctov_head = head(Zte)
    r2_head = 1 - np.var(ln_ctov_true[te_idx] - ln_ctov_head) / np.var(ln_ctov_true[te_idx])
    dln_ctov_te = head_grad(Zte)                        # (n_test, d)

    if control_train == "all":
        ctl_idx = data.indices("train")
    elif control_train == "run":
        ctl_idx = tr_idx
    else:
        raise ValueError(f"control_train must be 'run' or 'all', got {control_train!r}")

    valid = data.valid_mask
    x, u = data.x, data.u
    rot = rotating_rows(u)
    regions = {
        "2d": stable & valid & rot[None, None, :],
        "static": stable & valid & (u == 0)[None, None, :],
        "kepler": stable & valid & (u == 1.0)[None, None, :],
    }
    res = {"run": rep.label, "representation": rep.kind, "latent_dim": int(Z.shape[1]),
           "control_degree": {"triple": deg_triple, "pair": deg_pair},
           "n_train_eos": len(tr_idx), "control_train": control_train, "n_control_eos": len(ctl_idx),
           "ctov_head_r2_test": float(r2_head),
           "ctov_head_cv_r2_train": head_cv_r2,
           "n_test_eos": len(te_idx), "regions": {}}
    lny_true = _data_logs(data.frames, names, np.arange(len(data.eos_ids)), ln_ctov_true)

    for reg, M in regions.items():
        k_te, ix, iu = np.nonzero(M[te_idx])
        if subsample > 1:
            k_te, ix, iu = k_te[::subsample], ix[::subsample], iu[::subsample]
        vals, J = rep.log_jacobians(k_te, ix, iu)
        obs_names = static_names(names) if reg == "static" else available(names)
        u_te_stars = u[iu]
        L = observable_logs(vals, J, names, ln_ctov_head[k_te], dln_ctov_te[k_te], obs_names)
        # the representation's reconstruction error of each observable at these stars (floor)
        floor = {n: float(np.sqrt(np.nanmean(((L[n][0] - lny_true[n][te_idx[k_te], ix, iu])
                                              [u[iu] >= U_MIN.get(n, 0.0) - 1e-9]) ** 2))) for n in obs_names}
        # data (model-free) stars of the same region: train and test EOS
        k_tr2, ix_tr, iu_tr = np.nonzero(M[ctl_idx])
        sel = slice(None, None, max(1, len(k_tr2) // 400000 + 1))
        k_tr2, ix_tr, iu_tr = k_tr2[sel], ix_tr[sel], iu_tr[sel]
        dtr = {n: lny_true[n][ctl_idx[k_tr2], ix_tr, iu_tr] for n in obs_names}
        dte = {n: lny_true[n][te_idx[k_te], ix, iu] for n in obs_names}
        u_tr_stars = u[iu_tr]
        k = 2 if reg in ("static", "kepler") else 3
        rows = []
        for S in candidate_subsets(obs_names, k):
            if any(not np.isfinite(dtr[n]).any() or not np.isfinite(dte[n]).any() for n in S):
                continue                                  # no RNS values of a member here (EOS/106 has no Q_bar)
            Jys = [L[n][1] for n in S]
            sc = pair_score_row(Jys, Sh) if k == 2 else triple_score(Jys, Sh)
            good = np.isfinite(sc["disp"])
            if k == 3:
                good &= sc["sv_ratio"] > 1e-3
            umin = u_min(S)                               # e.g. Qbar: only where RNS resolves it
            if umin > 0:
                good &= u_te_stars >= umin - 1e-9
            for n in S:                                   # only stars where the RNS data define every member
                good &= np.isfinite(dte[n])               # (a family without Q_bar has none for Qbar subsets)
            res_i = [good & (sc["n_abs"][:, i] >= N_MIN) for i in range(k)]
            frac = [float(r.mean()) for r in res_i]
            med = [float(np.nanmedian(sc["scatter"][r, i])) if r.sum() > 10 else np.inf for i, r in enumerate(res_i)]
            p90 = [float(np.nanquantile(sc["scatter"][r, i], 0.9)) if r.sum() > 10 else np.inf for i, r in enumerate(res_i)]
            ok_m = [i for i in range(k) if frac[i] >= 0.5] or list(range(k))
            i_best = min(ok_m, key=lambda i: med[i])
            dep = S[i_best]
            others = [n for n in S if n != dep]
            str_ = u_tr_stars >= umin - 1e-9
            ste = u_te_stars >= umin - 1e-9
            base = fit_relation(dtr[dep][str_], np.column_stack([dtr[o][str_] for o in others]),
                                dte[dep][ste], np.column_stack([dte[o][ste] for o in others]),
                                deg=deg_pair if k == 2 else deg_triple)
            rb = res_i[i_best]
            row = {"subset": list(S), "dependent": dep, "latent_scatter": med[i_best], "latent_scatter_p90": p90[i_best],
                   "latent_median_all": med, "resolvable_frac_all": frac, "resolvable_frac": frac[i_best],
                   "naive_spread": float(np.nanmedian(sc["naive"][rb, i_best])),
                   # robust standard deviation (1.4826 x median |r|), comparable with the latent sigma
                   "data_scatter": 1.4826 * base["test_median_abs"], "data_scatter_rms": base["test_rms"],
                   "data_scatter_p95": base["test_p95"], "data_fit_floor": 1.4826 * base["train_median_abs"],
                   "decoder_floor": floor[dep], "n_stars": int(rb.sum()), "u_min": umin}
            if k == 3:
                row["sv_ratio_median"] = float(np.nanmedian(sc["sv_ratio"]))
                row["rank_deficient_frac"] = float(np.mean(~(sc["sv_ratio"] > 1e-3)))
            rows.append(row)
        rows.sort(key=lambda r: r["latent_scatter"])
        res["regions"][reg] = {"n_stars": int(len(k_te)), "floor": floor, "candidates": rows,
                               "spearman_latent_vs_data": _spearman([r["latent_scatter"] for r in rows],
                                                                    [r["data_scatter"] for r in rows])}
    return res


def report(res: dict, out: Path) -> str:
    L = [f"# Phase 7 search: `{res['run']}` (z = {res['latent_dim']})\n",
         f"- test EOS: {res['n_test_eos']}; linear head ln C_TOV(z) on test EOS: R² = {res['ctov_head_r2_test']:.4f}\n"]
    titles = {"2d": "Triples on the 2-D domain (stable rotating stars)", "static": "Pairs on the static row",
              "kepler": "Pairs on the Kepler row"}
    for reg, r in res["regions"].items():
        L += [f"## {titles[reg]}: {r['n_stars']} stars\n",
              f"- rank correlation (Spearman) latent vs model-free scatter over all candidates: "
              f"**{r['spearman_latent_vs_data']:.3f}**\n",
              "Scatters are relative (in ln y of the dependent member at fixed others): latent = median over the",
              "stars where the dependent is resolvable (|n_i| >= 0.1) of the population standard deviation;",
              "model-free = robust standard deviation (1.4826 median |residual|) of a polynomial relation fitted",
              "on train EOS, on test EOS.\n",
              "| subset | dependent | latent scatter | latent p90 | resolvable | model-free scatter | fit floor (train) | decoder floor | naive spread |",
              "|---|---|---|---|---|---|---|---|---|"]
        for c in r["candidates"]:
            L.append(f"| {', '.join(c['subset'])} | {c['dependent']} | {c['latent_scatter']:.2e} | "
                     f"{c['latent_scatter_p90']:.2e} | {c['resolvable_frac']:.2f} | {c['data_scatter']:.2e} | "
                     f"{c['data_fit_floor']:.2e} | {c['decoder_floor']:.2e} | {c['naive_spread']:.2e} |")
        L.append("")
    text = "\n".join(L)
    (out / "search.md").write_text(text)
    return text


def plot(res: dict, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, len(res["regions"]), figsize=(5 * len(res["regions"]), 4.5), squeeze=False)
    for a, (reg, r) in zip(ax[0], res["regions"].items()):
        lat = np.array([c["latent_scatter"] for c in r["candidates"]])
        dat = np.array([c["data_scatter"] for c in r["candidates"]])
        a.loglog(dat, lat, "o", ms=3)
        lim = [min(lat.min(), dat.min()) / 2, max(lat.max(), dat.max()) * 2]
        a.plot(lim, lim, "k:", lw=1)
        a.set(xlabel="model-free scatter (RNS frames, test EOS)", ylabel="latent scatter",
              title=f"{reg}: Spearman {r['spearman_latent_vs_data']:.2f}")
    fig.tight_layout()
    fig.savefig(out / "latent_vs_data.png", dpi=130)
    plt.close(fig)


def restrict_family(rep, family: str) -> None:
    """Keep only the train and test EOS of one family (ids FAMILY_...) in a decoder representation."""
    pre = family + "_"
    tr = [i for i, e in enumerate(rep.train_ids) if str(e).startswith(pre)]
    te = [i for i, e in enumerate(rep.test_ids) if str(e).startswith(pre)]
    if not tr or not te:
        raise ValueError(f"no train or test EOS of family {family!r}")
    rep.train_ids, rep.Z = [rep.train_ids[i] for i in tr], rep.Z[tr]
    rep.test_ids, rep.Zte = [rep.test_ids[i] for i in te], rep.Zte[te]
    rep.label += f" [{family}]"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", type=Path, help="trained auto-decoder (also fixes splits and normalisation for PCA)")
    ap.add_argument("--pca", type=int, default=0, help="score PCA-k (same train/test EOS) instead of the decoder")
    ap.add_argument("--phys", action="store_true", help="RUN_DIR is a physics-latent run (src.baselines.physics_latent)")
    ap.add_argument("--frames")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--subsample", type=int, default=1)
    ap.add_argument("--deg-triple", type=int, default=6, help="degree of the model-free polynomial for triples")
    ap.add_argument("--deg-pair", type=int, default=8, help="... and for pairs on a row")
    ap.add_argument("--family", help="score one family of a multi-family run: train and test EOS whose id starts "
                    "with FAMILY_ (code covariance, C_TOV head and control from that family's train EOS)")
    ap.add_argument("--oof-codes", type=Path, help="codes.npz of src.eval.out_of_family for --frames (another "
                    "family): score the decoder there, half of that family as 'train' (covariance, head, control)")
    ap.add_argument("--control-train", choices=("run", "all"), default="run",
                    help="model-free control fitted on the run's train EOS or on the whole train split")
    a = ap.parse_args(argv)
    from src.discovery.representations import DecoderRep, InferredRep, PCARep, PhysRep
    from src.data.frames import load_frames as _lf
    if a.oof_codes:
        if not a.frames or a.pca or a.phys:
            raise SystemExit("--oof-codes needs --frames (the other family) and the decoder")
        frames = a.frames
        rep = InferredRep(a.run, frames, a.oof_codes, a.device)
    elif a.phys:
        frames = a.frames or PhysRep.default_frames()
        rep = PhysRep(a.run, _lf(frames), a.device)
    else:
        from src.train import load_model
        ck = load_model(a.run / "last.pt")[1]
        frames = a.frames or ck["config"]["data"]["path"]
        rep = DecoderRep(a.run, _lf(frames), a.device)
        if a.family:
            restrict_family(rep, a.family)
        if a.pca:
            rep = PCARep(rep, a.pca)
    tag = ("" if (a.deg_triple, a.deg_pair) == (6, 8) else f"_deg{a.deg_triple}") + (f"_{a.family}" if a.family else "")
    tag += "" if a.control_train == "run" else "_ctlall"
    out = a.out or a.run / (("search" if not a.pca else f"search_pca{a.pca}") + ("_oof" if a.oof_codes else "") + tag)
    out.mkdir(parents=True, exist_ok=True)
    res = run(rep, frames, a.subsample, a.deg_triple, a.deg_pair, a.control_train)
    (out / "search.json").write_text(json.dumps(res, indent=1))
    print(report(res, out)[:6000])
    plot(res, out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
