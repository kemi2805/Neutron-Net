"""Where and along which EOS direction the top relations break (plan, Phase 7.2 'ranking', 7.5).

For each candidate triple on the 2-D domain (the top of a search.json, plus reference relations):

  * map in (x, u): the latent scatter of the dependent member at fixed others, median over the test
    EOS at each node, next to the model-free map: the residual of a polynomial relation fitted on the
    train EOS's RNS frames, robust standard deviation over the test EOS at each node;
  * spectrum: the singular values of the stack of whitened normal responses g / |n_dep| over all
    scored stars (how many EOS directions break the relation, and how much each);
  * directions: the leading right singular vectors (whitened code space). Every train EOS's
    whitened code projected on a direction gives one number per EOS, correlated with the EOS
    features (c_s^2 and log p at 1-8 n_sat, M_TOV, R_1.4, C_TOV, ...), and the cross-validated R^2
    of a linear regression on all features.

    python -m src.discovery.breaking RUN_DIR [--pca k] [--top 6] [--device cpu] [--out DIR]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import numpy as np

from src.discovery.baseline import poly_fit_predict
from src.discovery.observables import available, u_min
from src.discovery.score import observable_logs, sqrtm_psd, triple_score
from src.discovery.search import N_MIN, _data_logs, fit_ctov_head, rotating_rows

REFERENCE = [(("Ibar", "C", "chi"), "Ibar"),              # Breu & Rezzolla 2016, I(C, chi)
             (("Rp_Re", "C", "sigma"), "Rp_Re")]         # Papigkiotis et al. 2025, R_p/R_e(C, sigma)


def _robust_sd(a):
    a = a[np.isfinite(a)]
    return 1.4826 * np.median(np.abs(a - np.median(a))) if len(a) >= 5 else np.nan


def node_map(values, ix, iu, shape, stat):
    out = np.full(shape, np.nan)
    key = ix * shape[1] + iu
    order = np.argsort(key, kind="stable")
    key, values = key[order], values[order]
    cuts = np.flatnonzero(np.diff(key)) + 1
    for k, v in zip(np.split(key, cuts), np.split(values, cuts)):
        if len(v):
            out[k[0] // shape[1], k[0] % shape[1]] = stat(v)
    return out


def _feature_r(t, F):
    ok = np.isfinite(F).all(1) & np.isfinite(t)
    r = np.full(F.shape[1], np.nan)
    Fs = (F[ok] - F[ok].mean(0)) / np.where(F[ok].std(0) > 0, F[ok].std(0), 1)
    r[:] = Fs.T @ ((t[ok] - t[ok].mean()) / t[ok].std()) / ok.sum()
    return r


def feature_correlations(t, F, names, folds: int = 5, top: int = 5) -> dict:
    """Pearson r of a per-EOS number t with each feature, and the CV R^2 of a linear fit on all."""
    ok = np.isfinite(F).all(1) & np.isfinite(t)
    t, F = t[ok], F[ok]
    Fs = (F - F.mean(0)) / np.where(F.std(0) > 0, F.std(0), 1)
    r = Fs.T @ ((t - t.mean()) / t.std()) / len(t)
    order = np.argsort(-np.abs(r))[:top]
    fold = np.random.default_rng(0).permutation(len(t)) % folds
    pred = np.empty(len(t))
    A = np.column_stack([np.ones(len(t)), Fs])
    for f in range(folds):
        w, *_ = np.linalg.lstsq(A[fold != f], t[fold != f], rcond=None)
        pred[fold == f] = A[fold == f] @ w
    return {"top": [[names[i], float(r[i])] for i in order],
            "r_C_TOV": float(r[names.index("C_TOV")]) if "C_TOV" in names else None,
            "cv_r2_all_features": float(1 - np.var(t - pred) / np.var(t))}


def run(rep, frames_path: str, candidates) -> tuple[dict, dict]:
    data = rep.data
    with h5py.File(frames_path, "r") as h:
        stable = h["stable_mask"][()]
        x_crit = h["x_crit"][()] if "x_crit" in h else None
    names = rep.channel_names
    pos = {e: i for i, e in enumerate(data.eos_ids)}
    fi = data.feature_names.index("C_TOV")
    ln_ctov = np.log(data.eos_features[:, fi].astype(float))
    tr = np.array([pos[e] for e in rep.train_ids])
    te = np.array([pos[e] for e in rep.test_ids])
    Z, Zte = rep.Z, rep.Zte
    Sigma = np.cov(Z, rowvar=False)
    Sh = sqrtm_psd(Sigma)
    w, V = np.linalg.eigh(Sigma)
    S_inv_half = (V / np.sqrt(np.clip(w, 1e-12, None))) @ V.T
    Xi = (Z - Z.mean(0)) @ S_inv_half                        # whitened train codes, identity covariance
    head, head_grad, _ = fit_ctov_head(Z, ln_ctov[tr])
    u = data.u
    rot = rotating_rows(u)
    M = stable & data.valid_mask & rot[None, None, :]
    k_te, ix, iu = np.nonzero(M[te])
    vals, J = rep.log_jacobians(k_te, ix, iu)
    L = observable_logs(vals, J, names, head(Zte)[k_te], head_grad(Zte)[k_te], available(names))
    lny = _data_logs(data.frames, names, np.arange(len(data.eos_ids)), ln_ctov)
    k_tr, ix_tr, iu_tr = np.nonzero(M[tr])
    sel = slice(None, None, max(1, len(k_tr) // 400000 + 1))
    k_tr, ix_tr, iu_tr = k_tr[sel], ix_tr[sel], iu_tr[sel]
    shape = (len(data.x), len(u))
    out, maps = {"run": rep.label, "representation": rep.kind, "candidates": []}, {}
    feats = data.eos_features[tr].astype(float)
    for S, dep in candidates:
        i = S.index(dep)
        # as in the search: only stars where RNS resolves every member (Qbar: u >= U_MIN) and where the
        # RNS truth of every member is finite (a family without Q_bar has none for Qbar subsets)
        umin = u_min(S)
        ok_te = (u[iu] >= umin - 1e-9) & np.all([np.isfinite(lny[n][te[k_te], ix, iu]) for n in S], 0)
        ok_tr = (u[iu_tr] >= umin - 1e-9) & np.all([np.isfinite(lny[n][tr[k_tr], ix_tr, iu_tr]) for n in S], 0)
        if ok_te.sum() < 100 or ok_tr.sum() < 100:
            continue
        sc = triple_score([L[n][1][ok_te] for n in S], Sh)
        res = np.isfinite(sc["disp"]) & (sc["sv_ratio"] > 1e-3) & (sc["n_abs"][:, i] >= N_MIN)
        kt, xt, ut = k_tr[ok_tr], ix_tr[ok_tr], iu_tr[ok_tr]
        ke, xe, ue = k_te[ok_te], ix[ok_te], iu[ok_te]
        lat_map = node_map(sc["scatter"][res, i], xe[res], ue[res], shape, np.median)
        others = [n for n in S if n != dep]
        pred = poly_fit_predict(lny[dep][tr[kt], xt, ut],
                             np.column_stack([lny[o][tr[kt], xt, ut] for o in others]),
                             np.column_stack([lny[o][te[ke], xe, ue] for o in others]), deg=6)
        resid = lny[dep][te[ke], xe, ue] - pred
        dat_map = node_map(resid, xe, ue, shape, _robust_sd)
        # stiffness of the model-free control: polynomial degree sweep. (A local, k-nearest-neighbour fit
        # is NOT a valid control on grid data: the neighbours of a test star are the same (x, u) node of
        # similar train EOS, so it conditions on the grid coordinates too; it gave 0.6 % for I_bar(C, chi).)
        ytr = lny[dep][tr[kt], xt, ut]
        Xtr = np.column_stack([lny[o][tr[kt], xt, ut] for o in others])
        Xte = np.column_stack([lny[o][te[ke], xe, ue] for o in others])
        yte = lny[dep][te[ke], xe, ue]
        by_deg = {d: float(_robust_sd(yte - poly_fit_predict(ytr, Xtr, Xte, d))) for d in (3, 6, 9, 12)}
        resid12 = yte - poly_fit_predict(ytr, Xtr, Xte, 12)
        map12 = node_map(resid12, xe, ue, shape, _robust_sd)
        G = sc["g"][res] / sc["n_abs"][res, i][:, None]                   # (P, d), scatter units of dep
        _, sv, Vt = np.linalg.svd(G / np.sqrt(len(G)), full_matrices=False)
        frac = sv**2 / np.sum(sv**2)
        dirs = []
        for kdir in range(2):
            t = Xi @ Vt[kdir]
            dirs.append({"singular_value": float(sv[kdir]), "variance_fraction": float(frac[kdir]),
                         **feature_correlations(t, feats, data.feature_names)})
        # the leading two directions are near-degenerate (their order and rotation differ between
        # seeds); their span is stable. The projections on them are uncorrelated with unit variance,
        # so the R^2 of a feature explained by the span is r_1^2 + r_2^2.
        r12 = np.array([_feature_r(Xi @ Vt[kdir], feats) for kdir in range(2)])
        r2_span = np.sum(r12**2, 0)
        order = np.argsort(-r2_span)[:5]
        span = {"variance_fraction": float(frac[:2].sum()),
                "top_features_r2": [[data.feature_names[j], float(r2_span[j])] for j in order],
                "r2_C_TOV": float(r2_span[data.feature_names.index("C_TOV")])}
        key = f"{dep}({', '.join(others)})"
        maps[key] = {"latent": lat_map, "data": dat_map, "data_deg12": map12}
        out["candidates"].append({"subset": list(S), "dependent": dep, "label": key, "u_min": umin,
                                  "n_stars": int(res.sum()),
                                  "latent_scatter": float(np.median(sc["scatter"][res, i])),
                                  "data_scatter": float(_robust_sd(resid)),
                                  "data_scatter_by_degree": by_deg,
                                  "data_scatter_deg12": float(_robust_sd(resid12)),
                                  "variance_fraction_top3": frac[:3].tolist(),
                                  "rms_singular_value": float(np.sqrt(np.sum(sv**2))),
                                  "directions": dirs, "span2": span})
    maps["_x_crit"] = np.nanmedian(x_crit[te], 0) if x_crit is not None else None
    return out, maps


def plot(maps: dict, x, u, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    keys = [k for k in maps if not k.startswith("_")]
    fig, ax = plt.subplots(len(keys), 3, figsize=(13, 2.8 * len(keys)), squeeze=False)
    xc = maps.get("_x_crit")
    for row, k in zip(ax, keys):
        both = np.concatenate([maps[k][w].ravel() for w in ("latent", "data", "data_deg12")])
        both = both[np.isfinite(both) & (both > 0)]
        norm = LogNorm(*np.quantile(both, [0.02, 0.98])) if len(both) else None
        for a, which in zip(row, ("latent", "data", "data_deg12")):
            im = a.pcolormesh(u, x, maps[k][which], norm=norm, shading="nearest", cmap="viridis")
            if xc is not None:
                a.plot(u, xc, "w--", lw=0.8)
            a.set(xlabel="u", ylabel="x = e_c/e_TOV", title=f"{k}: {which}", xlim=(0.15, 1.0))
            a.set_yscale("log")
        fig.colorbar(im, ax=row.tolist(), label="relative scatter")
    fig.savefig(out / "breaking_maps.png", dpi=120, bbox_inches="tight")
    plt.close(fig)


def report(res: dict, out: Path) -> str:
    L = [f"# Breaking of the top relations: `{res['run']}`\n",
         "Latent: median scatter of the dependent at fixed others; model-free: robust σ of the polynomial "
         "residual on test EOS. Spectrum: variance fraction of the first three EOS directions (whitened). "
         "Span: R² of each EOS feature explained by the projections on the leading two directions (stable across seeds; "
         "the directions themselves rotate within it). Direction 1: Pearson r with the features.\n",
         "| relation | latent | model-free poly 6 / 12 | variance fractions | span of directions 1-2: features by R² | R²(C_TOV) | direction 1: top features (r) |",
         "|---|---|---|---|---|---|---|"]
    for c in res["candidates"]:
        sp, d1 = c["span2"], c["directions"][0]
        fs = ", ".join(f"{n} {r:.2f}" for n, r in sp["top_features_r2"][:3])
        f1 = ", ".join(f"{n} {r:+.2f}" for n, r in d1["top"][:3])
        L.append(f"| {c['label']} | {c['latent_scatter']:.2e} | {c['data_scatter']:.2e} / {c['data_scatter_deg12']:.2e} | "
                 f"{', '.join(f'{v:.2f}' for v in c['variance_fraction_top3'])} | {fs} | {sp['r2_C_TOV']:.2f} | {f1} |")
    text = "\n".join(L) + "\n"
    (out / "breaking.md").write_text(text)
    return text


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", type=Path)
    ap.add_argument("--pca", type=int, default=0)
    ap.add_argument("--search", type=Path, help="search.json to take the top candidates from")
    ap.add_argument("--top", type=int, default=6)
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
    sj = a.search or a.run / ("search" if not a.pca else f"search_pca{a.pca}") / "search.json"
    top = json.loads(sj.read_text())["regions"]["2d"]["candidates"][: a.top]
    cands = [(tuple(c["subset"]), c["dependent"]) for c in top]
    cands += [r for r in REFERENCE if set(r[0]) not in [set(c[0]) for c in cands]]
    out = a.out or a.run / ("breaking" if not a.pca else f"breaking_pca{a.pca}")
    out.mkdir(parents=True, exist_ok=True)
    res, maps = run(rep, frames, cands)
    (out / "breaking.json").write_text(json.dumps(res, indent=1))
    np.savez(out / "breaking_maps.npz", _x=rep.data.x, _u=rep.data.u,
             **{k.replace(" ", ""): np.stack([v["latent"], v["data"], v["data_deg12"]])
                for k, v in maps.items() if not k.startswith("_")})
    print(report(res, out))
    plot(maps, rep.data.x, rep.data.u, out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
