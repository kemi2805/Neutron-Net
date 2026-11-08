"""Latent atlas: what does each direction of the learned latent do to the stars? (Phase 6)

Directions are the principal axes of the train codes (PCA), ordered by variance. The auto-decoder
fixes its latent only up to a reparametrisation, so the axes are a convention, but a useful one: the
leading few carry most of the variance and are reproducible across latent sizes. For each of the
first K directions v_k (code spread sigma_k along it):

  * variance fraction and the EOS features it correlates with most (Pearson, train EOS);
  * sensitivity map per channel over (x, u): |f(z + sigma_k v_k) - f(z - sigma_k v_k)| / 2 in units
    of the channel's population std, averaged over a sample of train EOS (where on the grid, and
    in which observable, a one-sigma step along v_k shows up);
  * traversals: M/M_TOV on the static row (u = 0) and on the Kepler row (u = 1), and chi on the
    Kepler row, for z = mean + t sigma_k v_k with t = -2 ... 2.

    python -m src.eval.latent_atlas RUN_DIR [--k 5] [--n-eos 100] [--device auto] [--out DIR]

Writes atlas.json (numbers), atlas.npz (maps and traversals), atlas_sensitivity.png and
atlas_traversals.png.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from src.data.frames import load_frames
from src.models.neural_field import decode_grid
from src.train import load_model, pick_device

ALIASES = {"M": ("M_over_MTOV", "M/M_TOV"), "chi": ("chi",)}


def _find(names, key):
    for a in ALIASES[key]:
        if a in names:
            return names.index(a)
    return None


def compute(run: Path, k: int = 5, n_eos: int = 100, device: str = "auto", data_path: str | None = None) -> dict:
    model, ck = load_model(Path(run) / "last.pt")
    dev = pick_device(device)
    dec = model.decoder.to(dev).eval()
    data = load_frames(data_path or ck["config"]["data"]["path"])
    names = list(ck["channel_names"])
    mean, std = np.asarray(ck["normalizer"]["mean"]), np.asarray(ck["normalizer"]["std"])
    Z = model.codes.weight.detach().numpy().astype(np.float64)
    zbar = Z.mean(0)
    U, S, Vt = np.linalg.svd(Z - zbar, full_matrices=False)
    var = S**2 / (S**2).sum()
    sig = S / np.sqrt(len(Z) - 1)
    k = min(k, len(S))
    # correlations with the EOS features of the train EOS
    pos = {e: i for i, e in enumerate(data.eos_ids)}
    rows = np.array([pos[e] for e in ck["train_eos_ids"]])
    P = (Z - zbar) @ Vt.T
    corr = {}
    if data.eos_features is not None:
        F = data.eos_features[rows].astype(np.float64)
        ok = np.isfinite(F).all(0) & (F.std(0) > 0)
        fn = [n for n, o in zip(data.feature_names, ok) if o]
        F = F[:, ok]
        for j in range(k):
            r = np.array([np.corrcoef(P[:, j], F[:, i])[0, 1] for i in range(F.shape[1])])
            order = np.argsort(-np.abs(r))
            corr[j] = [(fn[i], float(r[i])) for i in order[:6]]
    x = torch.as_tensor(data.x, dtype=torch.float32, device=dev)
    u = torch.as_tensor(data.u, dtype=torch.float32, device=dev)
    rng = np.random.default_rng(0)
    sample = rng.choice(len(Z), size=min(n_eos, len(Z)), replace=False)
    Zs = torch.as_tensor(Z[sample], dtype=torch.float32, device=dev)

    def dec_batch(zz):
        with torch.no_grad():
            return np.concatenate([decode_grid(dec, zz[i:i + 16], x, u).cpu().numpy() for i in range(0, len(zz), 16)])

    sens = np.zeros((k, len(names), len(data.x), len(data.u)))
    for j in range(k):
        step = torch.as_tensor(sig[j] * Vt[j], dtype=torch.float32, device=dev)
        sens[j] = np.abs(dec_batch(Zs + step) - dec_batch(Zs - step)).mean(0) / 2
    i_ibar = names.index("I_bar") if "I_bar" in names else None
    if i_ibar is not None:
        sens[:, i_ibar, :, 0] = np.nan                        # I_bar is 0/0 on the static row
    ts = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
    trav = np.zeros((k, len(ts), len(names), len(data.x), len(data.u)))
    for j in range(k):
        zz = torch.as_tensor(zbar[None, :] + ts[:, None] * sig[j] * Vt[j][None, :], dtype=torch.float32, device=dev)
        trav[j] = dec_batch(zz) * std[None, :, None, None] + mean[None, :, None, None]
    summary = []
    for j in range(k):
        per_ch = []
        for c, n in enumerate(names):
            m = sens[j, c]
            if np.all(np.isnan(m)):
                continue
            ix, iu = np.unravel_index(np.nanargmax(m), m.shape)
            per_ch.append({"channel": n, "mean": float(np.nanmean(m)), "max": float(np.nanmax(m)),
                           "x_at_max": float(data.x[ix]), "u_at_max": float(data.u[iu])})
        per_ch.sort(key=lambda d: -d["mean"])
        summary.append({"direction": j + 1, "variance_fraction": float(var[j]), "code_sigma": float(sig[j]),
                        "top_features": corr.get(j, []), "channels_by_mean_sensitivity": per_ch})
    return {"run": str(run), "latent_dim": int(Z.shape[1]), "variance_fractions": var.tolist(),
            "directions": summary, "_arrays": {"sens": sens, "trav": trav, "ts": ts, "x": data.x, "u": data.u,
                                               "names": np.array(names)}}


def _log_x_axis(a, size):
    from matplotlib.ticker import FixedLocator, NullFormatter, NullLocator
    a.set_xscale("log")
    a.xaxis.set_major_locator(FixedLocator([0.3, 0.5, 0.7, 1.0, 1.3]))
    a.set_xticklabels(["0.3", "0.5", "0.7", "1", "1.3"])
    a.xaxis.set_minor_locator(NullLocator())
    a.xaxis.set_minor_formatter(NullFormatter())
    a.tick_params(labelsize=size)


def plot(res: dict, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    A = res["_arrays"]
    sens, trav, ts, x, u, names = A["sens"], A["trav"], A["ts"], A["x"], A["u"], list(A["names"])
    k, C = sens.shape[0], sens.shape[1]
    fig, ax = plt.subplots(k, C, figsize=(2.1 * C, 1.9 * k + 0.6), squeeze=False)
    for j in range(k):
        vmax = np.nanmax(sens[j])
        d = res["directions"][j]
        feats = ", ".join(f"{n} {r:+.2f}" for n, r in d["top_features"][:2])
        for c in range(C):
            a = ax[j, c]
            im = a.pcolormesh(x, u, sens[j, c].T, shading="nearest", vmin=0, vmax=vmax, cmap="viridis")
            _log_x_axis(a, 6)
            if j == 0:
                a.set_title(names[c], fontsize=8)
            if c == 0:
                a.set_ylabel(f"dir {j + 1} ({d['variance_fraction']:.0%})\nu", fontsize=7)
        ax[j, -1].text(1.05, 0.5, feats, transform=ax[j, -1].transAxes, fontsize=6, va="center", rotation=90)
        fig.colorbar(im, ax=ax[j, :].tolist(), fraction=0.01, pad=0.02).ax.tick_params(labelsize=6)
    fig.suptitle("Change per +1σ step along each latent direction (channel std units); x = ε_c/ε_TOV (log), u",
                 fontsize=9)
    fig.savefig(out / "atlas_sensitivity.png", dpi=130, bbox_inches="tight")
    plt.close(fig)

    iM, ichi = _find(names, "M"), _find(names, "chi")
    panels = [(iM, 0, "M/M_TOV, static row"), (iM, -1, "M/M_TOV, Kepler row"), (ichi, -1, "chi, Kepler row")]
    panels = [p for p in panels if p[0] is not None]
    fig, ax = plt.subplots(k, len(panels), figsize=(4 * len(panels), 2.2 * k), squeeze=False)
    cols = plt.cm.coolwarm(np.linspace(0, 1, len(ts)))
    for j in range(k):
        for p, (c, col, title) in enumerate(panels):
            a = ax[j, p]
            for t, colr in zip(range(len(ts)), cols):
                a.plot(x, trav[j, t, c, :, col], color=colr, lw=1.2, label=f"{ts[t]:+.0f}σ")
            _log_x_axis(a, 7)
            if j == 0:
                a.set_title(title, fontsize=9)
            if p == 0:
                a.set_ylabel(f"direction {j + 1}", fontsize=8)
            if j == k - 1:
                a.set_xlabel("x = ε_c/ε_TOV", fontsize=8)
    ax[0, -1].legend(fontsize=7, loc="best")
    fig.tight_layout()
    fig.savefig(out / "atlas_traversals.png", dpi=130)
    plt.close(fig)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", type=Path)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--n-eos", type=int, default=100)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--data", help="override the frames path stored in the checkpoint")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args(argv)
    out = a.out or a.run / "atlas"
    out.mkdir(parents=True, exist_ok=True)
    res = compute(a.run, a.k, a.n_eos, a.device, a.data)
    arrs = res.pop("_arrays")
    np.savez_compressed(out / "atlas.npz", **arrs)
    (out / "atlas.json").write_text(json.dumps(res, indent=1))
    res["_arrays"] = arrs
    plot(res, out)
    for d in res["directions"]:
        top = ", ".join(f"{n} {r:+.2f}" for n, r in d["top_features"][:3])
        ch = ", ".join(f"{c['channel']} {c['mean']:.2f}" for c in d["channels_by_mean_sensitivity"][:3])
        print(f"direction {d['direction']} ({d['variance_fraction']:.1%}): features [{top}]; most sensitive [{ch}]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
