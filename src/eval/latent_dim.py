"""Choose dim(z) honestly: held-out-pixel error vs latent dimension, compared with PCA-k.

For every latent dimension d an auto-decoder is trained (or resumed) on the train EOS. Then, for each
EOS of the evaluation split, its valid stars are split at random into two halves: the code z is fitted
on half A with the decoder frozen, and the reconstruction error is measured on half B. PCA-k (k = d) on
the same normalised train frames is scored the same way (coefficients from half A by masked least
squares). The "mean" column is the train-mean frame (PCA-0). Errors are MSE in normalised units.

    python -m src.eval.latent_dim --config configs/default.yaml --dims 1 2 3 4 6 8 --epochs 200
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
from pathlib import Path

import numpy as np
import torch
import yaml

from src.baselines.pca import MaskedPCA
from src.data.frames import ChannelNormalizer, FramesData, make_pixel_set
from src.models.neural_field import infer_latents, masked_mse
from src.train import load_data, load_model, train


def heldout_split(data: FramesData, eos_index: np.ndarray, frac: float = 0.5, seed: int = 0):
    """Per EOS, a random half of its usable stars -> (fit_sel, score_sel), each bool (K, N_x, N_u)."""
    rng = np.random.default_rng(seed)
    usable = data.mask[eos_index].any(axis=1)
    fit = np.zeros_like(usable)
    for k in range(len(eos_index)):
        pix = np.flatnonzero(usable[k])
        chosen = rng.permutation(pix)[: int(round(frac * len(pix)))]
        fit[k].flat[chosen] = True
    return fit, usable & ~fit


def eval_autodecoder(model, data, norm, eos_index, fit_sel, score_sel, steps=500, lr=2e-2, latent_reg=1e-4, device="cpu") -> float:
    model = model.to(device)
    fit_px = make_pixel_set(data, norm, eos_index, fit_sel).to(device)
    score_px = make_pixel_set(data, norm, eos_index, score_sel).to(device)
    z, _ = infer_latents(model.decoder, fit_px, steps, lr, latent_reg)
    with torch.no_grad():
        pred = model.decoder(z[score_px.eos], score_px.x, score_px.u)
        return masked_mse(pred, score_px.target, score_px.mask).item()


def eval_pca(data, norm, train_index, eos_index, k, fit_sel, score_sel) -> float:
    xtr = norm.transform(data.frames[train_index]).reshape(len(train_index), -1)
    pca = MaskedPCA(k).fit(xtr, data.mask[train_index].reshape(len(train_index), -1))
    x = norm.transform(data.frames[eos_index]).reshape(len(eos_index), -1)
    m = data.mask[eos_index]
    m_fit = (m & fit_sel[:, None]).reshape(len(eos_index), -1)
    m_score = (m & score_sel[:, None]).reshape(len(eos_index), -1)
    xhat = pca.decode(pca.encode(x, m_fit))
    return float(((xhat - x)[m_score] ** 2).mean())


def run(cfg: dict, dims, epochs: int | None, out_dir: str | Path, split: str = "test", frac: float = 0.5,
        seed: int = 0, infer_steps: int = 500) -> list[dict]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    data = load_data(cfg)
    norm = ChannelNormalizer.fit(data, "train")
    train_idx, eval_idx = data.indices("train"), data.indices(split)
    if len(eval_idx) == 0:
        raise ValueError(f"no EOS in split {split!r}")
    fit_sel, score_sel = heldout_split(data, eval_idx, frac, seed)
    infer_lr, latent_reg = float(cfg["train"]["val_infer_lr"]), float(cfg["train"]["latent_reg"])
    mean_err = eval_pca(data, norm, train_idx, eval_idx, 0, fit_sel, score_sel)

    rows = []
    for d in dims:
        c = copy.deepcopy(cfg)
        c["model"]["latent_dim"] = int(d)
        c["out_dir"], c["resume"] = str(out / f"dim_{d}"), "auto"
        if epochs is not None:
            c["train"]["epochs"] = int(epochs)
        train(c)
        model, ck = load_model(out / f"dim_{d}" / "last.pt")
        ad_norm = ChannelNormalizer.from_state_dict(ck["normalizer"])
        ad = eval_autodecoder(model, data, ad_norm, eval_idx, fit_sel, score_sel, infer_steps, infer_lr, latent_reg)
        pca = eval_pca(data, norm, train_idx, eval_idx, int(d), fit_sel, score_sel)
        rows.append({"dim": int(d), "autodecoder_mse": ad, "pca_mse": pca, "mean_mse": mean_err})
        print(f"[latent_dim] d={d}: autodecoder {ad:.3e} | PCA-{d} {pca:.3e} | mean {mean_err:.3e}", flush=True)

    (out / "results.json").write_text(json.dumps(rows, indent=2))
    with open(out / "results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(5, 3.5))
        ds = [r["dim"] for r in rows]
        ax.semilogy(ds, [r["autodecoder_mse"] for r in rows], "o-", label="auto-decoder")
        ax.semilogy(ds, [r["pca_mse"] for r in rows], "s--", label="PCA-k")
        ax.axhline(mean_err, color="gray", lw=1, label="train mean")
        ax.set(xlabel="dim(z) = k", ylabel=f"held-out-pixel MSE ({split})")
        ax.legend()
        fig.tight_layout()
        fig.savefig(out / "latent_dim.png", dpi=150)
        plt.close(fig)
    except Exception as e:  # plotting is a convenience; never fail the evaluation over it
        print(f"[latent_dim] plot skipped: {e}")
    return rows


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--dims", type=int, nargs="+", default=[1, 2, 3, 4, 6, 8])
    p.add_argument("--epochs", type=int)
    p.add_argument("--out", default="runs/latent_dim")
    p.add_argument("--split", default="test", choices=["val", "test"])
    p.add_argument("--frac", type=float, default=0.5, help="fraction of each EOS's stars used to fit z")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--infer-steps", type=int, default=500)
    p.add_argument("--device", help="override config device")
    a = p.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text())
    if a.device:
        cfg["device"] = a.device
    run(cfg, a.dims, a.epochs, a.out, a.split, a.frac, a.seed, a.infer_steps)


if __name__ == "__main__":
    main()
