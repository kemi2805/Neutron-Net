"""Is the network large enough? Train one configuration and score it against PCA.

One sweep point = (hidden, n_layers, n_freqs, latent_dim). After training on the train EOS:

* capacity      reconstruction of the TRAIN EOS with their learned codes
* unseen        TEST EOS, code fitted on all their stars (decoder frozen)
* heldout       TEST EOS, code fitted on half of each EOS's stars, scored on the other half
                (the honest measure: no star scored was used to fit anything)

Each is compared with PCA-k (k = latent_dim) fitted on the same train frames and scored the
same way. Errors are reported in physical units, per channel, as
    rel = |prediction - truth| / max(|truth|, floor)   (median and 99th percentile)
plus the normalised MSE. Results go to OUT/results.json.

    python -m src.eval.capacity_sweep --config configs/capacity.yaml \
        --hidden 256 --layers 6 --freqs 8 --latent 8 --epochs 400 --out runs/capacity/M_f8_z8

``python -m src.eval.capacity_sweep --summarize runs/capacity`` collects all points into a table.
"""
from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from src.baselines.pca import MaskedPCA
from src.data.frames import ChannelNormalizer, FramesData, make_pixel_set
from src.eval.latent_dim import heldout_split
from src.models.neural_field import decode_grid, infer_latents
from src.train import load_data, load_model, pick_device, train

FLOOR = 1e-3


def _rel_stats(pred: np.ndarray, truth: np.ndarray, mask: np.ndarray, names) -> dict:
    """pred/truth: (K, C, Nx, Nu) physical units; mask: same shape bool."""
    out = {}
    for c, n in enumerate(names):
        m = mask[:, c]
        if not m.any():
            continue
        rel = np.abs(pred[:, c][m] - truth[:, c][m]) / np.maximum(np.abs(truth[:, c][m]), FLOOR)
        out[n] = {"median": float(np.median(rel)), "p99": float(np.quantile(rel, 0.99)),
                  "max": float(rel.max())}
    return out


def _nmse(pred_n: np.ndarray, truth_n: np.ndarray, mask: np.ndarray) -> float:
    return float(((pred_n - truth_n)[mask] ** 2).mean())


def _decode(model, z, data: FramesData, device) -> np.ndarray:
    x = torch.as_tensor(data.x, dtype=torch.float32, device=device)
    u = torch.as_tensor(data.u, dtype=torch.float32, device=device)
    with torch.no_grad():
        out = [decode_grid(model.decoder, z[i:i + 16], x, u).cpu().numpy() for i in range(0, len(z), 16)]
    return np.concatenate(out)


def evaluate(model, norm: ChannelNormalizer, data: FramesData, train_ids, test_ids, k_pca: int,
             device, infer_steps: int, infer_lr: float, latent_reg: float, seed: int = 0) -> dict:
    model = model.to(device)
    names = data.channel_names
    res = {}

    # capacity: train EOS with their learned codes
    with torch.no_grad():
        z_train = model.codes.weight.detach()
    pred_n = _decode(model, z_train, data, device)
    tr_n, tr_m = norm.transform(data.frames[train_ids]), data.mask[train_ids]
    res["capacity"] = {"nmse": _nmse(pred_n, np.nan_to_num(tr_n), tr_m),
                       "rel": _rel_stats(norm.inverse(pred_n), data.frames[train_ids], tr_m, names)}

    # unseen and held-out: test EOS
    te_n, te_m = norm.transform(data.frames[test_ids]), data.mask[test_ids]
    fit_sel, score_sel = heldout_split(data, test_ids, 0.5, seed)
    for tag, fit in (("unseen", None), ("heldout", fit_sel)):
        px = make_pixel_set(data, norm, test_ids, fit).to(device)
        z, _ = infer_latents(model.decoder, px, infer_steps, infer_lr, latent_reg)
        pred_n = _decode(model, z, data, device)
        score_m = te_m if fit is None else te_m & score_sel[:, None]
        res[tag] = {"nmse": _nmse(pred_n, np.nan_to_num(te_n), score_m),
                    "rel": _rel_stats(norm.inverse(pred_n), data.frames[test_ids], score_m, names)}

    # PCA-k baseline, same splits and scoring
    xtr = np.nan_to_num(tr_n).reshape(len(train_ids), -1)
    pca = MaskedPCA(k_pca).fit(xtr, tr_m.reshape(len(train_ids), -1))
    x_te = np.nan_to_num(te_n).reshape(len(test_ids), -1)
    shape = te_n.shape
    for tag, fit in (("pca_capacity", None), ("pca_unseen", None), ("pca_heldout", fit_sel)):
        if tag == "pca_capacity":
            xr = pca.decode(pca.encode(xtr, tr_m.reshape(len(train_ids), -1))).reshape(tr_n.shape)
            res[tag] = {"nmse": _nmse(xr, np.nan_to_num(tr_n), tr_m),
                        "rel": _rel_stats(norm.inverse(xr), data.frames[train_ids], tr_m, names)}
            continue
        m_fit = te_m if fit is None else te_m & fit[:, None]
        xr = pca.decode(pca.encode(x_te, m_fit.reshape(len(test_ids), -1))).reshape(shape)
        score_m = te_m if fit is None else te_m & score_sel[:, None]
        res[tag] = {"nmse": _nmse(xr, np.nan_to_num(te_n), score_m),
                    "rel": _rel_stats(norm.inverse(xr), data.frames[test_ids], score_m, names)}
    return res


def run(cfg: dict, out: Path, epochs: int, infer_steps: int) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    cfg = copy.deepcopy(cfg)
    cfg["out_dir"], cfg["resume"] = str(out), "auto"
    cfg["train"]["epochs"] = int(epochs)
    t0 = time.perf_counter()
    tr_info = train(cfg)
    t_train = time.perf_counter() - t0
    data = load_data(cfg)
    model, ck = load_model(out / "last.pt")
    norm = ChannelNormalizer.from_state_dict(ck["normalizer"])
    id_pos = {e: i for i, e in enumerate(data.eos_ids)}
    train_ids = np.array([id_pos[e] for e in ck["train_eos_ids"]])
    test_ids = data.indices("test")
    device = pick_device(cfg.get("device", "auto"))
    res = evaluate(model, norm, data, train_ids, test_ids, int(cfg["model"]["latent_dim"]), device,
                   infer_steps, float(cfg["train"]["val_infer_lr"]), float(cfg["train"]["latent_reg"]))
    n_params = sum(p.numel() for p in model.decoder.parameters())
    summary = {"model": cfg["model"], "epochs": epochs, "decoder_params": int(n_params),
               "train_seconds": round(t_train, 1), "final_train_loss": tr_info.get("train_loss"),
               "device": str(device), "torch": torch.__version__, "n_train": len(train_ids),
               "n_test": len(test_ids), "results": res}
    (out / "results.json").write_text(json.dumps(summary, indent=2))
    return summary


def summarize(root: Path) -> None:
    rows = []
    for p in sorted(root.glob("*/results.json")):
        s = json.loads(p.read_text())
        r, m = s["results"], s["model"]
        med = lambda key: np.median([v["median"] for v in r[key]["rel"].values()])
        p99 = lambda key: np.max([v["p99"] for v in r[key]["rel"].values()])
        rows.append((p.parent.name, m["hidden"], m["n_layers"], m["n_freqs"], m["latent_dim"],
                     s["decoder_params"], s["train_seconds"],
                     med("capacity"), med("heldout"), p99("heldout"), med("pca_heldout"), p99("pca_heldout")))
    hdr = ("point", "hidden", "layers", "freqs", "z", "params", "train_s",
           "cap_med", "heldout_med", "heldout_p99max", "pca_heldout_med", "pca_p99max")
    print(" ".join(f"{h:>14s}" for h in hdr))
    for row in rows:
        print(" ".join(f"{v:>14}" if isinstance(v, (str, int)) else f"{v:>14.2e}" for v in row))
    (root / "summary.json").write_text(json.dumps([dict(zip(hdr, r)) for r in rows], indent=2, default=float))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/capacity.yaml")
    ap.add_argument("--hidden", type=int)
    ap.add_argument("--layers", type=int)
    ap.add_argument("--freqs", type=int)
    ap.add_argument("--latent", type=int)
    ap.add_argument("--epochs", type=int, default=400)
    ap.add_argument("--infer-steps", type=int, default=1000)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--summarize", type=Path)
    a = ap.parse_args()
    if a.summarize:
        summarize(a.summarize)
        return
    cfg = yaml.safe_load(Path(a.config).read_text())
    for k, v in (("hidden", a.hidden), ("n_layers", a.layers), ("n_freqs", a.freqs), ("latent_dim", a.latent)):
        if v is not None:
            cfg["model"][k] = int(v)
    s = run(cfg, a.out, a.epochs, a.infer_steps)
    r = s["results"]
    print(json.dumps({k: {"nmse": v["nmse"]} for k, v in r.items()}, indent=1))


if __name__ == "__main__":
    main()
