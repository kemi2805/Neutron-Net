"""Is the network large enough? Train one configuration and score it against PCA.

One sweep point = (hidden, n_layers, n_freqs, latent_dim). After training on the train EOS:

* capacity      reconstruction of the TRAIN EOS with their learned codes
* train_refit   TRAIN EOS again, but codes re-fitted from z = 0 like for test EOS (diagnostic:
                separates "inference does not find the code" from "decoder does not generalise")
* unseen        TEST EOS, code fitted on all their stars (decoder frozen)
* heldout       TEST EOS, code fitted on half of each EOS's stars, scored on the other half
                (the honest measure: no star scored was used to fit anything)

Each is compared with PCA-k (k = latent_dim) fitted on the same train frames and scored the
same way. Errors are reported in physical units, per channel, as
    rel = |prediction - truth| / max(|truth|, floor)   (median and 99th percentile)
over all stars and over rotating stars only (u > 0; chi, Omega/Omega_K, T/W, eta are exactly 0 at
u = 0, so the static column is scored by its absolute error), plus the normalised MSE. Results go to
OUT/results.json, inferred test codes and predicted test frames to OUT/test_predictions.npz.
Re-running a finished point skips training and scores it again.

    python -m src.eval.capacity_sweep --config configs/capacity.yaml \
        --hidden 256 --layers 6 --freqs 8 --latent 8 --epochs 400 --out runs/capacity/M_f8_z8

``python -m src.eval.capacity_sweep --summarize runs/capacity`` collects all points into a table.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from src.baselines.pca import MaskedPCA
from src.data.frames import ChannelNormalizer, FramesData, make_pixel_set
from src.eval.latent_dim import heldout_split
from src.models.neural_field import decode_grid, infer_latents, infer_latents_multistart
from src.train import load_data, load_model, pick_device, train

FLOOR = 1e-3


def _rel_stats(pred: np.ndarray, truth: np.ndarray, mask: np.ndarray, names, u: np.ndarray) -> dict:
    """pred/truth: (K, C, Nx, Nu) physical units; mask: same shape bool; u: (Nu,).

    ``median/p99/max``: relative error |pred - truth| / max(|truth|, FLOOR) over all usable stars.
    ``rot_*``: the same over rotating stars only (u > 0). chi, Omega/Omega_K, T/W and eta are exactly 0
    for static stars (u = 0), where the floor turns absolute errors of ~1e-4 into relative errors of
    ~0.1 that dominate the 99th percentile, so the static column is scored by its absolute error
    instead (``static_abs_p99``, ``static_abs_max``, physical units).
    """
    rot = np.asarray(u) > 0  # broadcasts over the last (u) axis
    out = {}
    for c, n in enumerate(names):
        m = mask[:, c]
        if not m.any():
            continue
        err = np.abs(pred[:, c] - truth[:, c])
        rel = err / np.maximum(np.abs(truth[:, c]), FLOOR)
        s = {"median": float(np.median(rel[m])), "p99": float(np.quantile(rel[m], 0.99)),
             "max": float(rel[m].max())}
        mr, ms = m & rot, m & ~rot
        if mr.any():
            s.update(rot_median=float(np.median(rel[mr])), rot_p99=float(np.quantile(rel[mr], 0.99)),
                     rot_max=float(rel[mr].max()))
        if ms.any():
            s.update(static_abs_p99=float(np.quantile(err[ms], 0.99)), static_abs_max=float(err[ms].max()))
        out[n] = s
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
             device, infer_steps: int, infer_lr: float, latent_reg: float, seed: int = 0,
             keep: dict | None = None, infer_starts: int = 0, pca: bool = True, infer_workers: int = 1) -> dict:
    """Scores as described in the module docstring. ``keep``, if given, receives the inferred test
    codes and predicted test frames (physical units) as numpy arrays. ``infer_starts`` > 0 fits every
    code from z = 0 and from that many learned training codes (``infer_latents_multistart``); for
    train_refit the bank leaves out the EOS being refitted; ``infer_workers``: processes for these fits (CPU). ``pca=False`` skips the PCA-k baseline,
    which does not depend on the decoder (src.eval.reinfer copies it from the scored run)."""
    model = model.to(device)
    starts_info = {}

    def infer(px, bank, tag):
        if infer_starts <= 0:
            return infer_latents(model.decoder, px, infer_steps, infer_lr, latent_reg)[0]
        z, _, info = infer_latents_multistart(model.decoder, px, bank, infer_starts, infer_steps, infer_lr,
                                              latent_reg, seed=seed, workers=infer_workers)
        starts_info[tag] = info
        return z

    names, u = data.channel_names, data.u
    res = {}

    # capacity: train EOS with their learned codes
    with torch.no_grad():
        z_train = model.codes.weight.detach()
    pred_n = _decode(model, z_train, data, device)
    tr_n, tr_m = norm.transform(data.frames[train_ids]), data.mask[train_ids]
    res["capacity"] = {"nmse": _nmse(pred_n, np.nan_to_num(tr_n), tr_m),
                       "rel": _rel_stats(norm.inverse(pred_n), data.frames[train_ids], tr_m, names, u)}

    # train_refit: codes re-fitted from zero for as many train EOS as there are test EOS (decoder
    # frozen, same inference as for the test EOS). Close to `capacity` -> the inference finds the
    # codes and any capacity/unseen gap is generalisation; close to `unseen` -> the inference is
    # the bottleneck (codes the decoder can use exist but are not found from z = 0).
    sub = np.arange(min(len(train_ids), len(test_ids)))
    px = make_pixel_set(data, norm, train_ids[sub]).to(device)
    others = np.ones(len(train_ids), bool)
    others[sub] = False
    z = infer(px, z_train[torch.as_tensor(others)], "train_refit")
    pred_n = _decode(model, z, data, device)
    res["train_refit"] = {"nmse": _nmse(pred_n, np.nan_to_num(tr_n[sub]), tr_m[sub]),
                          "nmse_learned_codes": _nmse(_decode(model, z_train[sub], data, device),
                                                      np.nan_to_num(tr_n[sub]), tr_m[sub]),
                          "code_rms_dist": float((z - z_train[sub]).pow(2).sum(1).mean().sqrt()),
                          "code_rms": float(z_train.pow(2).sum(1).mean().sqrt()),
                          "rel": _rel_stats(norm.inverse(pred_n), data.frames[train_ids[sub]], tr_m[sub], names, u)}

    # unseen and held-out: test EOS
    te_n, te_m = norm.transform(data.frames[test_ids]), data.mask[test_ids]
    fit_sel, score_sel = heldout_split(data, test_ids, 0.5, seed)
    for tag, fit in (("unseen", None), ("heldout", fit_sel)):
        px = make_pixel_set(data, norm, test_ids, fit).to(device)
        z = infer(px, z_train, tag)
        pred_n = _decode(model, z, data, device)
        score_m = te_m if fit is None else te_m & score_sel[:, None]
        pred = norm.inverse(pred_n)
        res[tag] = {"nmse": _nmse(pred_n, np.nan_to_num(te_n), score_m),
                    "rel": _rel_stats(pred, data.frames[test_ids], score_m, names, u)}
        if keep is not None:
            keep[f"z_{tag}"], keep[f"pred_{tag}"] = z.cpu().numpy(), pred.astype(np.float32)

    # PCA-k baseline, same splits and scoring
    xtr = np.nan_to_num(tr_n).reshape(len(train_ids), -1)
    pca_model = MaskedPCA(k_pca).fit(xtr, tr_m.reshape(len(train_ids), -1)) if pca else None
    x_te = np.nan_to_num(te_n).reshape(len(test_ids), -1)
    shape = te_n.shape
    for tag, fit in (("pca_capacity", None), ("pca_unseen", None), ("pca_heldout", fit_sel)) if pca else ():
        if tag == "pca_capacity":
            xr = pca_model.decode(pca_model.encode(xtr, tr_m.reshape(len(train_ids), -1))).reshape(tr_n.shape)
            res[tag] = {"nmse": _nmse(xr, np.nan_to_num(tr_n), tr_m),
                        "rel": _rel_stats(norm.inverse(xr), data.frames[train_ids], tr_m, names, u)}
            continue
        m_fit = te_m if fit is None else te_m & fit[:, None]
        xr = pca_model.decode(pca_model.encode(x_te, m_fit.reshape(len(test_ids), -1))).reshape(shape)
        score_m = te_m if fit is None else te_m & score_sel[:, None]
        res[tag] = {"nmse": _nmse(xr, np.nan_to_num(te_n), score_m),
                    "rel": _rel_stats(norm.inverse(xr), data.frames[test_ids], score_m, names, u)}
    if starts_info:
        res["infer_starts"] = {"n_starts": infer_starts, **starts_info}
    if keep is not None:
        keep["test_eos_ids"] = np.asarray([str(data.eos_ids[i]) for i in test_ids])
        keep["heldout_score_sel"] = score_sel
    return res


def run(cfg: dict, out: Path, epochs: int, infer_steps: int) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    cfg = copy.deepcopy(cfg)
    cfg["out_dir"], cfg["resume"] = str(out), "auto"
    cfg["train"]["epochs"] = int(epochs)
    prev = json.loads((out / "results.json").read_text()) if (out / "results.json").exists() else None
    t0 = time.perf_counter()
    tr_info = train(cfg)
    t_train = time.perf_counter() - t0
    if prev is not None and not np.isfinite(tr_info.get("train_loss", np.nan)) and prev.get("epochs") == epochs:
        # re-scoring a finished point (train() ran no epochs): keep the original training record
        t_train, tr_info["train_loss"] = prev["train_seconds"], prev["final_train_loss"]
    data = load_data(cfg)
    model, ck = load_model(out / "last.pt")
    norm = ChannelNormalizer.from_state_dict(ck["normalizer"])
    id_pos = {e: i for i, e in enumerate(data.eos_ids)}
    train_ids = np.array([id_pos[e] for e in ck["train_eos_ids"]])
    test_ids = data.indices("test")
    device = pick_device(cfg.get("device", "auto"))
    keep = {}
    t0 = time.perf_counter()
    res = evaluate(model, norm, data, train_ids, test_ids, int(cfg["model"]["latent_dim"]), device,
                   infer_steps, float(cfg["train"]["val_infer_lr"]), float(cfg["train"]["latent_reg"]),
                   keep=keep)
    t_eval = time.perf_counter() - t0
    np.savez_compressed(out / "test_predictions.npz", **keep)
    n_params = sum(p.numel() for p in model.decoder.parameters())
    summary = {"model": cfg["model"], "seed": int(cfg.get("seed", 0)), "epochs": epochs, "decoder_params": int(n_params),
               "train_seconds": round(t_train, 1), "eval_seconds": round(t_eval, 1),
               "final_train_loss": tr_info.get("train_loss"), "best_val": tr_info.get("best_val"),
               "infer_steps": infer_steps, "device": str(device), "torch": torch.__version__,
               "n_train": len(train_ids), "n_test": len(test_ids),
               "train_subset": cfg["data"].get("train_subset"), "train_subset_seed": cfg["data"].get("train_subset_seed"),
               "train_effective": ck.get("train_effective"), "results": res}
    (out / "results.json").write_text(json.dumps(summary, indent=2))
    return summary


def summarize(root: Path) -> None:
    """One row per point. nmse_*: normalised MSE. *_med: median over channels of the per-channel
    median relative error. *_rp99: worst channel's 99th-percentile relative error on rotating stars
    (u > 0). static_abs: worst channel's largest absolute error on static stars (u = 0). Columns a
    results.json predates are NaN (re-run the point to re-score it; finished training is skipped)."""
    rows = []
    for p in sorted(root.glob("*/results.json")):
        s = json.loads(p.read_text())
        r, m = s["results"], s["model"]

        def agg(key, stat, fn):
            vals = [v[stat] for v in r.get(key, {}).get("rel", {}).values() if stat in v]
            return float(fn(vals)) if vals else math.nan

        nmse = lambda key: r[key]["nmse"] if key in r else math.nan
        rows.append((p.parent.name, m["hidden"], m["n_layers"], m["n_freqs"], m["latent_dim"],
                     s["decoder_params"], s["train_seconds"],
                     nmse("capacity"), nmse("train_refit"), nmse("heldout"), nmse("pca_heldout"),
                     agg("heldout", "median", np.median), agg("heldout", "rot_p99", np.max),
                     agg("heldout", "static_abs_max", np.max),
                     agg("pca_heldout", "median", np.median), agg("pca_heldout", "rot_p99", np.max)))
    hdr = ("point", "hidden", "layers", "freqs", "z", "params", "train_s",
           "nmse_cap", "nmse_refit", "nmse_held", "nmse_pca_held",
           "held_med", "held_rp99", "static_abs", "pca_med", "pca_rp99")
    w = max([len(h) for h in hdr] + [len(r[0]) for r in rows]) + 1
    print(" ".join(f"{h:>{w}s}" for h in hdr))
    for row in rows:
        print(" ".join(f"{v:>{w}}" if isinstance(v, (str, int)) else f"{v:>{w}.2e}" for v in row))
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
    ap.add_argument("--seed", type=int, help="override the config seed (code init and batch order)")
    ap.add_argument("--data", help="override data.path")
    ap.add_argument("--train-subset", type=int,
                    help="train on a nested random subset of N train EOS (data.train_subset; subset seed = "
                         "--subset-seed, default the run seed) with as many optimiser steps as on all of them")
    ap.add_argument("--subset-seed", type=int, help="data.train_subset_seed")
    ap.add_argument("--equal-epochs", action="store_true",
                    help="with --train-subset: keep --epochs as given (fewer optimiser steps than on all EOS)")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--summarize", type=Path)
    a = ap.parse_args()
    if a.summarize:
        summarize(a.summarize)
        return
    cfg = yaml.safe_load(Path(a.config).read_text())
    if a.seed is not None:
        cfg["seed"] = int(a.seed)
    if a.data:
        cfg["data"]["path"] = a.data
    if a.train_subset is not None:
        cfg["data"]["train_subset"] = int(a.train_subset)
        cfg["train"]["match_full_steps"] = not a.equal_epochs
    if a.subset_seed is not None:
        cfg["data"]["train_subset_seed"] = int(a.subset_seed)
    for k, v in (("hidden", a.hidden), ("n_layers", a.layers), ("n_freqs", a.freqs), ("latent_dim", a.latent)):
        if v is not None:
            cfg["model"][k] = int(v)
    s = run(cfg, a.out, a.epochs, a.infer_steps)
    r = s["results"]
    print(json.dumps({k: {"nmse": v["nmse"]} for k, v in r.items() if isinstance(v, dict) and "nmse" in v}, indent=1))


if __name__ == "__main__":
    main()
