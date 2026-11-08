"""Physics-latent baseline: the same neural-field decoder, with each EOS's code FIXED to its
standardised EOS features instead of a learned latent (plan, Phase 6.2).

The decoder is trained on the train EOS with z = (features - mean) / std (train statistics) and
never sees a learned code. A test EOS is decoded from its features alone, with no inference, so
the comparison with the auto-decoder asks: does a latent learned from the rotating-star frames
carry more than the named physics quantities?

Feature sets: ``phys4`` = (C_TOV, M_TOV, R_1.4, log10 Lambda_1.4); ``all`` = every EOS feature of
the file (39 for the EOS/106 frames: the four above, R_1.1, R_2.0, e_TOV, n_c,TOV and c_s^2, log p
at 1..8 n_sat). Scored like the capacity sweep (src/eval/capacity_sweep.py): ``heldout`` is the
same score half of each test EOS's stars, so the numbers sit in the same table.

    python -m src.baselines.physics_latent --config configs/phase6.yaml --features phys4 \
        --epochs 400 --out runs/phase6/phys4
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from src.data.frames import ChannelNormalizer, FramesData, make_pixel_set
from src.eval.capacity_sweep import _nmse, _rel_stats
from src.eval.latent_dim import heldout_split
from src.models.neural_field import NeuralField, decode_grid, masked_mse
from src.train import load_data, pick_device

FEATURE_SETS = {"phys4": ["C_TOV", "M_TOV", "R_1p4", "log10_Lambda_1p4"], "all": None}


def feature_codes(data: FramesData, feature_set: str, train_ids: np.ndarray) -> tuple[np.ndarray, list[str], dict]:
    """Standardised features for every EOS (train mean/std), the names used, and the statistics."""
    if data.eos_features is None or data.feature_names is None:
        raise ValueError("the frames file has no eos_features / feature_names")
    names = data.feature_names if FEATURE_SETS[feature_set] is None else FEATURE_SETS[feature_set]
    idx = [data.feature_names.index(n) for n in names]
    F = data.eos_features[:, idx].astype(np.float64)
    if not np.isfinite(F).all():
        bad = [names[j] for j in range(len(names)) if not np.isfinite(F[:, j]).all()]
        raise ValueError(f"non-finite features: {bad}")
    mu, sd = F[train_ids].mean(0), F[train_ids].std(0)
    sd[sd < 1e-12] = 1.0
    return ((F - mu) / sd).astype(np.float32), list(names), {"mean": mu.tolist(), "std": sd.tolist()}


def run(cfg: dict, feature_set: str, out: Path, epochs: int) -> dict:
    cfg = copy.deepcopy(cfg)
    out.mkdir(parents=True, exist_ok=True)
    tc, mc = cfg["train"], cfg["model"]
    seed = int(cfg.get("seed", 0))
    random.seed(seed), np.random.seed(seed), torch.manual_seed(seed)
    device = pick_device(cfg.get("device", "auto"))
    data = load_data(cfg)
    norm = ChannelNormalizer.fit(data, "train")
    train_ids, test_ids = data.indices("train"), data.indices("test")
    Z, names, stats = feature_codes(data, feature_set, train_ids)
    tr = make_pixel_set(data, norm, train_ids).to(device)
    z_tr = torch.as_tensor(Z[train_ids], device=device)
    dec = NeuralField(len(names), data.n_channels, hidden=int(mc["hidden"]), n_layers=int(mc["n_layers"]),
                      n_freqs=int(mc["n_freqs"]), film_hidden=int(mc["film_hidden"]),
                      x_range=[float(data.x[0]), float(data.x[-1])], u_range=[float(data.u[0]), float(data.u[-1])],
                      log_x=bool(mc.get("log_x", True))).to(device)
    lr, bs = float(tc["lr"]), int(tc["batch_size"])
    opt = torch.optim.AdamW(dec.parameters(), lr=lr, weight_decay=float(tc["weight_decay"]))
    total = epochs * math.ceil(len(tr) / bs)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total, eta_min=lr * float(tc.get("min_lr_frac", 0.01)))
    gen = torch.Generator().manual_seed(seed)
    ck_path = out / "decoder.pt"
    t0 = time.perf_counter()
    if ck_path.exists():                                   # re-scoring a finished point
        ck = torch.load(ck_path, map_location="cpu", weights_only=True)
        dec.load_state_dict(ck["decoder"])
        loss = ck["train_loss"]
    else:
        for epoch in range(epochs):
            dec.train()
            tot, cnt = 0.0, 0
            for idx in tr.batches(bs, gen):
                rec = masked_mse(dec(z_tr[tr.eos[idx]], tr.x[idx], tr.u[idx]), tr.target[idx], tr.mask[idx])
                opt.zero_grad(set_to_none=True)
                rec.backward()
                opt.step()
                sched.step()
                tot, cnt = tot + rec.item() * len(idx), cnt + len(idx)
            loss = tot / max(cnt, 1)
            if (epoch + 1) % 50 == 0 or epoch + 1 == epochs:
                print(f"epoch {epoch + 1:4d}/{epochs} train {loss:.3e}", flush=True)
        torch.save({"decoder": dec.state_dict(), "train_loss": loss, "features": names, "feature_stats": stats,
                    "normalizer": norm.state_dict()}, ck_path)
    t_train = time.perf_counter() - t0
    dec.eval()
    x = torch.as_tensor(data.x, dtype=torch.float32, device=device)
    u = torch.as_tensor(data.u, dtype=torch.float32, device=device)

    def decode(ids):
        z = torch.as_tensor(Z[ids], device=device)
        with torch.no_grad():
            return np.concatenate([decode_grid(dec, z[i:i + 16], x, u).cpu().numpy() for i in range(0, len(z), 16)])

    res = {}
    for tag, ids in (("capacity", train_ids), ("unseen", test_ids)):
        pn, tn, m = decode(ids), norm.transform(data.frames[ids]), data.mask[ids]
        res[tag] = {"nmse": _nmse(pn, np.nan_to_num(tn), m),
                    "rel": _rel_stats(norm.inverse(pn), data.frames[ids], m, data.channel_names, data.u)}
    _, score_sel = heldout_split(data, test_ids, 0.5, 0)
    pn, tn, m = decode(test_ids), norm.transform(data.frames[test_ids]), data.mask[test_ids] & score_sel[:, None]
    res["heldout"] = {"nmse": _nmse(pn, np.nan_to_num(tn), m),
                      "rel": _rel_stats(norm.inverse(pn), data.frames[test_ids], m, data.channel_names, data.u)}
    summary = {"model": dict(mc, latent_dim=len(names)), "kind": f"physics latent ({feature_set})",
               "features": names, "epochs": epochs, "decoder_params": int(sum(p.numel() for p in dec.parameters())),
               "train_seconds": round(t_train, 1), "final_train_loss": loss, "device": str(device),
               "n_train": len(train_ids), "n_test": len(test_ids), "results": res}
    (out / "results.json").write_text(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/phase6.yaml")
    ap.add_argument("--features", choices=sorted(FEATURE_SETS), default="phys4")
    ap.add_argument("--epochs", type=int, default=400)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--data", help="override data.path")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text())
    if a.seed is not None:
        cfg["seed"] = a.seed
    if a.data:
        cfg["data"]["path"] = a.data
    s = run(cfg, a.features, a.out, a.epochs)
    print(json.dumps({k: v["nmse"] for k, v in s["results"].items()}, indent=1))


if __name__ == "__main__":
    main()
