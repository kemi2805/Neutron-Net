"""Train the auto-decoder on frames.h5:  python -m src.train --config configs/default.yaml

Loss = masked MSE (normalised channels) + latent_reg * mean ||z||^2. AdamW (decoder with weight decay,
codes without), cosine LR per step. Validation fits fresh codes for the val EOS with the decoder
frozen (deterministic: zero init, full batch). Checkpoints hold only tensors and plain Python
objects, so they load with ``torch.load(..., weights_only=True)``.
"""
from __future__ import annotations

import argparse
import copy
import math
import os
import random
from pathlib import Path

import numpy as np
import torch
import yaml

from src.data.frames import ChannelNormalizer, load_frames, make_pixel_set, nested_subset
from src.data.synthetic import write_synthetic_frames
from src.models.neural_field import AutoDecoder, infer_latents, masked_mse


def pick_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def rng_state(gen: torch.Generator) -> dict:
    np_state = np.random.get_state()
    state = {
        "torch": torch.get_rng_state(),
        "shuffle": gen.get_state(),
        "python": random.getstate(),
        "numpy": [np_state[0], np_state[1].tolist(), *[float(v) if isinstance(v, float) else int(v) for v in np_state[2:]]],
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def set_rng_state(state: dict, gen: torch.Generator) -> None:
    torch.set_rng_state(state["torch"])
    gen.set_state(state["shuffle"])
    random.setstate(tuple(tuple(v) if isinstance(v, list) else v for v in state["python"]))
    n = state["numpy"]
    np.random.set_state((n[0], np.asarray(n[1], dtype=np.uint32), *n[2:]))
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


def load_data(cfg: dict):
    dcfg = cfg["data"]
    path = Path(dcfg["path"])
    if not path.exists():
        if not dcfg.get("synthetic_if_missing", False):
            raise FileNotFoundError(path)
        print(f"[data] {path} not found -> writing SYNTHETIC frames there")
        write_synthetic_frames(path, **dcfg.get("synthetic", {}))
    return load_frames(path)


def load_model(path: str | Path, map_location="cpu") -> tuple[AutoDecoder, dict]:
    ck = torch.load(path, map_location=map_location, weights_only=True)
    model = AutoDecoder(**ck["model_kwargs"])
    model.load_state_dict(ck["model"])
    return model.eval(), ck


def train(cfg: dict) -> dict:
    cfg = copy.deepcopy(cfg)
    tc, out = cfg["train"], Path(cfg["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    seed = int(cfg.get("seed", 0))
    random.seed(seed), np.random.seed(seed), torch.manual_seed(seed)
    device = pick_device(cfg.get("device", "auto"))
    print(f"[env] torch {torch.__version__} cuda={torch.version.cuda} hip={getattr(torch.version, 'hip', None)} device={device}")

    data = load_data(cfg)
    norm = ChannelNormalizer.fit(data, "train")  # always the full train split (comparable runs)
    train_idx = data.indices("train")
    n_sub = cfg["data"].get("train_subset")
    if n_sub is not None and int(n_sub) < len(train_idx):
        # data.train_subset: train on a nested random subset of the train EOS (seed:
        # data.train_subset_seed, default the run's seed). train.match_full_steps scales epochs,
        # val_every and ckpt_every by n_full / n, so the run takes as many optimiser steps as on all.
        sub_seed = int(cfg["data"].get("train_subset_seed", seed))
        f = len(train_idx) / int(n_sub)
        train_idx = nested_subset(train_idx, int(n_sub), sub_seed)
        tc = dict(tc)  # cfg (saved in checkpoints, re-used on resume) keeps the reference values
        if tc.get("match_full_steps", False):
            for key in ("epochs", "val_every", "ckpt_every"):
                tc[key] = max(1, round(int(tc[key]) * f))
        print(f"[data] train subset: {len(train_idx)} EOS (seed {sub_seed}), epochs {tc['epochs']}")
    tr = make_pixel_set(data, norm, train_idx).to(device)
    va = make_pixel_set(data, norm, data.indices("val")).to(device)
    mkw = dict(cfg["model"], n_codes=tr.n_codes, n_channels=data.n_channels,
               x_range=[float(data.x[0]), float(data.x[-1])], u_range=[float(data.u[0]), float(data.u[-1])])
    model = AutoDecoder(**mkw).to(device)

    lr, bs, epochs = float(tc["lr"]), int(tc["batch_size"]), int(tc["epochs"])
    latent_reg = float(tc["latent_reg"])
    opt = torch.optim.AdamW([
        {"params": model.decoder.parameters(), "weight_decay": float(tc["weight_decay"])},
        {"params": model.codes.parameters(), "lr": float(tc["lr_codes"]), "weight_decay": 0.0},
    ], lr=lr)
    total_steps = epochs * math.ceil(len(tr) / bs)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=lr * float(tc.get("min_lr_frac", 0.01)))
    gen = torch.Generator().manual_seed(seed)
    start_epoch, step, best, val = 0, 0, math.inf, None

    resume = cfg.get("resume")
    if resume == "auto":
        resume = out / "last.pt" if (out / "last.pt").exists() else None
    if resume:
        ck = torch.load(resume, map_location="cpu", weights_only=True)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        sched.load_state_dict(ck["scheduler"])
        sched.T_max = total_steps  # in case `epochs` was raised for the resumed run
        set_rng_state(ck["rng"], gen)
        start_epoch, step, best, val = ck["epoch"], ck["step"], ck["best_val"], ck.get("val_loss")
        print(f"[resume] {resume}: {start_epoch} epochs / {step} steps done")

    writer = None
    if cfg.get("tensorboard", True):
        from torch.utils.tensorboard import SummaryWriter
        writer = SummaryWriter(out / "tb")

    def save(name: str, epoch: int) -> None:
        ck = {"model": model.state_dict(), "optimizer": opt.state_dict(), "scheduler": sched.state_dict(),
              "epoch": epoch, "step": step, "best_val": best, "val_loss": val, "config": cfg,
              "model_kwargs": mkw, "normalizer": norm.state_dict(), "channel_names": data.channel_names,
              "train_effective": {k: tc[k] for k in ("epochs", "val_every", "ckpt_every")},
              "train_eos_ids": [data.eos_ids[i] for i in tr.eos_index], "rng": rng_state(gen),
              "torch_version": str(torch.__version__)}  # TorchVersion is not weights_only-safe
        tmp = out / f".{name}.tmp"
        torch.save(ck, tmp)
        os.replace(tmp, out / name)  # atomic: a killed job never leaves a half-written checkpoint

    train_loss = math.nan
    stop_after = tc.get("stop_after")  # run at most this many epochs now (SLURM walltime chunks)
    end_epoch = epochs if stop_after is None else min(epochs, start_epoch + int(stop_after))
    for epoch in range(start_epoch, end_epoch):
        model.train()
        tot, cnt = 0.0, 0
        for idx in tr.batches(bs, gen):
            rec = masked_mse(model(tr.eos[idx], tr.x[idx], tr.u[idx]), tr.target[idx], tr.mask[idx])
            loss = rec + latent_reg * model.codes.weight.pow(2).sum(1).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            step += 1
            tot, cnt = tot + rec.item() * len(idx), cnt + len(idx)
        train_loss = tot / max(cnt, 1)
        done, last = epoch + 1, epoch + 1 == epochs
        msg = f"epoch {done:4d}/{epochs} step {step:6d} train {train_loss:.3e} lr {sched.get_last_lr()[0]:.2e}"
        if writer:
            writer.add_scalar("loss/train", train_loss, done)
            writer.add_scalar("lr", sched.get_last_lr()[0], done)
        if len(va) and (done % int(tc["val_every"]) == 0 or last):
            model.eval()
            _, val = infer_latents(model.decoder, va, int(tc["val_infer_steps"]), float(tc["val_infer_lr"]), latent_reg)
            msg += f" val {val:.3e}"
            if writer:
                writer.add_scalar("loss/val", val, done)
            if val < best:
                best = val
                save("best.pt", done)
        if done % int(tc["ckpt_every"]) == 0 or last or done == end_epoch:
            save("last.pt", done)
        print(msg, flush=True)

    if writer:
        writer.close()
    return {"train_loss": train_loss, "val_loss": val, "best_val": best, "epochs": epochs, "step": step, "out_dir": str(out)}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--epochs", type=int, help="override train.epochs")
    p.add_argument("--seed", type=int, help="override seed (code init and batch order)")
    p.add_argument("--device", help="auto | cpu | mps | cuda")
    p.add_argument("--out-dir", help="override out_dir")
    p.add_argument("--data", help="override data.path")
    p.add_argument("--resume", help="'auto' (out_dir/last.pt if present) or a checkpoint path")
    a = p.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text())
    for key, val in (("device", a.device), ("out_dir", a.out_dir), ("resume", a.resume), ("seed", a.seed)):
        if val is not None:
            cfg[key] = val
    if a.epochs is not None:
        cfg["train"]["epochs"] = a.epochs
    if a.data is not None:
        cfg["data"]["path"] = a.data
    res = train(cfg)
    print(f"[done] {res}")


if __name__ == "__main__":
    main()
