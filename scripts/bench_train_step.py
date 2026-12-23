"""Time the auto-decoder's training step on this machine and extrapolate to a full run (no output files).

    python scripts/bench_train_step.py --config configs/phase6.yaml --data FRAMES.h5 [--latent 16] [--steps 60]

Same data, model, loss and optimiser as src.train; the validation and code-inference costs are timed as one
full-batch step on the val EOSs times their configured number of steps.
"""
from __future__ import annotations

import argparse
import itertools
import math
import time

import torch
import yaml

from src.data.frames import ChannelNormalizer, load_frames, make_pixel_set
from src.models.neural_field import AutoDecoder, infer_latents, masked_mse
from src.train import pick_device


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--latent", type=int, default=16)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    tc, device = cfg["train"], pick_device(a.device)
    torch.manual_seed(0)
    data = load_frames(a.data)
    norm = ChannelNormalizer.fit(data, "train")
    tr = make_pixel_set(data, norm, data.indices("train")).to(device)
    va = make_pixel_set(data, norm, data.indices("val")).to(device)
    model = AutoDecoder(**dict(cfg["model"], latent_dim=a.latent, n_codes=tr.n_codes, n_channels=data.n_channels,
                               x_range=[float(data.x[0]), float(data.x[-1])],
                               u_range=[float(data.u[0]), float(data.u[-1])])).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=float(tc["lr"]))
    gen, bs = torch.Generator().manual_seed(0), int(tc["batch_size"])
    n, t0, losses = 0, None, []
    for idx in (i for _ in itertools.count() for i in tr.batches(bs, gen)):    # small sets: several epochs
        if n == 10:                                                       # warm-up excluded
            t0 = time.time()
        loss = masked_mse(model(tr.eos[idx], tr.x[idx], tr.u[idx]), tr.target[idx], tr.mask[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        losses.append(loss.item())
        n += 1
        if n == a.steps + 10:
            break
    dt = (time.time() - t0) / (n - 10)
    per_epoch = math.ceil(len(tr) / bs)
    k = 2
    t0 = time.time()
    infer_latents(model.decoder, va, k, float(tc["val_infer_lr"]), float(tc["latent_reg"]))
    dv = (time.time() - t0) / k
    n_val = int(tc["epochs"]) // int(tc["val_every"])
    train_h = dt * per_epoch * int(tc["epochs"]) / 3600
    val_h = dv * int(tc["val_infer_steps"]) * n_val / 3600
    print(f"train pixels {len(tr)}, {per_epoch} steps/epoch, {1e3 * dt:.1f} ms/step (loss {losses[0]:.3f} -> {losses[-1]:.3f}); "
          f"val step {dv:.2f} s ({len(va)} pixels)")
    print(f"full run: training {train_h:.1f} h + validation {val_h:.1f} h; code fits after it: "
          f"{dv * 1000 / 3600:.2f} h per 1000-step fit of {va.n_codes} EOSs and one start")


if __name__ == "__main__":
    main()
