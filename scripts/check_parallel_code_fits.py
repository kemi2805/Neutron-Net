"""Parallel (one EOS per single-threaded process) against serial code fits on a trained decoder (PHASE7 §26).

Run once per mode on a compute node and compare the codes z and predictions p of the two files (8 EOSs, 1000 steps:
12 min with 8 processes, 18 min serial with 8 threads):

    python scripts/check_parallel_code_fits.py RUN_DIR N_EOS STEPS par|ser OUT.npz
"""
import sys, time, json, torch, numpy as np
from pathlib import Path
from src.train import load_model, load_data
from src.data.frames import ChannelNormalizer, make_pixel_set
from src.models.neural_field import infer_latents_multistart
def main():
    run, n, steps, mode = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
    model, ck = load_model(run / "last.pt"); data = load_data(ck["config"])
    norm = ChannelNormalizer.from_state_dict(ck["normalizer"]); ids = data.indices("test")[:n]
    px = make_pixel_set(data, norm, ids); bank = model.codes.weight.detach()
    kw = dict(n_starts=4, steps=steps, lr=2e-2, latent_reg=float(ck["config"]["train"]["latent_reg"]), seed=0)
    t = time.time()
    z, mse, info = infer_latents_multistart(model.decoder, px, bank, workers=n if mode == "par" else 1, **kw)
    with torch.no_grad():
        p = model.decoder(z, px.x, px.u, index=px.eos)
    np.savez(sys.argv[5], z=z.numpy(), p=p.numpy(), m=px.mask.numpy(), eos=px.eos.numpy(), t=px.target.numpy(),
             mse=mse, winners=json.dumps(info), rms=float(bank.pow(2).sum(1).mean().sqrt()))
    print(mode, run.parent.name, "mse", mse, json.dumps(info), f"{time.time()-t:.0f} s", flush=True)
if __name__ == "__main__":
    main()
