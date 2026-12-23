"""Score a trained run again with multi-start code inference, into a new run directory.

    python -m src.eval.reinfer RUN_DIR --out NEW_DIR [--starts 4] [--steps 1000]

Codes of the test EOS (and of the train_refit diagnostic) are fitted from z = 0 and from the
``--starts`` learned training codes that fit each EOS's pixels best (``infer_latents_multistart``),
keeping the best start per EOS. NEW_DIR gets a copy of the checkpoint, ``results.json`` and
``test_predictions.npz`` in the layout of src.eval.capacity_sweep, so every downstream tool (search,
iq_test, decoded_frames, critical_decoder) runs on it unchanged. RUN_DIR is not modified. The PCA-k
baseline does not depend on the decoder or the codes, so it is copied from RUN_DIR's results.json.
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np
import torch

from src.data.frames import ChannelNormalizer
from src.eval.capacity_sweep import evaluate
from src.train import load_data, load_model, pick_device


def reinfer(run: Path, out: Path, starts: int = 4, steps: int = 1000, device: str = "auto",
            workers: int = 1) -> dict:
    run, out = Path(run), Path(out)
    if run.resolve() == out.resolve():
        raise ValueError("--out must differ from RUN_DIR")
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy2(run / "last.pt", out / "last.pt")
    model, ck = load_model(out / "last.pt")
    cfg = ck["config"]
    data = load_data(cfg)
    norm = ChannelNormalizer.from_state_dict(ck["normalizer"])
    pos = {e: i for i, e in enumerate(data.eos_ids)}
    train_ids = np.array([pos[e] for e in ck["train_eos_ids"]])
    test_ids = data.indices("test")
    dev = pick_device(device)
    keep = {}
    t0 = time.perf_counter()
    res = evaluate(model, norm, data, train_ids, test_ids, int(cfg["model"]["latent_dim"]), dev, steps,
                   float(cfg["train"]["val_infer_lr"]), float(cfg["train"]["latent_reg"]),
                   seed=int(cfg.get("seed", 0)), keep=keep, infer_starts=starts, pca=False, infer_workers=workers)
    np.savez_compressed(out / "test_predictions.npz", **keep)
    prev = json.loads((run / "results.json").read_text()) if (run / "results.json").exists() else {}
    for tag, v in prev.get("results", {}).items():      # the PCA-k baseline does not depend on the codes
        if tag.startswith("pca_"):
            res[tag] = v
    summary = {**{k: v for k, v in prev.items() if k != "results"}, "rescored_from": str(run.resolve()),
               "infer_steps": steps, "infer_starts": starts, "eval_seconds": round(time.perf_counter() - t0, 1),
               "device": str(dev), "torch": torch.__version__, "results": res}
    (out / "results.json").write_text(json.dumps(summary, indent=2))
    return summary


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--starts", type=int, default=4)
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--workers", type=int, default=1, help="CPU only: processes for the code fits, one EOS each")
    a = ap.parse_args(argv)
    s = reinfer(a.run, a.out, a.starts, a.steps, a.device, a.workers)
    r = s["results"]
    print(json.dumps({k: v["nmse"] for k, v in r.items() if isinstance(v, dict) and "nmse" in v}, indent=1))
    print(json.dumps(r.get("infer_starts"), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
