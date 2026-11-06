import copy

import pytest

from src.data.frames import load_frames
from src.data.synthetic import write_synthetic_frames

TINY = dict(n_eos=12, n_x=10, n_u=8, seed=1)


@pytest.fixture(scope="session")
def frames_path(tmp_path_factory):
    return write_synthetic_frames(tmp_path_factory.mktemp("data") / "frames.h5", **TINY)


@pytest.fixture(scope="session")
def data(frames_path):
    return load_frames(frames_path)


@pytest.fixture
def make_cfg(frames_path, tmp_path):
    """Small, CPU-only training config on the tiny synthetic file."""

    def _make(out="run", **train):
        cfg = {
            "seed": 0,
            "device": "cpu",
            "out_dir": str(tmp_path / out),
            "resume": None,
            "tensorboard": False,
            "data": {"path": str(frames_path), "synthetic_if_missing": False},
            "model": {"latent_dim": 2, "hidden": 32, "n_layers": 2, "n_freqs": 3, "film_hidden": 16,
                      "log_x": True, "code_init_std": 0.1},
            "train": {"epochs": 4, "batch_size": 256, "lr": 3.0e-3, "lr_codes": 1.0e-2, "min_lr_frac": 0.01,
                      "weight_decay": 1.0e-4, "latent_reg": 1.0e-4, "val_every": 2, "val_infer_steps": 30,
                      "val_infer_lr": 2.0e-2, "ckpt_every": 100, "stop_after": None},
        }
        cfg["train"].update(train)
        return copy.deepcopy(cfg)

    return _make
