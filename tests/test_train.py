import math

import pytest
import torch
import yaml

from src.train import load_model, pick_device, train


def test_default_config_is_well_typed():
    cfg = yaml.safe_load(open("configs/default.yaml"))
    for key in ("lr", "lr_codes", "weight_decay", "latent_reg", "val_infer_lr", "min_lr_frac"):
        assert isinstance(cfg["train"][key], float), f"train.{key} parsed as {type(cfg['train'][key])}"
    assert pick_device("cpu").type == "cpu" and pick_device("auto").type in {"cpu", "cuda", "mps"}


def test_train_validates_last_epoch_and_checkpoints_are_weights_only(make_cfg, tmp_path):
    cfg = make_cfg(epochs=3, val_every=2)  # 3 is not a multiple of val_every: last epoch still validated
    cfg["tensorboard"] = True
    res = train(cfg)
    out = tmp_path / "run"
    assert res["step"] > 0 and math.isfinite(res["train_loss"])
    assert res["val_loss"] is not None and math.isfinite(res["val_loss"])
    assert (out / "last.pt").exists() and (out / "best.pt").exists() and any((out / "tb").iterdir())
    ck = torch.load(out / "last.pt", map_location="cpu", weights_only=True)
    assert ck["epoch"] == 3 and ck["step"] == res["step"] and ck["val_loss"] == res["val_loss"]
    for key in ("model", "optimizer", "scheduler", "config", "model_kwargs", "normalizer", "rng", "train_eos_ids"):
        assert key in ck
    model, _ = load_model(out / "last.pt")
    assert model.codes.weight.shape == (len(ck["train_eos_ids"]), cfg["model"]["latent_dim"])


def test_resume_roundtrip_is_exact(make_cfg):
    straight = make_cfg(out="straight", epochs=4)
    res_a = train(straight)

    chunked = make_cfg(out="chunked", epochs=4, stop_after=2)
    res_b1 = train(chunked)  # interrupted after 2 of 4 epochs
    ck = torch.load(f"{chunked['out_dir']}/last.pt", weights_only=True)
    assert ck["epoch"] == 2 and res_b1["step"] == res_a["step"] // 2
    chunked["train"]["stop_after"], chunked["resume"] = None, "auto"
    res_b2 = train(chunked)

    assert res_b2["step"] == res_a["step"]  # no repeated or skipped epoch
    assert res_b2["train_loss"] == res_a["train_loss"] and res_b2["val_loss"] == res_a["val_loss"]
    a = torch.load(f"{straight['out_dir']}/last.pt", weights_only=True)
    b = torch.load(f"{chunked['out_dir']}/last.pt", weights_only=True)
    for k in a["model"]:
        assert torch.equal(a["model"][k], b["model"][k]), k
    assert a["scheduler"]["last_epoch"] == b["scheduler"]["last_epoch"]

    # resuming a finished run does no further training
    res_c = train(chunked)
    assert res_c["step"] == res_a["step"]


def test_missing_data_fails_loudly(make_cfg, tmp_path):
    cfg = make_cfg()
    cfg["data"]["path"] = str(tmp_path / "nope.h5")
    with pytest.raises(FileNotFoundError):
        train(cfg)
