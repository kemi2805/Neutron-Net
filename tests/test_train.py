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


def test_nested_subset_is_seeded_nested_and_sorted():
    import numpy as np
    from src.data.frames import nested_subset

    idx = np.arange(3, 803)
    a100, a200 = nested_subset(idx, 100, 0), nested_subset(idx, 200, 0)
    assert len(a100) == 100 and np.all(np.diff(a100) > 0) and set(a100) <= set(a200) <= set(idx)
    assert np.array_equal(a100, nested_subset(idx, 100, 0))
    assert not np.array_equal(a100, nested_subset(idx, 100, 1))
    assert np.array_equal(nested_subset(idx, None, 0), idx) and np.array_equal(nested_subset(idx, 800, 5), idx)
    for bad in (0, 801):
        with pytest.raises(ValueError):
            nested_subset(idx, bad, 0)


def test_train_subset_keeps_normalisation_and_matches_steps(make_cfg, data):
    import numpy as np
    from src.data.frames import ChannelNormalizer, nested_subset

    full = make_cfg(out="full", epochs=2, val_every=1, ckpt_every=1)
    res_full = train(full)
    n_train = len(data.indices("train"))
    n = n_train // 3
    sub = make_cfg(out="sub", epochs=2, val_every=1, ckpt_every=1, match_full_steps=True)
    sub["data"]["train_subset"], sub["data"]["train_subset_seed"] = n, 4
    res_sub = train(sub)
    ck = torch.load(f"{sub['out_dir']}/last.pt", weights_only=True)
    expect = [data.eos_ids[i] for i in nested_subset(data.indices("train"), n, 4)]
    assert ck["train_eos_ids"] == expect and ck["model"]["codes.weight"].shape[0] == n
    # the normaliser is the one of the full train split, so errors stay comparable across subsets
    ref = ChannelNormalizer.fit(data, "train").state_dict()
    assert np.allclose(ck["normalizer"]["mean"], ref["mean"]) and np.allclose(ck["normalizer"]["std"], ref["std"])
    # epochs (and the validation / checkpoint cadence) scale by n_full / n; the saved config does not
    f = n_train / n
    assert ck["train_effective"] == {"epochs": round(2 * f), "val_every": round(f), "ckpt_every": round(f)}
    assert ck["config"]["train"]["epochs"] == 2 and res_sub["epochs"] == round(2 * f)
    assert abs(res_sub["step"] - res_full["step"]) <= res_sub["epochs"]  # equal up to the last partial batch
    # resuming the finished subset run trains nothing more
    sub["resume"] = "auto"
    assert train(sub)["step"] == res_sub["step"]
