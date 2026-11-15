import json
import math

import numpy as np

from src.eval.capacity_sweep import _rel_stats, run, summarize


def test_rel_stats_scores_static_column_by_absolute_error():
    u = np.array([0.0, 0.5, 1.0])
    truth = np.ones((1, 1, 2, 3))
    truth[..., 0] = 0.0  # e.g. chi of a static star
    pred = truth + 1e-4
    s = _rel_stats(pred, truth, np.ones_like(truth, bool), ["chi"], u)["chi"]
    assert math.isclose(s["max"], 0.1)  # 1e-4 / FLOOR at u = 0
    assert math.isclose(s["rot_max"], 1e-4) and math.isclose(s["rot_p99"], 1e-4)
    assert math.isclose(s["static_abs_max"], 1e-4)


def test_run_scores_and_rescoring_keeps_the_training_record(make_cfg, tmp_path):
    cfg = make_cfg(epochs=2)
    out = tmp_path / "pt"
    s1 = run(cfg, out, epochs=2, infer_steps=5)
    r = s1["results"]
    for key in ("capacity", "train_refit", "unseen", "heldout", "pca_capacity", "pca_unseen", "pca_heldout"):
        assert math.isfinite(r[key]["nmse"]), key
    rel = r["heldout"]["rel"].values()
    assert all("rot_p99" in v for v in rel) and any("static_abs_max" in v for v in rel)
    npz = np.load(out / "test_predictions.npz")
    assert npz["pred_heldout"].shape[0] == s1["n_test"]
    assert npz["z_unseen"].shape == (s1["n_test"], cfg["model"]["latent_dim"])

    s2 = run(cfg, out, epochs=2, infer_steps=5)  # finished point: no training, score again
    assert s2["train_seconds"] == s1["train_seconds"] and s2["final_train_loss"] == s1["final_train_loss"]
    assert s2["results"]["heldout"]["nmse"] == s1["results"]["heldout"]["nmse"]

    summarize(tmp_path)
    rows = json.loads((tmp_path / "summary.json").read_text())
    assert [row["point"] for row in rows] == ["pt"] and math.isfinite(rows[0]["nmse_refit"])


def test_multistart_inference_is_never_worse_than_zero_start(make_cfg, tmp_path):
    import torch
    from src.eval.reinfer import reinfer
    from src.models.neural_field import infer_latents, infer_latents_multistart
    from src.data.frames import ChannelNormalizer, make_pixel_set
    from src.train import load_data, load_model
    cfg = make_cfg(epochs=4)
    out = tmp_path / "pt"
    run(cfg, out, epochs=4, infer_steps=5)
    model, ck = load_model(out / "last.pt")
    data = load_data(ck["config"])
    norm = ChannelNormalizer.from_state_dict(ck["normalizer"])
    px = make_pixel_set(data, norm, data.indices("test"))
    bank = model.codes.weight.detach()
    _, rec0 = infer_latents(model.decoder, px, 20, 2e-2, 1e-4)
    z, rec, info = infer_latents_multistart(model.decoder, px, bank, 2, 20, 2e-2, 1e-4, screen=16)
    assert z.shape == (px.n_codes, bank.shape[1]) and sum(info["winner_counts"]) == px.n_codes
    assert rec <= rec0 + 1e-7 and info["mse_best"] <= info["mse_zero_start"] + 1e-7
    z2, rec2, _ = infer_latents_multistart(model.decoder, px, bank, 2, 20, 2e-2, 1e-4, screen=16, max_rows=50)
    assert torch.allclose(z, z2, atol=1e-4) and abs(rec - rec2) < 1e-6 * max(rec, 1e-12) + 1e-9   # grouping changes nothing
    s = reinfer(out, tmp_path / "pt_ms", starts=2, steps=5, device="cpu")
    r = s["results"]
    assert r["infer_starts"]["n_starts"] == 2 and math.isfinite(r["heldout"]["nmse"])
    prev = json.loads((out / "results.json").read_text())["results"]
    assert all(r[k] == prev[k] for k in ("pca_capacity", "pca_unseen", "pca_heldout"))   # copied, not refitted
    assert (tmp_path / "pt_ms" / "test_predictions.npz").exists() and (tmp_path / "pt_ms" / "last.pt").exists()


def test_run_on_a_train_subset_records_it(make_cfg, tmp_path, data):
    cfg = make_cfg(epochs=1, match_full_steps=True)
    n = len(data.indices("train")) // 2
    cfg["data"]["train_subset"], cfg["data"]["train_subset_seed"] = n, 0
    s = run(cfg, tmp_path / "sub", epochs=1, infer_steps=5)
    assert s["n_train"] == n and s["train_subset"] == n and s["n_test"] == len(data.indices("test"))
    assert s["train_effective"]["epochs"] == round(len(data.indices("train")) / n)
    assert math.isfinite(s["results"]["heldout"]["nmse"]) and math.isfinite(s["results"]["pca_heldout"]["nmse"])
