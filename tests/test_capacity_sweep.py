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


def test_run_on_a_train_subset_records_it(make_cfg, tmp_path, data):
    cfg = make_cfg(epochs=1, match_full_steps=True)
    n = len(data.indices("train")) // 2
    cfg["data"]["train_subset"], cfg["data"]["train_subset_seed"] = n, 0
    s = run(cfg, tmp_path / "sub", epochs=1, infer_steps=5)
    assert s["n_train"] == n and s["train_subset"] == n and s["n_test"] == len(data.indices("test"))
    assert s["train_effective"]["epochs"] == round(len(data.indices("train")) / n)
    assert math.isfinite(s["results"]["heldout"]["nmse"]) and math.isfinite(s["results"]["pca_heldout"]["nmse"])
