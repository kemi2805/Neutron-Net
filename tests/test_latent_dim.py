import json
import math

import numpy as np

from src.data.frames import ChannelNormalizer
from src.eval.latent_dim import eval_pca, heldout_split, run


def test_heldout_split_halves_are_disjoint(data):
    idx = data.indices("test")
    fit, score = heldout_split(data, idx, frac=0.5, seed=0)
    usable = data.mask[idx].any(axis=1)
    assert not (fit & score).any()
    assert np.array_equal(fit | score, usable)
    for k in range(len(idx)):
        assert abs(int(fit[k].sum()) - int(score[k].sum())) <= 1


def test_pca_scoring_uses_only_heldout(data):
    norm = ChannelNormalizer.fit(data)
    tr, te = data.indices("train"), data.indices("test")
    fit, score = heldout_split(data, te, seed=0)
    e0 = eval_pca(data, norm, tr, te, 0, fit, score)
    e2 = eval_pca(data, norm, tr, te, 2, fit, score)
    assert math.isfinite(e0) and math.isfinite(e2) and e2 < e0


def test_run_end_to_end(make_cfg, tmp_path):
    cfg = make_cfg(epochs=3)
    rows = run(cfg, dims=[1, 2], epochs=3, out_dir=tmp_path / "ld", infer_steps=20)
    assert [r["dim"] for r in rows] == [1, 2]
    for r in rows:
        assert all(math.isfinite(r[k]) for k in ("autodecoder_mse", "pca_mse", "mean_mse"))
    assert json.loads((tmp_path / "ld" / "results.json").read_text()) == rows
    assert (tmp_path / "ld" / "dim_2" / "last.pt").exists()
