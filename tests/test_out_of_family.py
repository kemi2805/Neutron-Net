"""src.eval.out_of_family: a run's decoder on another (all-test) family, codes inferred like the run's
test EOS; InferredRep splits that family into halves for the search."""
import math

import h5py
import numpy as np
import pytest

from src.data.synthetic import write_synthetic_frames
from src.eval.capacity_sweep import run as sweep_run
from src.eval.out_of_family import mahalanobis2, run


def _other_family(path):
    write_synthetic_frames(path, n_eos=12, n_x=10, n_u=8, seed=7)            # same grid as conftest's TINY
    with h5py.File(path, "a") as f:
        del f["split"]
        f.create_dataset("split", data=np.array(["test"] * 12, dtype=object), dtype=h5py.string_dtype())
    return path


def test_out_of_family_codes_and_scores(make_cfg, tmp_path):
    cfg = make_cfg(epochs=2)
    rd = tmp_path / "run"
    sweep_run(cfg, rd, epochs=2, infer_steps=5)
    other = _other_family(tmp_path / "other.h5")
    res, keep = run(rd, other, device="cpu")
    for tag in ("unseen", "heldout", "pca_unseen", "pca_heldout"):
        assert math.isfinite(res[tag]["nmse"]), tag
        assert tag in res["in_family"]
    assert keep["z_unseen"].shape == (12, cfg["model"]["latent_dim"])
    assert keep["heldout_score_sel"].shape == (12, 10, 8)
    c = res["codes"]
    assert set(c["mahalanobis2"]) == {"train", "in_family_test", "out_of_family"}
    assert c["mahalanobis2"]["train"]["median"] > 0
    assert len(c["mean_shift_in_train_sd_by_pc"]) == cfg["model"]["latent_dim"]

    assert "per_eos" in res and res["per_eos"]["heldout"]["code within train p99"]["n_eos"] + \
        res["per_eos"]["heldout"]["code beyond train p99"]["n_eos"] == 12
    np.savez(tmp_path / "codes.npz", **keep)
    res2, _ = run(rd, other, device="cpu", codes=tmp_path / "codes.npz")     # reuse: same scores, no inference
    assert res2["heldout"]["nmse"] == pytest.approx(res["heldout"]["nmse"], rel=1e-6)
    from src.discovery.representations import InferredRep
    rep = InferredRep(rd, other, tmp_path / "codes.npz", device="cpu")
    assert len(rep.train_ids) == 6 and len(rep.test_ids) == 6
    assert not set(rep.train_ids) & set(rep.test_ids)
    assert rep.data.indices("train").size == 6
    pos = {e: i for i, e in enumerate(rep.data.eos_ids)}
    assert np.allclose(rep.Zte, keep["z_unseen"][[pos[e] for e in rep.test_ids]])


def test_mahalanobis_of_the_reference_has_mean_dim():
    Z = np.random.default_rng(0).normal(size=(4000, 3)) @ np.diag([1.0, 3.0, 0.2])
    assert abs(mahalanobis2(Z, Z).mean() - 3 * (4000 - 1) / 4000) < 1e-6
