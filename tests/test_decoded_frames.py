"""src.eval.decoded_frames: a decoder's test predictions as frames files, on the same stars as RNS."""
import h5py
import numpy as np

from src.data.frames import load_frames
from src.data.synthetic import write_synthetic_frames
from src.eval.decoded_frames import write


def test_decoded_and_rns_files_share_eos_and_stars(tmp_path):
    fpath = write_synthetic_frames(tmp_path / "frames.h5", n_eos=12, n_x=10, n_u=8, seed=3)
    with h5py.File(fpath, "a") as h:                   # the per-EOS extras build.py writes
        n = h["frames"].shape[0]
        h["stable_mask"] = np.ones((n, 10, 8), bool)
        h["crit_line_branch_switch"] = np.zeros(n, bool)
        h["crit_line_branch_switch"].attrs["max_step_ln_x"] = np.arange(n, dtype=np.float32)
    data = load_frames(fpath)
    test = data.indices("test")[::-1]                   # not in file order
    rng = np.random.default_rng(0)
    pred = data.frames[test] * (1 + 1e-3 * rng.normal(size=data.frames[test].shape))
    sel = rng.uniform(size=(len(test), 10, 8)) < 0.5
    run = tmp_path / "run"
    run.mkdir()
    np.savez(run / "test_predictions.npz", pred_heldout=pred.astype(np.float32), pred_unseen=pred.astype(np.float32),
             test_eos_ids=np.array([data.eos_ids[i] for i in test]), heldout_score_sel=sel)
    out = write(run, tmp_path / "dec", "heldout", str(fpath))
    dec, rns = load_frames(out["decoded"], require_train=False), load_frames(out["rns"], require_train=False)
    assert dec.eos_ids == rns.eos_ids == [data.eos_ids[i] for i in test]
    assert set(dec.split) == {"test"}
    assert np.array_equal(dec.valid_mask, rns.valid_mask)
    assert np.array_equal(dec.valid_mask, data.valid_mask[test] & sel)          # held-out half only
    m = rns.mask
    assert np.array_equal(rns.frames[m], data.frames[test][m])
    assert np.allclose(dec.frames[dec.mask], pred.astype(np.float32)[dec.mask])
    with h5py.File(out["rns"]) as h:
        assert np.array_equal(h["crit_line_branch_switch"].attrs["max_step_ln_x"], test.astype(np.float32))
        assert np.array_equal(h["eos_features"][()], data.eos_features[test])
    u = write(run, tmp_path / "dec", "unseen", str(fpath))
    assert np.array_equal(load_frames(u["decoded"], require_train=False).valid_mask, data.valid_mask[test])
