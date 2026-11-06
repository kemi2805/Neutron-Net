import dataclasses
import shutil

import h5py
import numpy as np
import pytest

from src.data.frames import SPLITS, ChannelNormalizer, load_frames, make_pixel_set
from src.data.synthetic import CHANNELS, FEATURES

from .conftest import TINY


def test_schema_and_masks(data):
    n, c, nx, nu = TINY["n_eos"], len(CHANNELS), TINY["n_x"], TINY["n_u"]
    assert data.frames.shape == (n, c, nx, nu) and data.frames.dtype == np.float32
    assert data.mask.shape == (n, c, nx, nu) and data.valid_mask.shape == (n, nx, nu)
    assert data.channel_names == CHANNELS and data.feature_names == FEATURES
    assert data.eos_features.shape == (n, len(FEATURES))
    assert len(set(data.eos_ids)) == n
    # usable == valid star AND finite value; everything else is NaN
    assert np.array_equal(data.mask, data.valid_mask[:, None] & np.isfinite(data.frames))
    assert np.isnan(data.frames[~data.mask]).all() and np.isfinite(data.frames[data.mask]).all()
    assert (~data.valid_mask).any(), "synthetic data should contain invalid stars"
    # I_bar, Q_bar are 0/0 on the static row: masked there although those stars are valid
    for name in ("I_bar", "Q_bar"):
        assert not data.mask[:, CHANNELS.index(name), :, 0].any()
    assert data.mask[:, CHANNELS.index("M/M_TOV"), :, 0].sum() == data.valid_mask[:, :, 0].sum()


def _mutated(src, dst, fn):
    shutil.copy(src, dst)
    with h5py.File(dst, "r+") as f:
        fn(f)
    return dst


def _replace(name, value):
    def fn(f):
        del f[name]
        f.create_dataset(name, data=value)
    return fn


@pytest.mark.parametrize(
    "mutate, match",
    [
        (lambda f: f.__delitem__("split"), "missing dataset"),
        (lambda f: f.attrs.__delitem__("channel_names"), "channel_names"),
        (lambda f: f.attrs.__setitem__("channel_names", np.array(["a", "b"], dtype=object)), "channel_names"),
        (_replace("valid_mask", np.ones((TINY["n_eos"], 3, 3), bool)), "valid_mask shape"),
        (_replace("split", np.array(["train"] * (TINY["n_eos"] - 1) + ["holdout"], dtype="S")), "split labels"),
        (_replace("split", np.array(["val"] * TINY["n_eos"], dtype="S")), "no EOS in the train split"),
        (_replace("eos_ids", np.array(["same"] * TINY["n_eos"], dtype="S")), "not unique"),
        (_replace("x", np.linspace(1.3, 0.3, TINY["n_x"])), "strictly increasing"),
        (_replace("frames", np.zeros((TINY["n_eos"], 3, TINY["n_x"]), np.float32)), "4-D"),
    ],
)
def test_schema_violations_raise(frames_path, tmp_path, mutate, match):
    bad = _mutated(frames_path, tmp_path / "bad.h5", mutate)
    with pytest.raises(ValueError, match=match):
        load_frames(bad)


def test_splits_disjoint_by_eos(data):
    idx = {s: set(data.indices(s).tolist()) for s in SPLITS}
    assert all(idx.values()), "every split should be non-empty"
    assert not (idx["train"] & idx["val"]) and not (idx["train"] & idx["test"]) and not (idx["val"] & idx["test"])
    assert set.union(*idx.values()) == set(range(data.n_eos))
    norm = ChannelNormalizer.fit(data)
    for s in SPLITS:
        ps = make_pixel_set(data, norm, data.indices(s))
        assert set(ps.eos_index[ps.eos.numpy()].tolist()) == idx[s]
    with pytest.raises(ValueError):
        data.indices("holdout")


def test_normalizer_uses_train_only(data):
    norm = ChannelNormalizer.fit(data)
    tr = data.indices("train")
    for c in range(data.n_channels):
        v = data.frames[tr, c][data.mask[tr, c]].astype(np.float64)
        assert norm.mean[c] == pytest.approx(v.mean(), rel=1e-6)
        assert norm.std[c] == pytest.approx(v.std(), rel=1e-6)
    # wildly corrupting the val/test EOS must not change the statistics
    frames = data.frames.copy()
    other = np.concatenate([data.indices("val"), data.indices("test")])
    frames[other] = frames[other] * 1000.0 + 50.0
    norm2 = ChannelNormalizer.fit(dataclasses.replace(data, frames=frames))
    np.testing.assert_array_equal(norm.mean, norm2.mean)
    np.testing.assert_array_equal(norm.std, norm2.std)
    # standardised train values: zero mean, unit std per channel; inverse round-trips
    z = norm.transform(data.frames[tr])
    for c in range(data.n_channels):
        v = z[:, c][data.mask[tr, c]]
        assert abs(v.mean()) < 1e-4 and v.std() == pytest.approx(1.0, abs=1e-4)
    np.testing.assert_allclose(norm.inverse(z)[data.mask[tr]], data.frames[tr][data.mask[tr]], rtol=1e-5, atol=1e-6)
    back = ChannelNormalizer.from_state_dict(norm.state_dict())
    np.testing.assert_array_equal(back.mean, norm.mean)


def test_pixel_set_respects_mask(data):
    norm = ChannelNormalizer.fit(data)
    tr = data.indices("train")
    ps = make_pixel_set(data, norm, tr)
    assert int(ps.mask.sum()) == int(data.mask[tr].sum())  # every usable value appears exactly once
    assert not ps.target[~ps.mask].any()  # masked entries are zero-filled, never NaN
    assert np.isfinite(ps.target.numpy()).all()
    fn = norm.transform(data.frames[tr])
    for p in [0, len(ps) // 2, len(ps) - 1]:
        k = int(ps.eos[p])
        ix = int(np.flatnonzero(np.isclose(data.x, float(ps.x[p])))[0])
        iu = int(np.flatnonzero(np.isclose(data.u, float(ps.u[p])))[0])
        m = data.mask[tr[k], :, ix, iu]
        np.testing.assert_array_equal(ps.mask[p].numpy(), m)
        np.testing.assert_allclose(ps.target[p].numpy()[m], fn[k, :, ix, iu][m], rtol=1e-6)
    sel = np.zeros((len(tr), data.x.size, data.u.size), bool)
    sel[:, :, 0] = True
    sub = make_pixel_set(data, norm, tr, sel)
    assert len(sub) > 0 and np.allclose(sub.u.numpy(), data.u[0])
