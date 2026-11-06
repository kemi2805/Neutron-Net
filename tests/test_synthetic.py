import h5py
import numpy as np
import pytest

from src.data.synthetic import CHANNELS, iq_relation, write_synthetic_frames


@pytest.mark.filterwarnings("ignore:Degrees of freedom:RuntimeWarning")  # all-NaN masked corner
def test_builtin_structure(data):
    """The synthetic data has the universal / non-universal structure the discovery step must find."""
    ch = CHANNELS.index
    m = data.mask
    # universal relation between channels: Q_bar = g(I_bar) for every EOS
    both = m[:, ch("I_bar")] & m[:, ch("Q_bar")]
    ibar, qbar = data.frames[:, ch("I_bar")][both], data.frames[:, ch("Q_bar")][both]
    np.testing.assert_allclose(qbar, iq_relation(ibar.astype(np.float64)), rtol=1e-5)
    # universal channel: R_p/R_e depends on u only
    rp = np.where(m[:, ch("R_p/R_e")], data.frames[:, ch("R_p/R_e")], np.nan)
    assert np.nanmax(np.nanstd(rp, axis=0)) < 1e-6
    # non-universal channel: M/M_TOV varies between EOS
    mm = np.where(m[:, ch("M/M_TOV")], data.frames[:, ch("M/M_TOV")], np.nan)
    assert np.nanmean(np.nanstd(mm, axis=0)) > 1e-2
    # static row (u = 0) at x = 1 is M/M_TOV = 1 by construction
    ix1 = int(np.argmin(np.abs(np.log(data.x))))
    assert np.allclose(mm[:, ix1, 0][np.isfinite(mm[:, ix1, 0])], np.exp(-0.9 * np.log(data.x[ix1]) ** 2), atol=0.05)


def test_deterministic(tmp_path):
    a = write_synthetic_frames(tmp_path / "a.h5", n_eos=5, n_x=6, n_u=5, seed=3)
    b = write_synthetic_frames(tmp_path / "b.h5", n_eos=5, n_x=6, n_u=5, seed=3)
    with h5py.File(a) as fa, h5py.File(b) as fb:
        np.testing.assert_array_equal(fa["frames"][()], fb["frames"][()])
        np.testing.assert_array_equal(fa["split"][()], fb["split"][()])
