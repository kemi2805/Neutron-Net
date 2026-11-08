"""The (x, eta) resampling reproduces a field known analytically in eta (plan, Phase 7.4 coordinate test)."""
import numpy as np

from src.data.resample_eta import resample


def test_resample_recovers_a_field_defined_in_eta():
    rng = np.random.default_rng(0)
    K, Nx = 3, 4
    u = np.r_[0.0, np.linspace(0.2, 0.95, 16), 0.9956, 0.9989, 1.0]
    x = np.linspace(0.5, 1.2, Nx)
    names = ["F", "eta", "G"]
    a = rng.uniform(-0.2, 0.2, size=(K, Nx))
    # eta ~ u at slow rotation and 1 - eta ~ (1 - u)^2 near mass shedding, as in the RNS frames
    eta = 1 - (1 - u[None, None, :]) ** 2 * (1 + (1 + a[:, :, None]) * u[None, None, :])
    eta[:, :, -2] = 1.0 + 1e-7                                           # the near-Kepler node overshoots
    F = lambda e, k, ix: np.sin(2 * e) + k + 0.1 * ix
    frames = np.zeros((K, 3, Nx, len(u)))
    for k in range(K):
        for ix in range(Nx):
            frames[k, 0, ix] = F(eta[k, ix], k, ix)
            frames[k, 2, ix] = eta[k, ix] ** 2
    frames[:, 1] = eta
    valid = np.ones((K, Nx, len(u)), bool)
    x_crit = np.ones((K, len(u)))
    new, ok, stable, grid = resample(frames, valid, x, u, x_crit, names)
    assert grid[0] == 0 and grid[-1] == 1 and np.all(np.diff(grid) > 0)
    for k in range(K):
        for ix in range(Nx):
            m = ok[k, ix]
            assert m[1:-1].sum() >= len(u) - 4
            # interior: interpolation; the first rotating node may be a short extrapolation
            tol = np.where(np.arange(len(grid)) == 1, 1e-4, 2e-5)[m]
            assert np.all(np.abs(new[k, 0, ix, m] - F(grid[m], k, ix)) < tol)
            assert np.allclose(new[k, 1, ix, m], grid[m])
            assert np.all(np.abs(new[k, 2, ix, m] - grid[m] ** 2) < tol)
    assert np.array_equal(stable[:, :, 0], np.broadcast_to(x < 1, (K, Nx)))
    assert not stable[:, x >= 1].any()
