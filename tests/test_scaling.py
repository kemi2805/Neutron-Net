import numpy as np

from src.eval.scaling import fit_floor, fit_power


def test_power_law_and_floor_fits_recover_known_curves():
    N = np.array([50, 100, 100, 200, 200, 400, 400, 800, 800, 800], float)
    p = fit_power(N, 3e-3 * N ** -0.7)
    assert abs(p["b"] - 0.7) < 1e-9 and abs(p["extrapolated"]["1e+06"] / (3e-3 * 1e6 ** -0.7) - 1) < 1e-9
    f = fit_floor(N, 2e-4 + 5e-2 * N ** -1.0, bs=np.linspace(0.5, 1.5, 101))
    assert abs(f["c"] / 2e-4 - 1) < 1e-6 and abs(f["b"] - 1.0) < 1e-9
    assert abs(f["extrapolated"]["1e+06"] / (2e-4 + 5e-8) - 1) < 1e-6
