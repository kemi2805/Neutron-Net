import numpy as np

from src.eval.scaling import fit_floor, fit_power


def test_power_law_and_floor_fits_recover_known_curves():
    N = np.array([50, 100, 100, 200, 200, 400, 400, 800, 800, 800], float)
    p = fit_power(N, 3e-3 * N ** -0.7)
    assert abs(p["b"] - 0.7) < 1e-9 and abs(p["extrapolated"]["1e+06"] / (3e-3 * 1e6 ** -0.7) - 1) < 1e-9
    f = fit_floor(N, 2e-4 + 5e-2 * N ** -1.0, bs=np.linspace(0.5, 1.5, 101))
    assert abs(f["c"] / 2e-4 - 1) < 1e-6 and abs(f["b"] - 1.0) < 1e-9
    assert abs(f["extrapolated"]["1e+06"] / (2e-4 + 5e-8) - 1) < 1e-6


def test_edge_split_separates_the_first_rotating_row(tmp_path):
    from src.eval.scaling import collect_run
    u = np.array([0.0, 0.2, 0.3, 0.6, 0.95, 1.0])
    lat = np.where(np.isclose(u, 0.2), 3e-3, 1.2e-3) * np.ones((4, 1))
    dat = np.full((4, 6), 1e-3)
    d = tmp_path / "N100_s0"
    (d / "breaking").mkdir(parents=True)
    np.savez(d / "breaking" / "breaking_maps.npz", _x=np.arange(4.0), _u=u,
             **{"chi(Ibar,TW)": np.stack([lat, dat, dat]), "Ibar(C,chi)": np.stack([dat, dat, dat])})
    e = collect_run(d, None)["edge"]
    assert abs(e["chi(Ibar,TW)"]["edge_ratio"] - 3.0) < 1e-12 and abs(e["chi(Ibar,TW)"]["inner_ratio"] - 1.2) < 1e-12
    assert e["chi(Ibar,TW)"]["no_ctov"] and not e["Ibar(C,chi)"]["no_ctov"]
