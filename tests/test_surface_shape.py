"""surface_shape: recovers a known surface from files written like tools/surface_run.py, removes the static star's error,
and its Darwin-Radau factor has the right Newtonian values."""
import h5py
import numpy as np

from src.discovery import surface_shape as ss

COLS = ["M", "R_e", "Omega", "Omega_K", "J", "I", "Qbar", "M_0", "T_W", "R_p_circ", "r_ratio", "status", "GRV2", "GRV3"]


def _truth(C, s, iota):
    d = C / 0.2 - 1
    F = s * ss.darwin_radau(iota) * (0.8 - 0.2 * d - 0.3 * s)
    return F, s * (-0.62 + 0.15 * d - 0.3 * s), s * (0.85 - 0.3 * d + 0.1 * s)


def _write(path, seed, n_eos=25, n_e=6, n_r=8, n_mu=31):
    rng = np.random.default_rng(seed)
    c, G, Ms = ss.RNS_UNITS
    C = np.linspace(0.12, 0.3, n_e)[None, :, None] + rng.uniform(-0.005, 0.005, (n_eos, n_e, 1))
    s = np.geomspace(0.015, 0.24, n_r)[None, None] * rng.uniform(0.97, 1.03, (n_eos, n_e, n_r))
    C, iota = np.broadcast_to(C, s.shape), 0.36 + 0.4 * (C - 0.2) + rng.normal(0, 0.01, (n_eos, n_e, 1))
    iota = np.broadcast_to(iota, s.shape)
    M = np.full(s.shape, 1.6)
    R = M * (G * Ms / c**2 / 1e5) / C
    m = np.zeros(s.shape + (len(COLS),))
    m[..., 0], m[..., 1] = M, R
    m[..., 2] = np.sqrt(s * G * Ms * M / (R * 1e5) ** 3) / 1e4
    m[..., 5] = iota * M * Ms * (R * 1e5) ** 2 / 1e45
    mu = np.linspace(0, 1, n_mu)
    F, E, A = (v[..., None] for v in _truth(C, s, iota))
    x = mu**2
    y = np.stack([((1 - x) + x / (1 - F) ** 3) ** (-1 / 3), ((1 + E) ** 3 * (1 - x) + (1 + A) ** 3 * x) ** (1 / 3), 0 * F * x], -2)
    err = np.stack([-2e-4 * x, -3e-4 - 3e-4 * x, 0 * x]) * rng.uniform(0.5, 1.5, (n_eos, n_e, 1, 1))
    with h5py.File(path, "w") as h:
        h["model"], h["surface"], h["mu"] = m, y + err[:, :, None], mu
        h["static"] = np.array([1.0, 1.0, 0.0])[:, None] + err
        f0, e0, a0 = (v / 1e-9 for v in _truth(C[..., 0], np.full(C[..., 0].shape, 1e-9), iota[..., 0]))
        one = np.ones_like(f0)
        h["ht"] = np.stack([1.6 * one, one, C[..., 0], f0, 0 * one, e0, a0, iota[..., 0] / C[..., 0] ** 2, one], -1)
        h["M_TOV"], h["eos"] = np.full(n_eos, 2.2), [f"E{i}" for i in range(n_eos)]
        h.attrs.update(model=COLS, ht=["M", "R", "C", "flat", "gauge", "g_eq", "g_pole", "Ibar", "Qbar"])


def test_recovers_a_known_surface(tmp_path):
    a, b = tmp_path / "a.h5", tmp_path / "b.h5"
    _write(a, 1)
    _write(b, 2)
    d, t = ss.load(a), ss.load(b)
    F, E, A = _truth(d["C"], d["sigma"], d["iota"])
    for q, v in zip("FEA", (F, E, A)):                               # static error removed
        np.testing.assert_allclose(d[q], v, atol=1e-10)
    af = ss.angular_forms(d)
    assert min(af, key=lambda p: af[p][0]) == -3 and min(af, key=lambda p: af[p][1]) == 3
    assert np.abs(d["raw_F"] - F).min() > 5e-5                       # it was there
    fit = {q: ss.fit_one(d, q, True) for q in ss.QUANT}
    assert len(fit["F"]["terms"]) == 3 and "D(ι)" in ss.formula(fit["F"])
    R, g = ss.shape(fit, t["C"], t["sigma"], t["mu"], t["iota"])     # another set of stars
    np.testing.assert_allclose(R, t["R"], atol=2e-7)
    np.testing.assert_allclose(g, t["g"], atol=2e-7)
    ss.main(["--train", str(a), "--test", str(b), "--out", str(tmp_path / "out")])
    assert (tmp_path / "out" / "surface_shape.json").exists()


def test_darwin_radau_newtonian_values():
    assert np.isclose(ss.darwin_radau(0.4), 1.25)                    # uniform density, exact (Maclaurin)
    n1 = 2 / 3 * (1 - 6 / np.pi**2)                                  # N = 1 polytrope: exact flattening 15/(2 pi^2)
    assert abs(ss.darwin_radau(n1) / (7.5 / np.pi**2) - 1) < 7e-3


def test_published_formulas_at_the_pole_and_equator():
    mu = np.array([0.0, 1.0])
    R, g = ss.algendy_morsink([0.2], [0.05], mu)
    np.testing.assert_allclose(R[0], [1, 1 - 0.05 * 0.582])
    np.testing.assert_allclose(g[0], [1 + 0.05 * (-0.791 + 0.1552), 1 + 0.05 * (1.138 - 0.2862)])
    R, _ = ss.mauviard([0.2], [0.05], mu)
    np.testing.assert_allclose(R[0], [1, 1 - 0.05 * 0.63875], atol=1e-6)


def test_compact_set_is_recovered_and_newtonian():
    rng = np.random.default_rng(0)
    n = 400
    d = {"C": rng.uniform(0.1, 0.3, n), "sigma": rng.uniform(0.01, 0.25, n), "iota": rng.uniform(0.3, 0.45, n), "row": np.arange(n) % 8}
    p = {"a": 2.3, "k": 0.35, "b1": 1.1, "b2": 1.8, "c1": 0.5, "c2": 1.7}
    d["F"], d["E"], d["A"] = ss.compact(p, d["C"], d["sigma"], d["iota"])
    f, e, a = (v / 1e-9 for v in ss.compact(p, d["C"], np.full(n, 1e-9), d["iota"]))
    q = ss.fit_compact(d, {"C": d["C"], "Ibar": d["iota"] / d["C"] ** 2, "flat": f, "g_eq": e, "g_pole": a})
    np.testing.assert_allclose([q[k] for k in p], list(p.values()), rtol=1e-5)
    # C, sigma -> 0, N = 1 polytrope: F = D(iota), E = F - 3/2, A = 1 (Clairaut)
    i, s = 2 / 3 * (1 - 6 / np.pi**2), 1e-7
    np.testing.assert_allclose(np.array(ss.compact(q, 0.0, s, i)) / s, [ss.darwin_radau(i), ss.darwin_radau(i) - 1.5, 1], rtol=1e-6)


def test_mass_as_third_input_is_recovered():
    rng = np.random.default_rng(3)
    n = 4000
    C, s, M = rng.uniform(0.12, 0.3, n), rng.uniform(0.01, 0.25, n), rng.uniform(1.0, 2.4, n)
    x, m = C / 0.2 - 1, M - 1.6
    F = s * (0.64 - 0.2 * x + 0.1 * m - 0.3 * s - 0.05 * x * m)
    r = ss.fit_one({"C": C, "sigma": s, "M": M, "iota": 0 * C, "F": F, "row": np.zeros(n, int)}, "F", "M", 1.05)
    np.testing.assert_allclose(ss.value(r, C, s, M), F, rtol=1e-4)
    assert "m" in ss.formula(r) and "D(" not in ss.formula(r)
