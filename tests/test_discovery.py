"""Phase 7 score: an exactly universal relation scores 0, a near-miss scores its known shift, and the
naive per-observable spread fails on both (plan, Phase 7.4 'synthetic ground truth')."""
import numpy as np
import pytest
import torch

from src.discovery.baseline import fit_relation
from src.discovery.observables import EXACT, candidate_subsets, exponents
from src.discovery.score import pair_score_row, sqrtm_psd, triple_score

EPS = 0.02          # near-miss: the third member's surface shifts by EPS * z_0 (relative)


def _field(z, s, u):
    """Three observables that all depend on the EOS code z = (z0, z1) and on (s, u):
    y1, y2 vary with z; y3 = G(y1, y2) exactly (universal); y4 = G(y1, y2) (1 + EPS z0) (near miss)."""
    y1 = torch.exp(0.5 * s + 0.3 * z[:, 0] + 0.2 * u * (1 + 0.5 * z[:, 1]))
    y2 = torch.exp(0.8 * u + 0.4 * z[:, 1] - 0.1 * s * (1 + z[:, 0]))
    G = y1**0.7 * y2**-0.4 * torch.exp(0.1 * torch.log(y1) * torch.log(y2))
    return torch.stack([y1, y2, G, G * (1 + EPS * z[:, 0])], 1)


def _log_jac(z, s, u):
    z = torch.as_tensor(z, dtype=torch.float64).requires_grad_(True)
    s = torch.as_tensor(s, dtype=torch.float64).requires_grad_(True)
    u = torch.as_tensor(u, dtype=torch.float64).requires_grad_(True)
    y = torch.log(_field(z, s, u))
    J = []
    for c in range(y.shape[1]):
        gz, gs, gu = torch.autograd.grad(y[:, c].sum(), (z, s, u), retain_graph=True)
        J.append(torch.cat([gs[:, None], gu[:, None], gz], 1).numpy())
    return J


def test_score_separates_universal_from_near_miss():
    rng = np.random.default_rng(0)
    P = 400
    z = rng.normal(0, [0.5, 0.3], size=(P, 2))
    s, u = rng.uniform(-1, 0.2, P), rng.uniform(0.2, 1, P)
    J1, J2, J3, J4 = _log_jac(z, s, u)
    Sigma = np.diag([0.5**2, 0.3**2])
    Sh = sqrtm_psd(Sigma)
    uni = triple_score([J1, J2, J3], Sh)
    near = triple_score([J1, J2, J4], Sh)
    assert np.max(uni["scatter"][:, 2]) < 1e-12                       # exactly universal
    # near miss: ln y4 = ln G + ln(1 + EPS z0) -> scatter of member 3 = EPS * std(z0) to first order
    assert np.median(near["scatter"][:, 2]) == pytest.approx(EPS * 0.5 / (1 + EPS * np.median(z[:, 0])), rel=0.05)
    # the naive per-observable EOS response is large for both: it cannot tell them apart
    assert np.median(uni["naive"][:, 2]) > 0.05 and np.median(near["naive"][:, 2]) > 0.05


def test_pair_score_on_a_row():
    rng = np.random.default_rng(1)
    P = 200
    z = rng.normal(0, [0.5, 0.3], size=(P, 2))
    s, u = rng.uniform(-1, 0.2, P), np.zeros(P)
    J1, J2, J3, J4 = _log_jac(z, s, u)
    Sh = sqrtm_psd(np.diag([0.25, 0.09]))
    # on a row (u fixed) the pair (y1, y3) is NOT universal (y3 also depends on y2, which moves with z)
    r = pair_score_row([J1, J3], Sh)
    assert np.median(r["scatter"][:, 1]) > 1e-3


def test_exact_subsets_are_excluded():
    names = ["chi", "Ibar", "MOmega", "C", "sigma", "M"]
    trip = candidate_subsets(names, 3)
    assert all(not (e <= set(t)) for t in trip for e in EXACT)
    assert ("chi", "Ibar", "M") in trip
    a, b = exponents("sigma", ["M_over_MTOV", "R_e_over_RTOV", "chi", "I_bar"])
    assert a == [-3.0, 3.0, 2.0, -2.0] and b == -3.0


def test_polynomial_control_finds_an_exact_relation():
    rng = np.random.default_rng(2)
    X = rng.uniform(-1, 1, size=(4000, 2))
    y = 0.3 + X[:, 0] ** 2 - 0.5 * X[:, 0] * X[:, 1]
    r = fit_relation(y[:3000], X[:3000], y[3000:], X[3000:], deg=3)
    assert r["test_rms"] < 1e-10
    noisy = fit_relation(y[:3000] + 0.01 * rng.normal(size=3000), X[:3000], y[3000:], X[3000:], deg=3)
    assert noisy["train_rms"] == pytest.approx(0.01, rel=0.1)


def test_chebyshev_basis_spans_the_total_degree_monomials():
    from math import comb
    from src.discovery.baseline import exponents
    for k, deg in ((1, 7), (2, 12), (3, 6)):
        e = exponents(k, deg)
        assert len(e) == len(set(e)) == comb(deg + k, k) and max(map(sum, e)) == deg
    rng = np.random.default_rng(4)
    X = rng.normal(size=(3000, 3)) * [1.0, 5.0, 0.01] + [0.0, 40.0, -3.0]     # badly scaled, offset inputs
    y = 1 + X[:, 0] ** 3 * X[:, 2] - 0.01 * X[:, 1] ** 2 * X[:, 0] + X[:, 2] ** 4
    r = fit_relation(y[:2000], X[:2000], y[2000:], X[2000:], deg=4)
    assert r["test_rms"] < 1e-9 * np.abs(y).max()


def test_polynomial_control_is_stable_at_high_degree_and_many_stars():
    # skewed, long-tailed inputs like ln I_bar and ln T/W: standardised monomials of degree 12-15 were
    # so ill conditioned that lstsq's row-count-dependent cutoff discarded parts of the fit (residual
    # grew with degree and with the number of stars). More degree must never fit worse.
    rng = np.random.default_rng(5)
    n = 200_000
    X = np.column_stack([rng.normal(size=n) ** 2, rng.exponential(size=n)])
    y = np.sin(X[:, 0]) * np.exp(-0.3 * X[:, 1]) + 1e-4 * rng.normal(size=n)
    tr, te = slice(0, n - 20_000), slice(n - 20_000, n)
    sd = {d: 1.4826 * fit_relation(y[tr], X[tr], y[te], X[te], deg=d)["test_median_abs"] for d in (6, 9, 12, 15)}
    assert sd[9] <= 1.05 * sd[6] and sd[12] <= 1.05 * sd[9] and sd[15] <= 1.05 * sd[12], sd


def test_iq_frequency_and_the_momega_identity():
    from src.discovery.iq_test import F0_HZ, ln_f_hz
    from src.discovery.score import triple_score
    # 1.4 M_sun at M Omega = 0.1: f = F0 * 0.1 / 1.4 with F0 = c^3/(2 pi G M_sun) = 32.3 kHz
    assert F0_HZ == pytest.approx(32_310, rel=2e-3)
    assert np.exp(ln_f_hz(np.log(0.1), np.log(0.7), np.log(2.0))) == pytest.approx(F0_HZ * 0.1 / 1.4)
    # {Ibar, Qbar, chi} and {Ibar, Qbar, MOmega = chi/Ibar} are one surface: with Qbar dependent both
    # hold (Ibar, chi) fixed, so its scatter is identical star by star
    rng = np.random.default_rng(6)
    JI, JQ, Jc = (rng.normal(size=(50, 2 + 4)) for _ in range(3))
    Sh = np.eye(4)
    a = triple_score([JI, JQ, Jc], Sh)["scatter"][:, 1]
    b = triple_score([JI, JQ, Jc - JI], Sh)["scatter"][:, 1]
    assert np.allclose(a, b)


def test_zero_exponent_channels_do_not_poison_static_row():
    from src.discovery.score import observable_logs
    names = ["M_over_MTOV", "R_e_over_RTOV", "chi", "I_bar"]
    vals = np.array([[0.9, 1.1, 0.0, np.nan]])           # a static star: chi = 0, I_bar undefined
    J = np.full((1, 4, 3), 0.1)
    J[0, 2:] = np.nan
    L = observable_logs(vals, J, names, np.array([np.log(0.3)]), np.zeros(1), ["M", "C"])
    assert np.isfinite(L["M"][0]).all() and np.isfinite(L["C"][0]).all() and np.isfinite(L["C"][1]).all()
    assert L["C"][0][0] == pytest.approx(np.log(0.9 / 1.1 * 0.3))


def test_ctov_head_recovers_a_quadratic_and_its_gradient():
    from src.discovery.search import fit_ctov_head
    rng = np.random.default_rng(3)
    Z = rng.normal(size=(800, 4))
    y = 0.3 * Z[:, 0] - 0.2 * Z[:, 1] ** 2 + 0.1 * Z[:, 2] * Z[:, 3]
    f, g, r2 = fit_ctov_head(Z, y)
    assert r2 > 0.999
    Zt = rng.normal(size=(50, 4))
    assert np.allclose(f(Zt), 0.3 * Zt[:, 0] - 0.2 * Zt[:, 1] ** 2 + 0.1 * Zt[:, 2] * Zt[:, 3], atol=1e-3)
    gt = np.column_stack([0.3 + 0 * Zt[:, 0], -0.4 * Zt[:, 1], 0.1 * Zt[:, 3], 0.1 * Zt[:, 2]])
    assert np.allclose(g(Zt), gt, atol=2e-3)


def test_pca_field_jacobians(data):
    """PCA-k as a linear decoder: d ln f / dz exact, d ln f / ds matches a finite difference along x."""
    from types import SimpleNamespace
    from src.data.frames import ChannelNormalizer
    from src.discovery.representations import PCARep
    norm = ChannelNormalizer.fit(data, "train")
    ids = list(data.eos_ids)
    ref = SimpleNamespace(data=data, channel_names=list(data.channel_names), mean=norm.mean, std=norm.std,
                          train_ids=[ids[i] for i in data.indices("train")],
                          test_ids=[ids[i] for i in data.indices("test")])
    rep = PCARep(ref, 3)
    k_te, ix, iu = np.array([0, 0]), np.array([3, 4]), np.array([4, 5])
    vals, J = rep.log_jacobians(k_te, ix, iu)
    c = list(data.channel_names).index("M/M_TOV")
    z0 = rep.Zte[0].copy()
    for kk in range(3):                                     # exact in z
        rep.Zte[0] = z0 + 1e-4 * np.eye(3)[kk]
        vp, _ = rep.log_jacobians(k_te, ix, iu)
        rep.Zte[0] = z0
        assert (np.log(vp[0, c]) - np.log(vals[0, c])) / 1e-4 == pytest.approx(J[0, c, 2 + kk], rel=1e-3, abs=1e-8)
    s = np.log(data.x)                                      # along s: spline vs central difference of nodes
    _, Jm = rep.log_jacobians(k_te, ix - 1, iu)
    v_lo, _ = rep.log_jacobians(k_te, ix - 1, iu)
    v_hi, _ = rep.log_jacobians(k_te, ix + 1, iu)
    fd = (np.log(v_hi[:, c]) - np.log(v_lo[:, c])) / (s[ix + 1] - s[ix - 1])
    assert np.allclose(J[:, c, 0], fd, rtol=0.1, atol=1e-3)


# --- Krueger-Celato sequences: a field where M_n = F(Omega_n) exactly, R_n misses it by a known EOS
# --- shift and T/W_n by a known x-dependence
EPS_R, KAPPA = 0.03, 0.05


def _kc_channels(z, s, u):
    """All nine frame channels (torch) of a synthetic family with known sequence relations."""
    from src.discovery.observables import CHANNELS
    q = 0.3 * z[:, 0] + 0.1 * s
    Wn = u * torch.exp(q * (u - 1))                                  # Omega/Omega_K of the column, 1 at u = 1
    F = Wn**2
    Ms, dM = 0.8 + 0.1 * z[:, 1] + 0.05 * s, 0.2 + 0.05 * z[:, 0]
    M = Ms + dM * F                                                   # M_n = F exactly
    Rs, dR = 1.0 + 0.1 * z[:, 0], 0.4 + 0.1 * z[:, 1]
    R = Rs + dR * F * (1 + EPS_R * z[:, 0] * (1 - Wn))               # R_n = F (1 + EPS_R z0 (1 - Omega_n))
    TW = 0.1 * (1 + 0.2 * z[:, 1]) * F * (1 + KAPPA * s * (1 - Wn))   # T/W_n = F (1 + KAPPA s (1 - Omega_n))
    c = 0.5 + 0.1 * z[:, 1] + 0.02 * s
    ch = {"M_over_MTOV": M, "R_e_over_RTOV": R, "Rp_over_Re": 1 - 0.4 * F, "chi": Wn * M * c,
          "eta": Wn, "I_bar": torch.ones_like(M), "Omega_over_OmegaK": Wn, "T_W": TW,
          "M0_over_M": torch.full_like(M, 1.1)}
    return torch.stack([ch[n] for n in CHANNELS], 1), Wn


class _FakeRep:
    kind, label = "fake", "fake"

    def __init__(self, Zte, s_grid, u_grid):
        from src.discovery.observables import CHANNELS
        self.channel_names = list(CHANNELS)
        self.Zte, self.s, self.u = Zte, s_grid, u_grid

    def log_jacobians(self, k_te, ix, iu):
        z = torch.as_tensor(self.Zte[k_te], dtype=torch.float64).requires_grad_(True)
        s = torch.as_tensor(self.s[ix], dtype=torch.float64).requires_grad_(True)
        u = torch.as_tensor(self.u[iu], dtype=torch.float64).requires_grad_(True)
        v, _ = _kc_channels(z, s, u)
        J = []
        for c in range(v.shape[1]):
            gs, gu, gz = torch.autograd.grad(v[:, c].sum(), (s, u, z), retain_graph=True, allow_unused=True)
            gs = torch.zeros_like(s) if gs is None else gs
            gu = torch.zeros_like(u) if gu is None else gu
            gz = torch.zeros_like(z) if gz is None else gz
            J.append(torch.cat([gs[:, None], gu[:, None], gz], 1))
        vals = v.detach().numpy()
        with np.errstate(divide="ignore", invalid="ignore"):
            Jl = torch.stack(J, 1).detach().numpy() / vals[:, :, None]
        Jl[vals <= 0] = np.nan
        return vals, Jl


def test_kc_sequence_scores():
    from src.discovery.sequences import data_sequences, latent_sequences, rank1_score
    rng = np.random.default_rng(3)
    sd = np.array([0.5, 0.3])
    Zte = rng.normal(0, sd, size=(6, 2))
    s_grid, u_grid = np.log(np.linspace(0.4, 1.0, 7)), np.array([0.0, 0.2, 0.4, 0.6, 0.8, 0.95, 1.0])
    rep = _FakeRep(Zte, s_grid, u_grid)
    k, ix, iu = np.meshgrid(np.arange(6), np.arange(7), np.arange(1, 6), indexing="ij")
    k, ix, iu = k.ravel(), ix.ravel(), iu.ravel()
    lat = latent_sequences(rep, k, ix, iu, 0, 6)
    lnW, JW = lat["Omega_n"]
    z, s = torch.as_tensor(Zte[k]), torch.as_tensor(s_grid[ix])
    Wn = _kc_channels(z, s, torch.as_tensor(u_grid[iu]))[1].numpy()
    assert np.allclose(lnW, np.log(Wn), atol=1e-12)
    Sh = sqrtm_psd(np.diag(sd**2))
    for q in ("M", "M0", "Rp_Re"):                                    # exactly universal, no x-dependence
        sc = rank1_score(lat[q][1], JW, Sh)
        assert np.max(sc["eos"]) < 1e-10 and np.max(sc["x_slope"]) < 1e-10, q
    r = rank1_score(lat["R_e"][1], JW, Sh)                            # EOS shift of ln R_n at fixed Omega_n
    expect = EPS_R * (1 - Wn) * sd[0] / (1 + EPS_R * Zte[k, 0] * (1 - Wn))
    assert np.allclose(r["eos"], expect, rtol=1e-6)
    t = rank1_score(lat["T_W"][1], JW, Sh)                            # x-dependence, no EOS part
    assert np.max(t["eos"]) < 1e-10
    assert np.allclose(t["x_slope"], KAPPA * (1 - Wn) / (1 + KAPPA * s_grid[ix] * (1 - Wn)), rtol=1e-6)
    # the data path on frames built from the same field gives ln M_n = ln F(Omega_n)
    K, Nx, Nu = 6, 7, 7
    kk, xx, uu = np.meshgrid(np.arange(K), np.arange(Nx), np.arange(Nu), indexing="ij")
    v, _ = _kc_channels(torch.as_tensor(Zte[kk.ravel()]), torch.as_tensor(s_grid[xx.ravel()]),
                        torch.as_tensor(u_grid[uu.ravel()]))
    frames = v.numpy().reshape(K, Nx, Nu, -1).transpose(0, 3, 1, 2)
    mask = np.ones((K, Nx, Nu), bool)
    mask[:, :, [0, 6]] = False
    lnQ, lnWd, fac = data_sequences(frames, rep.channel_names, u_grid, mask)
    assert np.allclose(fac["T_W"][np.isfinite(lnWd)], 1.0)
    ok = np.isfinite(lnWd)
    assert ok.sum() == K * Nx * 5
    assert np.allclose(lnQ["M"][ok], 2 * lnWd[ok], atol=1e-12)
    assert np.allclose(lnQ["T_W"][ok], 2 * lnWd[ok] + np.log1p(KAPPA * s_grid[xx[ok]] * (1 - np.exp(lnWd[ok]))), atol=1e-12)


def test_breaking_helpers():
    from src.discovery.breaking import feature_correlations, node_map
    ix, iu = np.array([0, 0, 1, 1, 1]), np.array([2, 2, 0, 0, 1])
    m = node_map(np.array([1.0, 3.0, 5.0, 7.0, 9.0]), ix, iu, (2, 3), np.median)
    assert m[0, 2] == 2.0 and m[1, 0] == 6.0 and m[1, 1] == 9.0 and np.isnan(m[0, 0])
    rng = np.random.default_rng(4)
    F = rng.normal(size=(500, 6))
    t = -2.0 * F[:, 3] + 0.05 * rng.normal(size=500)
    names = ["a", "b", "C_TOV", "d", "e", "f"]
    r = feature_correlations(t, F, names)
    assert r["top"][0][0] == "d" and r["top"][0][1] < -0.99
    assert r["cv_r2_all_features"] > 0.99 and abs(r["r_C_TOV"]) < 0.15



def test_closed_forms_recover_known_relations():
    from src.discovery.closed_forms import BR16_ROT, fit_form, predict_form, rel_metrics
    rng = np.random.default_rng(6)
    n = 3000
    Ibar, chi, C = rng.uniform(6, 20, n), rng.uniform(0.05, 0.7, n), rng.uniform(0.1, 0.3, n)
    base = 5.5 * Ibar - 50 + 3 * chi**2 + 0.4 * Ibar * chi**2                  # Jiang-type with chi terms
    WM = np.where(base > 0, base, np.nan) ** -0.5
    p = BR16_ROT
    BEM = p["d1"] * (1 + p["a"] * chi + p["b"] * chi**2) * C + p["d2"] * (1 + p["g"] * chi + p["e"] * chi**2) * C**2
    ok = 5.5 * Ibar - 50 > 1
    t = {k: v[ok] for k, v in dict(Ibar=Ibar, chi=chi, C=C, WM=WM, BEM=BEM).items()}
    tr = {k: v[: len(v) // 2] for k, v in t.items()}
    te = {k: v[len(v) // 2:] for k, v in t.items()}
    for name, dep in (("WM_jiang_chi2", "WM"), ("BE_BR16", "BEM")):
        coef = fit_form(name, tr)
        m = rel_metrics(predict_form(name, coef, te, tr), te[dep])["all"]
        assert m["max"] < 1e-9, name
    coef = fit_form("BE_BR16", tr)                     # (d1, d1 a, d1 b, d2, d2 g, d2 e)
    assert np.allclose(coef, [p["d1"], p["d1"] * p["a"], p["d1"] * p["b"], p["d2"], p["d2"] * p["g"], p["d2"] * p["e"]])
    # I_bar alone cannot carry the chi-dependence: a clearly larger error
    coef = fit_form("WM_Ibar_only_d4", tr)
    assert rel_metrics(predict_form("WM_Ibar_only_d4", coef, te, tr), te["WM"])["all"]["robust"] > 1e-3


def test_rotating_rows_by_index():
    from src.discovery.search import rotating_rows
    u = np.array([0.0, 0.2, 0.5, 0.9956, 0.9989, 1.0])
    assert rotating_rows(u).tolist() == [False, True, True, True, False, False]
    with pytest.raises(ValueError):
        rotating_rows(np.array([0.1, 0.2, 0.5, 0.9, 0.95, 1.0]))


def test_triple_score_tolerates_nonfinite_stars():
    rng = np.random.default_rng(7)
    J = [rng.normal(size=(20, 5)) for _ in range(3)]
    J[1][3] = np.nan
    sc = triple_score(J, np.eye(3))
    assert np.isnan(sc["sv_ratio"][3]) and np.isfinite(np.delete(sc["sv_ratio"], 3)).all()


CF_CHANNELS = ["M_over_MTOV", "R_e_over_RTOV", "Rp_over_Re", "chi", "eta", "I_bar", "Omega_over_OmegaK", "T_W",
               "M0_over_M"]


def _write_family(path, n_eos, a_range, shift=0.0, all_test=False, seed=0, qbar_noise=None):
    """Toy frames with the real channel names and W/M = exp(-1.2 + 0.5 chi^2) I_bar^-0.6 (1 + shift) exactly.
    qbar_noise: also a Q_bar channel, Q_bar = exp(-0.5 + 0.1 chi^2) I_bar^0.8 exactly, times (1 + noise)
    below u = 0.45 (like RNS's slow-rotation quadrature noise)."""
    import h5py
    rng = np.random.default_rng(seed)
    names = CF_CHANNELS + (["Q_bar"] if qbar_noise is not None else [])
    x, u = np.geomspace(0.4, 1.0, 8), np.array([0, 0.2, 0.35, 0.5, 0.65, 0.8, 0.9, 1.0])
    a = rng.uniform(*a_range, n_eos)
    X, U = np.meshgrid(x, u, indexing="ij")
    F = np.full((n_eos, len(names), len(x), len(u)), np.nan, np.float32)
    for k in range(n_eos):
        chi = 0.65 * U * (1 + 0.1 * a[k])
        ibar = 8 * (1 + 0.5 * a[k]) * X ** -0.6 * (1 + 0.2 * U)
        wm = np.exp(-1.2 + 0.5 * chi ** 2) * ibar ** -0.6 * (1 + shift)
        ch = {"M_over_MTOV": X ** 0.8 * (1 + 0.1 * U), "R_e_over_RTOV": X ** -0.2 * (1 + 0.1 * U),
              "Rp_over_Re": 1 - 0.35 * U ** 2, "chi": chi, "eta": U, "I_bar": np.where(U > 0, ibar, np.nan),
              "Omega_over_OmegaK": U, "T_W": np.where(U > 0, chi ** 2 / (2 * ibar * wm), 0.0),
              "M0_over_M": 1.08 + 0.05 * X * (1 + a[k])}
        if qbar_noise is not None:
            q = np.exp(-0.5 + 0.1 * chi ** 2) * ibar ** 0.8
            q = q * np.where(U < 0.45, 1 + qbar_noise * rng.standard_normal(U.shape), 1.0)
            ch["Q_bar"] = np.where(U > 0, q, np.nan)
        for c, n in enumerate(names):
            F[k, c] = ch[n]
    split = np.array(["test"] * n_eos) if all_test else np.array((["train"] * 8 + ["val", "test"]) * (n_eos // 10))
    with h5py.File(path, "w") as h:
        h.attrs["channel_names"] = names
        h["frames"], h["x"], h["u"] = F, x, u
        h["valid_mask"] = np.ones((n_eos, len(x), len(u)), bool)
        h["stable_mask"] = np.ones((n_eos, len(x), len(u)), bool)
        h["eos_ids"] = np.array([f"E{seed}_{k}" for k in range(n_eos)], dtype="S")
        h["split"] = split.astype("S")
        h["eos_features"] = np.column_stack([0.2 + 0.05 * a, 2.0 + 0.3 * a]).astype(np.float32)
        h["eos_features"].attrs["feature_names"] = ["C_TOV", "M_TOV"]


def test_closed_forms_out_of_family_tells_shift_from_scatter(tmp_path):
    """The same exact W/M(I_bar, chi) in another family transfers with zero error; the same relation shifted
    by 1 % shows up as a -1 % bias in transfer, while the family's own refit stays exact."""
    from src.discovery.closed_forms import report, run
    f1, f2, f3 = tmp_path / "a.h5", tmp_path / "b.h5", tmp_path / "c.h5"
    _write_family(f1, 60, (0.0, 1.0), seed=1)
    _write_family(f2, 40, (0.5, 1.5), all_test=True, seed=2)                 # partly outside the train range
    _write_family(f3, 40, (0.0, 1.0), shift=0.01, all_test=True, seed=3)
    res = run(str(f1), [str(f2), str(f3)])
    same, shifted = res["out_of_family"][str(f2)], res["out_of_family"][str(f3)]
    key = "lnWM(lnI, chi2) deg 4"
    assert same["wm_scan"][key]["all"]["max"] < 1e-6
    assert shifted["wm_scan"][key]["all"]["bias"] == pytest.approx(1 / 1.01 - 1, abs=1e-6)
    h = shifted["half_split"]
    assert h["own"]["wm_scan"][key]["all"]["max"] < 1e-6
    assert h["transfer"]["wm_scan"][key]["all"]["bias"] == pytest.approx(1 / 1.01 - 1, abs=1e-6)
    assert h["n_eos_fit"] + h["n_eos_score"] == 40
    assert "Shifted or wider?" in report(res, tmp_path)
    ins = same["inside_train_range"]                       # family b reaches beyond a's range in a
    assert 0.2 < ins["fraction_chi_lnIbar"] < 1.0
    assert ins["lnWM(lnI, chi2) deg 6"]["all"]["max"] < 1e-6


def test_inside_range():
    from src.discovery.closed_forms import inside_range
    ref = {"c": np.repeat(np.linspace(0, 1, 50), 40), "v": np.tile(np.linspace(0, 1, 40), 50)}
    t = {"c": np.array([0.5, 0.5, 0.5]), "v": np.array([0.5, 1.2, -0.1])}
    assert inside_range(ref, t, "c", lambda q: q["v"], n_bins=10).tolist() == [True, False, False]


def test_load_frames_out_of_family_flag(tmp_path):
    from src.data.frames import load_frames
    f = tmp_path / "b.h5"
    _write_family(f, 10, (0.0, 1.0), all_test=True)
    with pytest.raises(ValueError, match="no EOS in the train split"):
        load_frames(f)
    assert load_frames(f, require_train=False).n_eos == 10


def test_search_scores_qbar_only_where_rns_resolves_it(tmp_path, monkeypatch):
    """Q_bar enters the search only if the frames have it, and only on u >= 0.45: an exact Q_bar(I_bar, chi)
    with 5 % noise on the slow rows comes out tight; scored on every row it would not."""
    from types import SimpleNamespace
    from src.data.frames import ChannelNormalizer, load_frames
    from src.discovery import observables as O
    from src.discovery.representations import PCARep
    from src.discovery.search import run as search_run
    f = tmp_path / "q.h5"
    _write_family(f, 60, (0.0, 1.0), seed=4, qbar_noise=0.05)
    data = load_frames(f)
    assert "Qbar" in O.available(data.channel_names) and "Qbar" not in O.available(CF_CHANNELS)
    norm = ChannelNormalizer.fit(data, "train")
    ids = list(data.eos_ids)
    ref = SimpleNamespace(data=data, channel_names=list(data.channel_names), mean=norm.mean, std=norm.std,
                          train_ids=[ids[i] for i in data.indices("train")], test_ids=[ids[i] for i in data.indices("test")])

    def qrow(res):
        return next(c for c in res["regions"]["2d"]["candidates"] if set(c["subset"]) == {"chi", "Ibar", "Qbar"})

    good = qrow(search_run(PCARep(ref, 3), str(f), deg_triple=4, deg_pair=4))
    assert good["u_min"] == 0.45 and good["data_scatter"] < 2e-3
    monkeypatch.setitem(O.U_MIN, "Qbar", 0.0)
    bad = qrow(search_run(PCARep(ref, 3), str(f), deg_triple=4, deg_pair=4))
    assert bad["u_min"] == 0.0 and bad["data_scatter"] > 5 * good["data_scatter"]


def test_search_skips_subsets_a_family_has_no_values_for(tmp_path):
    """A family without Q_bar (the channel exists, every value NaN, as EOS/106 in a multi-family set) gets
    no Qbar subsets; the other subsets are scored as usual."""
    from types import SimpleNamespace
    import h5py
    from src.data.frames import ChannelNormalizer, load_frames
    from src.discovery.representations import PCARep
    from src.discovery.search import run as search_run
    f = tmp_path / "q.h5"
    _write_family(f, 60, (0.0, 1.0), seed=4, qbar_noise=0.05)
    norm = ChannelNormalizer.fit(load_frames(f), "train")
    with h5py.File(f, "r+") as h:
        names = [n.decode() if isinstance(n, bytes) else str(n) for n in
                 (h.attrs["channel_names"] if "channel_names" in h.attrs else h["frames"].attrs["channel_names"])]
        fr = h["frames"][()]
        fr[:, names.index("Q_bar")] = np.nan
        h["frames"][...] = fr
    data = load_frames(f)
    ids = list(data.eos_ids)
    ref = SimpleNamespace(data=data, channel_names=list(data.channel_names), mean=norm.mean, std=norm.std,
                          train_ids=[ids[i] for i in data.indices("train")], test_ids=[ids[i] for i in data.indices("test")])
    res = search_run(PCARep(ref, 3), str(f), deg_triple=4, deg_pair=4)
    cands = [c for reg in res["regions"].values() for c in reg["candidates"]]
    assert cands and not any("Qbar" in c["subset"] for c in cands)
    assert all(np.isfinite(c["data_scatter"]) for c in cands)


def test_dependence_measures():
    from src.discovery.extra_controls import dcor, ksg_mi
    rng = np.random.default_rng(7)
    a, b = rng.normal(size=3000), rng.normal(size=3000)
    assert dcor(a, b) < 0.08 and dcor(a, 2 * a + 1) == pytest.approx(1.0)
    c = 0.9 * a + np.sqrt(1 - 0.81) * b                          # Gaussian, rho = 0.9: MI = -ln(1 - rho^2)/2
    assert abs(ksg_mi(a, b)) < 0.03 and ksg_mi(a, c) == pytest.approx(-0.5 * np.log(1 - 0.81), abs=0.05)


def test_restrict_family_keeps_one_family():
    from types import SimpleNamespace
    from src.discovery.search import restrict_family
    rep = SimpleNamespace(train_ids=["eos106_EOS1", "pqcd_v1_SMP1", "pqcd_v1_SMP2"], Z=np.arange(6.0).reshape(3, 2),
                          test_ids=["pqcd_v1_SMP3", "eos106_EOS2"], Zte=np.array([[9.0, 9.0], [8.0, 8.0]]), label="d")
    restrict_family(rep, "pqcd_v1")
    assert rep.train_ids == ["pqcd_v1_SMP1", "pqcd_v1_SMP2"] and rep.Z.tolist() == [[2.0, 3.0], [4.0, 5.0]]
    assert rep.test_ids == ["pqcd_v1_SMP3"] and rep.Zte.tolist() == [[9.0, 9.0]]
    with pytest.raises(ValueError):
        restrict_family(rep, "pqcd_v2")


def _composition_stars(rng, case, n_eos=160, n_train=120, nt=14, nq=14):
    """Synthetic ln chi, ln Ibar, ln TW, ln Qbar on a grid of nodes, each EOS shifted by its own parameters.
    'rank1': one EOS direction moves chi and Ibar together (chi - k = Ibar - m), so every triple
    breaks but chi - Ibar = k - m is exact; 'rank2': chi and Ibar move independently."""
    t0, q0 = np.meshgrid(np.linspace(-1, 1, nt), np.linspace(-1, 1, nq), indexing="ij")
    t0, q0 = t0.ravel(), q0.ravel()
    rows = []
    for e in range(n_eos):
        p = rng.normal(size=4)
        t, q = t0 + 0.03 * p[0], q0 + 0.03 * p[1]
        k = 0.5 * t + 0.3 * q + 0.1 * t * q
        m = -0.4 * t + 0.6 * q + 0.05 * q ** 2
        if case == "rank1":
            chi, ibar = k + 0.01 * p[2], m + 0.01 * p[2]
        else:
            chi, ibar = k + 0.01 * p[2], m + 0.01 * p[3]
        rows.append({"chi": chi, "Ibar": ibar, "TW": t, "Qbar": q, "eos": np.full(t.size, e), "node": np.arange(t.size)})
    cat = lambda rs: {key: np.concatenate([r[key] for r in rs]) for key in rs[0]}   # noqa: E731
    return cat(rows[:n_train]), cat(rows[n_train:])


def test_composition_is_exact_and_four_observables_find_a_one_dimensional_eos_shift():
    from src.discovery.composition import compose_model_free
    rng = np.random.default_rng(3)
    r1 = compose_model_free(*_composition_stars(rng, "rank1"), deg=6, deg_quad=(4,))
    r2 = compose_model_free(*_composition_stars(rng, "rank2"), deg=6, deg_quad=(4,))
    for r in (r1, r2):                                     # composition of R1 and R2 reproduces R3 and R4
        assert r["newton_converged"] > 0.99
        assert abs(r["R3"]["composed"] / r["R3"]["direct"] - 1) < 0.15
        assert abs(r["R4"]["composed"] / r["R4"]["direct"] - 1) < 0.15
        assert abs(r["R3"]["composed_first_order"] / r["R3"]["composed"] - 1) < 0.1
    best_triple = min(r1["direct"].values())
    assert best_triple > 2.5e-3                            # every triple breaks under the one EOS direction
    assert r1["quad"]["R5_deg4"] < 0.15 * best_triple      # ... but chi(Ibar, T/W, Qbar) is nearly exact
    assert r2["quad"]["R5_deg4"] > 0.7 * min(r2["direct"]["R1"], r2["direct"]["R3"])   # nothing to gain


def test_composition_latent_identity_and_normal_plane():
    from src.discovery.composition import OBS, compose_latent
    rng = np.random.default_rng(5)
    P, d = 40, 6
    L = {n: rng.normal(size=(P, 2 + d)) for n in OBS}
    r = compose_latent(L, np.eye(d))
    assert r["n_stars"] > 0 and r["identity_error_R3"] < 1e-8 and r["identity_error_R4"] < 1e-8
    assert r["R5_best_chi"] <= min(r["scatter"]["R1"], r["scatter"]["R3"]) * (1 + 1e-9)
    # a one-dimensional EOS response (rank-1 B) makes the normal plane degenerate: some relation is exact
    v = rng.normal(size=(P, 4, 1)) @ rng.normal(size=(P, 1, d))
    L1 = {n: np.concatenate([L[n][:, :2], v[:, i]], 1) for i, n in enumerate(OBS)}
    r1 = compose_latent(L1, np.eye(d))
    assert r1["normal_plane_sqrt_l2_l1"] < 1e-6


def test_quad_scan_runs_on_frames_and_scores_transfer(tmp_path):
    import json
    from src.discovery.quad_scan import main as quad_main
    f = tmp_path / "q.h5"
    _write_family(f, 60, (0.0, 1.0), seed=4, qbar_noise=0.0)
    assert quad_main(["--frames", str(f), "--deg", "4", "--out", str(tmp_path / "o")]) == 0
    rows = [r for r in json.loads((tmp_path / "o" / "quad_scan.json").read_text())["rows"] if r]
    labels = {(r["dep"], tuple(r["inputs"])) for r in rows}
    assert ("chi", ("Ibar", "TW", "Qbar")) in labels and ("chi", ("Ibar", "TW", "lnCTOV")) in labels
    assert all(np.isfinite(r["robust"]) and r["n_test"] > 100 for r in rows)


def _variant_of(src, dst, prefix, scale_q=None, d_ln_etov=0.0):
    """The test EOSs of a toy frames file as a separate run: bare ids, all test, Q_bar optionally rescaled
    (one number for every EOS, or one per EOS)."""
    import h5py
    with h5py.File(src, "r") as h:
        names = list(h.attrs["channel_names"])
        te = np.where(h["split"][()].astype(str) == "test")[0]
        F = h["frames"][()][te].astype(np.float64)
        if scale_q is not None:
            s = np.broadcast_to(np.asarray(scale_q, float), (len(te),))
            F[:, names.index("Q_bar")] *= s[:, None, None]
        ids = [i.decode().removeprefix(prefix) for i in h["eos_ids"][()][te]]
        with h5py.File(dst, "w") as g:
            g.attrs["channel_names"] = names
            g["frames"], g["x"], g["u"] = F.astype(np.float32), h["x"][()], h["u"][()]
            for k in ("valid_mask", "stable_mask"):
                g[k] = h[k][()][te]
            g["eos_ids"] = np.array(ids, dtype="S")
            g["split"] = np.array(["test"] * len(te), dtype="S")
            fn = list(h["eos_features"].attrs["feature_names"])
            ef = h["eos_features"][()][te].astype(np.float64)
            if "log10_e_TOV" in fn:
                ef[:, fn.index("log10_e_TOV")] += d_ln_etov / np.log(10.0)
            g["eos_features"] = ef
            g["eos_features"].attrs["feature_names"] = fn


def test_resolution_check_separates_a_common_offset_from_an_eos_dependent_change(tmp_path):
    """Identical rerun: Delta = 0. Qbar 0.1 % high in every EOS: Ibar(Qbar, chi) moves by -1.25e-3
    (d ln Ibar / d ln Qbar = 1/0.8 in the toy) at every star, but its EOS-dependent part stays ~0.
    Qbar off by a different amount per EOS: the EOS-dependent part appears. W/M(Ibar, chi) never moves."""
    from src.discovery.resolution_check import run, sequence
    import h5py
    from src.discovery.resolution_check import report
    f = tmp_path / "prod.h5"
    _write_family(f, 60, (0.0, 1.0), seed=4, qbar_noise=0.0)
    with h5py.File(f, "r+") as h:                       # e_TOV, to exercise the node-shift estimate
        ef = np.column_stack([h["eos_features"][()], np.full(60, 15.0)])
        del h["eos_features"]
        h["eos_features"] = ef
        h["eos_features"].attrs["feature_names"] = ["C_TOV", "M_TOV", "log10_e_TOV"]
    _variant_of(f, tmp_path / "same.h5", "E4_", d_ln_etov=2e-3)
    _variant_of(f, tmp_path / "offset.h5", "E4_", scale_q=1.001)
    g = np.random.default_rng(1).standard_normal(6)
    _variant_of(f, tmp_path / "eos.h5", "E4_", scale_q=1 + 1e-3 * g)
    rels = [("Ibar", ("Qbar", "chi"), 4), ("WM", ("Ibar", "chi"), 4)]
    res = run(str(f), [("same", [(str(tmp_path / "same.h5"), "E4_")]),
                       ("offset", [(str(tmp_path / "offset.h5"), "E4_")]),
                       ("eos", [(str(tmp_path / "eos.h5"), "E4_")])], relations=rels)
    row = {v: {r["dep"]: r for r in rows} for v, rows in res["variants"].items()}
    assert row["same"]["Ibar"]["delta"]["max"] < 1e-6 and row["same"]["Ibar"]["corr"] > 0.9999
    off = row["offset"]["Ibar"]
    assert abs(off["delta"]["median"] + 1.25e-3) < 0.1e-3 and off["delta_eos"]["robust"] < 1e-5
    assert row["eos"]["Ibar"]["delta_eos"]["robust"] > 3e-4
    assert all(row[v]["WM"]["delta"]["max"] < 1e-6 for v in row)
    assert row["same"]["Ibar"]["n_eos"] == 6
    assert abs(row["same"]["Ibar"]["d_ln_etov"]["median"] - 2e-3) < 1e-6 and "node_shift" in row["same"]["Ibar"]
    assert "Δ_EOS" in report(res)
    # second order: a coarse run 2.84x farther off than the fine one (101 -> 151 -> 201)
    fake = {"c": [dict(row["eos"]["Ibar"])], "f": [dict(row["eos"]["Ibar"])]}
    fake["c"][0]["delta_eos"] = {"robust": 2.84e-4}
    fake["f"][0]["delta_eos"] = {"robust": 1e-4}
    res2 = run(str(f), [("eos", [(str(tmp_path / "eos.h5"), "E4_")])], relations=rels[:1],
               seq=(("eos", 101), ("eos", 201)))
    r2 = res2["variants"]["eos"][0]
    assert r2["r_converged"]["robust"] > r2["r_at_variant"]["robust"] > r2["r_prod_eos_nodes"]["robust"] * 0.5
    assert abs(r2["k_rich"] - 2.296) < 1e-3 and "converged" in report(res2)     # the later (fine) entry wins
    from src.discovery.resolution_check import compare  # noqa: F401  (k for a coarse variant: 1 / (1 - (151/101)^2))
    assert abs(1 / (1 - 151 ** 2 / 101 ** 2) + 0.810) < 1e-3
    from src.discovery.resolution_check import star_by_star
    rng = np.random.default_rng(3)
    e = {"E": rng.standard_normal((4, 5))}                           # production error per star
    fc = {"r": {"E": 1.235 * e["E"]}}                                # second order: Delta_c = (2.235 - 1) e
    ff = {"r": {"E": -0.4356 * e["E"]}}                              # Delta_f = (0.5644 - 1) e
    sb = star_by_star(fc, ff, 101, 151, 201)["r"]
    assert sb["corr"] < -0.999 and abs(sb["slope"] - sb["slope_expected"]) < 0.01 and sb["difference_over_correction"] < 0.01
    fn = {"r": {"E": rng.standard_normal((4, 5))}}                   # independent noise: no star-by-star relation
    assert star_by_star(fn, ff, 101, 151, 201)["r"]["difference_over_correction"] > 0.3
    s = sequence(fake, "c", "f", 101, 151, 201)[0]
    assert abs(s["expected"] - 2.84) < 0.01 and abs(s["ratio"] - 2.84) < 1e-9
    assert abs(s["prod_error_eos_robust"] - 2.296e-4) < 1e-6


def test_quad_scan_rel_option_and_published_closed_forms(tmp_path):
    """Papigkiotis & Pappas 2023's tables as transcribed reproduce the lit review's checks (Ibar(0.5, 4) = 11.29;
    D = 1/(2 pi Ibar) consistent; T/|W| plausible), and --rel / --published run on frames."""
    import json
    from src.discovery.quad_scan import main as quad_main, pp23
    assert abs(pp23("Ibar", 0.5, 4.0) - 11.29) < 0.01
    assert abs(1 / (2 * np.pi * pp23("D", 0.5, 4.0)) - pp23("Ibar", 0.5, 4.0)) < 0.1
    assert 0.02 < pp23("TW", 0.5, 3.0) < 0.09
    f = tmp_path / "q.h5"
    _write_family(f, 60, (0.0, 1.0), seed=4, qbar_noise=0.0)
    assert quad_main(["--frames", str(f), "--deg", "4", "--rel", "Ibar:C,chi,Qbar", "--rel", "Ibar:chi,Qbar",
                      "--published", "--out", str(tmp_path / "o")]) == 0
    res = json.loads((tmp_path / "o" / "quad_scan.json").read_text())
    assert {(r["dep"], tuple(r["inputs"])) for r in res["rows"] if r} == {("Ibar", ("C", "chi", "Qbar")), ("Ibar", ("chi", "Qbar"))}
    assert len(res["published"]) >= 3 and all(np.isfinite(p["max"]) for p in res["published"])
    assert "Papigkiotis & Pappas" in (tmp_path / "o" / "quad_scan.md").read_text()


def test_closed_form_quad_finds_the_exact_sparse_form(tmp_path):
    """Toy: ln W/M = -1.2 + 0.5 chi^2 - 0.6 ln Ibar exactly, i.e. three terms {1, L, X} in the chart
    L = ln(Ibar/I0), X = chi^2. Forward selection must pick exactly those first, with ~zero error in W/M
    and in chi (solved from W/M = chi^2 / (2 Ibar T/W)); the structured form must be exact too."""
    from src.discovery.closed_form_quad import forward_select, report, run
    rng = np.random.default_rng(0)
    Phi = np.column_stack([np.ones(500), rng.standard_normal((500, 5))])
    y = 2.0 + 3.0 * Phi[:, 3] - 1.0 * Phi[:, 1]
    assert forward_select(Phi, y, 3) == [0, 3, 1]
    f = tmp_path / "q.h5"
    _write_family(f, 60, (0.0, 1.0), seed=4, qbar_noise=0.0)
    res = run(str(f), u_min=0.45, deg=3, kmax=6, families=())
    path = res["charts"]["X = chi^2"]["path"]
    assert {p["added"] for p in path[:3]} == {"1", "L", "X"}
    assert path[2]["max"] < 1e-5 and path[2]["chi"]["max"] < 1e-5          # float32 frames
    assert res["charts"]["X = chi^2"]["pick_k"] <= 3
    assert all(s["max"] < 1e-5 for s in res["structured"].values())
    assert "Forward selection" in report(res)


def test_kappa_forms_recover_an_exact_power_of_qbar(tmp_path):
    """W/M = F(Ibar, chi) Qbar^0.7 exactly (toy with Q_bar noise per EOS): the kappa form with kappa fitted finds
    0.7 and zero error, kappa = 1 does not; the chi solve and the graded form are exact too."""
    from src.discovery.closed_form_quad import NAMES, make_form, score_form, variables
    rng = np.random.default_rng(0)
    n = 4000
    lnI, chi = rng.uniform(1.5, 3.5, n), rng.uniform(0.3, 0.7, n)
    lnQ = 0.8 * lnI + 0.1 * chi ** 2 - 0.5 + 0.05 * rng.standard_normal(n)      # an "EOS" deviation from I-Q
    lnWM = -1.2 + 0.5 * chi ** 2 - 0.6 * lnI + 0.7 * lnQ
    lnTW = 2 * np.log(chi) - np.log(2.0) - lnI - lnWM                             # W/M = chi^2 / (2 Ibar T/W)
    t = {"WM": lnWM, "Ibar": lnI, "chi": np.log(chi), "Qbar": lnQ, "TW": lnTW}
    tr = {k: v[:3000] for k, v in t.items()}
    te = {k: v[3000:] for k, v in t.items()}
    c = {"I0": 10.0, "X0": 0.0, "Q0": 3.0}
    pred, ncoef, info = make_form("pure", tr, c, d=3)
    assert abs(info["kappa"] - 0.7) < 1e-8 and ncoef == 11
    m = score_form("pure", pred, te, c)
    assert m["wm"]["max"] < 1e-9 and m["chi"]["max"] < 1e-7
    p1, _, _ = make_form("pure", tr, c, d=3, kappa=1.0)
    assert score_form("pure", p1, te, c)["wm"]["robust"] > 1e-3
    pg, _, _ = make_form("graded", tr, c, dH=3, dK=0, dM=None, dG=3)
    assert score_form("graded", pg, te, c)["wm"]["max"] < 1e-8
    pc, _, ic = make_form("chi", tr, c, d=3)
    assert set(NAMES) <= set(t) and variables(te, c).shape == (1000, 3)


def test_kappa1_triple_charts_and_monomial_form():
    """W/M = F(Ibar, chi) Qbar exactly: every chart fits it at modest degree, the monomial form is exact."""
    from src.discovery.closed_form_quad import monomial_form, report_charts, triple_charts
    rng = np.random.default_rng(2)
    n = 3000
    lnI, chi = rng.uniform(1.5, 3.5, n), rng.uniform(0.3, 0.7, n)
    lnQ = 0.8 * lnI + 0.1 * chi ** 2 - 0.5 + 0.05 * rng.standard_normal(n)
    lnWM = -1.2 + 0.5 * chi ** 2 - 0.6 * lnI + lnQ
    t = {"WM": lnWM, "Ibar": lnI, "chi": np.log(chi), "Qbar": lnQ, "TW": 2 * np.log(chi) - np.log(2.0) - lnI - lnWM}
    tr, te = ({k: v[:2000] for k, v in t.items()}, {k: v[2000:] for k, v in t.items()})
    c = {"I0": 10.0, "X0": 0.0, "Q0": 3.0}
    rows = triple_charts(tr, te, c, degrees=(2,))
    assert next(r for r in rows if r["chart"] == "(ln Ī, χ²)")["wm"]["max"] < 1e-9
    m = monomial_form(tr, te, c, 2)
    assert m["wm"]["max"] < 1e-9 and m["chi"]["max"] < 1e-7 and len(m["coef"]) == 6
    assert abs(m["coef"][0] - (-1.2 - 0.6 * np.log(10.0))) < 1e-9        # ln(W/M) - ln Qbar itself: no ln Q0
    assert "Σ a_ij" in report_charts(rows, [m])


def _quad_field(z, s, u, eps=0.0, du=1.0):
    """Four observables: y3 = G(y1, y2) e^{0.7 d}, y4 = H(y1, y2) e^{d + eps z1}, with the EOS deviation
    d = 0.05 z0 + 0.03 z1 (1 + du u). For eps = 0, ln y3 - 0.7 ln y4 is a function of (y1, y2): the quadruple
    is exactly universal although no triple with y3 or y4 is."""
    y1 = torch.exp(0.5 * s + 0.3 * z[:, 0] + 0.2 * u * (1 + 0.5 * z[:, 1]))
    y2 = torch.exp(0.8 * u + 0.4 * z[:, 1] - 0.1 * s * (1 + z[:, 0]))
    d = 0.05 * z[:, 0] + 0.03 * z[:, 1] * (1 + du * u)
    G = y1**0.7 * y2**-0.4 * torch.exp(0.1 * torch.log(y1) * torch.log(y2))
    H = y1**-0.3 * y2**0.9
    return torch.stack([y1, y2, G * torch.exp(0.7 * d), H * torch.exp(d + eps * z[:, 1])], 1)


def _quad_jac(z, s, u, eps=0.0, du=1.0):
    z = torch.as_tensor(z, dtype=torch.float64).requires_grad_(True)
    s = torch.as_tensor(s, dtype=torch.float64).requires_grad_(True)
    u = torch.as_tensor(u, dtype=torch.float64).requires_grad_(True)
    y = torch.log(_quad_field(z, s, u, eps, du))
    J = []
    for c in range(4):
        gz, gs, gu = torch.autograd.grad(y[:, c].sum(), (z, s, u), retain_graph=True)
        J.append(torch.cat([gs[:, None], gu[:, None], gz], 1).numpy())
    return J


def test_quad_score_finds_a_relation_that_no_triple_has():
    from src.discovery.quad_search import quad_score
    rng = np.random.default_rng(0)
    P = 300
    z = rng.normal(0, [0.5, 0.3], size=(P, 2))
    s, u = rng.uniform(-1, 0.2, P), rng.uniform(0.2, 1, P)
    Sh = sqrtm_psd(np.diag([0.5**2, 0.3**2]))
    J = _quad_jac(z, s, u)
    q = quad_score(J, Sh)
    # d independent of (s, u): the triple's scatter of y3 is the population spread of 0.7 d
    expect = 0.7 * np.sqrt((0.05 * 0.5) ** 2 + (0.03 * 0.3) ** 2)
    assert np.allclose(triple_score(_quad_jac(z, s, u, du=0.0)[:3], Sh)["scatter"][:, 2], expect, rtol=1e-8)
    assert np.nanmedian(triple_score(J[:3], Sh)["scatter"][:, 2]) > 0.5 * expect   # not universal with du = 1 either
    assert np.nanmax(q["scatter"][:, 2]) < 1e-5 * expect                    # the quadruple is, exactly (floor 1e-6)
    assert np.nanmax(q["lam_ratio"]) < 1e-5                                 # the EOS moves stars along one normal
    assert np.nanmedian(q["resolv"][:, 2]) > 0.1
    # near miss: the covector (.., 1, -0.7) leaves 0.7 eps z1, and the optimum can only be tighter
    eps = 0.01
    qn = quad_score(_quad_jac(z, s, u, eps), Sh)
    assert np.all(qn["scatter"][:, 2] <= 0.7 * eps * 0.3 * (1 + 1e-9)) and np.nanmedian(qn["scatter"][:, 2]) > 1e-4
    # the closed form against a brute-force scan of the normal plane at one star
    Jn = np.stack(_quad_jac(z, s, u, eps), 1)[7]                            # (4, 2 + d)
    U = np.linalg.svd(Jn[:, :2], full_matrices=True)[0][:, 2:]
    D = U.T @ Jn[:, 2:] @ Sh
    best = np.inf
    for th in np.linspace(0, np.pi, 20001):
        a = np.array([np.cos(th), np.sin(th)])
        w = U @ a
        if abs(w[2]) > 1e-6:
            best = min(best, np.linalg.norm(a @ D) / abs(w[2]))
    assert qn["scatter"][7, 2] == pytest.approx(best, rel=1e-4)
    # non-finite stars stay NaN
    Jb = [j.copy() for j in J]
    Jb[1][3] = np.nan
    assert np.isnan(quad_score(Jb, Sh)["scatter"][3]).all() and np.isfinite(quad_score(Jb, Sh)["scatter"][4]).all()


def test_quad_search_latent_measure_compare(tmp_path):
    """End to end on toy frames with a PCA 'decoder': W/M(I_bar, chi) and Q_bar(I_bar, chi) are exact there, so
    quadruples that contain chi, I_bar and T/W or Q_bar are tight in the prediction and in the measurement."""
    import json
    from types import SimpleNamespace
    from src.data.frames import ChannelNormalizer, load_frames
    from src.discovery.quad_search import add_focus_gains, compare, latent, main as qmain, measure, report
    from src.discovery.representations import PCARep
    f = tmp_path / "q.h5"
    _write_family(f, 60, (0.0, 1.0), seed=4, qbar_noise=0.0)
    data = load_frames(f)
    norm = ChannelNormalizer.fit(data, "train")
    ids = list(data.eos_ids)
    ref = SimpleNamespace(data=data, channel_names=list(data.channel_names), mean=norm.mean, std=norm.std,
                          train_ids=[ids[i] for i in data.indices("train")], test_ids=[ids[i] for i in data.indices("test")])
    rep = PCARep(ref, 3)
    rep.label = "pca3"
    lat = latent(rep, str(f), u_min=0.45)
    assert len(lat["quads"]) == 4 * 126 and len(lat["triples"]) == 3 * 84 and len(lat["focus"]) == 3 * 3
    assert {"OmK", "eta", "lnCTOV"} == set(lat["extras"])
    mea = measure(str(f), u_min=0.45, deg=3, deg_triple=3, log=lambda s: None)
    assert len(mea["quads"]) == 4 * 126 and mea["focus"][0]["subset"][-1] == "OmK"
    c = compare(lat, mea)
    add_focus_gains(c, lat, mea)
    assert c["n_pairs"] > 50 and np.isfinite(c["spearman_all"])
    md = report([c], mea)
    assert "Which fourth member tightens chi(Ibar, TW)" in md and "latent rank" in md
    (tmp_path / "l").mkdir()
    (tmp_path / "l" / "latent.json").write_text(json.dumps(lat))
    (tmp_path / "m.json").write_text(json.dumps(mea))
    assert qmain(["compare", "--measured", str(tmp_path / "m.json"), "--latent", str(tmp_path / "l" / "latent.json"),
                  "--out", str(tmp_path / "c")]) == 0


def test_quad_search_with_the_circumferential_axis_ratio(tmp_path):
    """--names adds R_pc (channel Rp_circ_over_Re): an exact R_pc(C, Ibar, chi) is resolved by the latent step and
    recovered by the fits; the default enumeration does not change when the frames carry the channel."""
    import json
    import h5py
    from types import SimpleNamespace
    from src.data.frames import ChannelNormalizer, load_frames
    from src.discovery.quad_search import QUAD_NAMES, latent, main as qmain, usable
    from src.discovery.representations import PCARep
    f = tmp_path / "r.h5"
    _write_family(f, 60, (0.0, 1.0), seed=5, qbar_noise=0.0)
    with h5py.File(f, "r+") as h:
        n = list(h.attrs["channel_names"])
        F = h["frames"][()].astype(float)
        ch = lambda c: F[:, n.index(c)]                                              # noqa: E731
        ctov = np.broadcast_to(h["eos_features"][:, 0][:, None, None], ch("chi").shape)
        C, ibar, chi = ctov * ch("M_over_MTOV") / ch("R_e_over_RTOV"), ch("I_bar"), ch("chi")
        with np.errstate(invalid="ignore"):
            rpc = np.exp(-0.9 * chi ** 2 * (1 + 0.3 * np.log(C / 0.2) + 0.2 * np.log(ibar / 10)))
        rpc = np.where(chi > 0, rpc, 1.0)
        del h["frames"]
        h["frames"] = np.concatenate([F, rpc[:, None], ctov[:, None]], 1).astype(np.float32)
        h.attrs["channel_names"] = n + ["Rp_circ_over_Re", "C_TOV"]
    d = load_frames(f)
    assert "Rpc" not in usable(QUAD_NAMES, d.channel_names) and usable(("Rpc",), d.channel_names) == ["Rpc"]
    assert exponents("Rpc", d.channel_names) == ([0.0] * (len(d.channel_names) - 2) + [1.0, 0.0], 0.0)
    norm = ChannelNormalizer.fit(d, "train")
    ids = list(d.eos_ids)
    ref = SimpleNamespace(data=d, channel_names=list(d.channel_names), mean=norm.mean, std=norm.std,
                          train_ids=[ids[i] for i in d.indices("train")], test_ids=[ids[i] for i in d.indices("test")])
    rep = PCARep(ref, 3)
    rep.label = "pca3"
    names = ("chi", "Ibar", "C", "Rpc")
    lat = latent(rep, str(f), u_min=0.45, names=names)
    assert lat["ctov"] == "decoder channel" and len(lat["quads"]) == 4 and lat["floor"]["Rpc"] < 0.02
    q = {r["dep"]: r["scatter"] for r in lat["quads"]}
    assert q["Rpc"] is not None and q["Rpc"] < 0.01
    assert qmain(["measure", "--frames", str(f), "--names", *names, "--deg", "5", "--deg-triple", "5",
                  "--out", str(tmp_path / "m")]) == 0
    mea = json.loads((tmp_path / "m" / "measured.json").read_text())
    assert mea["names"] == list(names) and len(mea["quads"]) == 4
    m = {r["dep"]: r["robust"] for r in mea["quads"]}
    assert m["Rpc"] < 1e-4


def test_decoder_check_flags_a_decoder_with_too_steep_z_derivatives(tmp_path):
    """The spread over the EOSs of a good representation matches the RNS stars' node by node; one whose z-derivatives
    are 30 % too steep, with the same values, is flagged although its reconstruction error is the same."""
    from types import SimpleNamespace
    from src.data.frames import ChannelNormalizer, load_frames
    from src.discovery.decoder_check import check, flag, off_rns, report
    from src.discovery.representations import PCARep
    f = tmp_path / "d.h5"
    _write_family(f, 300, (0.0, 1.0), seed=6, qbar_noise=0.0)
    d = load_frames(f)
    norm = ChannelNormalizer.fit(d, "train")
    ids = list(d.eos_ids)
    ref = SimpleNamespace(data=d, channel_names=list(d.channel_names), mean=norm.mean, std=norm.std,
                          train_ids=[ids[i] for i in d.indices("train")], test_ids=[ids[i] for i in d.indices("test")])
    reps = []
    for i in range(4):
        r = PCARep(ref, 3)
        r.label = f"r{i}"
        reps.append(r)
    good = reps[3].log_jacobians

    def steep(k, ix, iu):
        v, J = good(k, ix, iu)
        J = J.copy()
        J[:, :, 2:] *= 1.3
        return v, J
    reps[3].log_jacobians = steep
    res = [check(r, str(f), ("chi", "Ibar", "TW")) for r in reps]
    for n in ("chi", "Ibar", "TW"):
        assert abs(res[0]["names"][n]["ratio"] - 1) < 0.08, (n, res[0]["names"][n])
        assert res[3]["names"][n]["err_robust"] == res[0]["names"][n]["err_robust"]
    assert {b[0] for b in flag(res)} == {"r3"} and flag(res[:3]) == []
    assert "r3 chi" in report(res, str(f))
    # two of three too steep: the comparison between decoders points at the good one, the one with RNS does not
    most = [res[0], res[3], {**res[3], "run": "r4"}]
    assert {b[0] for b in flag(most)} == {"r0"}
    assert {b[0] for b in off_rns(most)} == {"r3", "r4"} and off_rns(res[:3]) == []


def test_network_free_analyses_run_without_pytorch(tmp_path):
    """The fits on the RNS frames must run where PyTorch is not installed (the rns-qur environment on iboga):
    with `import torch` failing, quad_scan, resolution_check, closed_form_quad and quad_search's measure and
    compare steps still import and quad_scan runs on frames."""
    import subprocess
    import sys
    f = tmp_path / "q.h5"
    _write_family(f, 60, (0.0, 1.0), seed=4, qbar_noise=0.0)
    code = (
        "import sys; sys.modules['torch'] = None\n"
        "import src.discovery.quad_scan as qs, src.discovery.resolution_check, src.discovery.closed_form_quad\n"
        "import src.discovery.quad_search as q, src.discovery.closed_forms, src.discovery.baseline\n"
        f"assert qs.main(['--frames', r'{f}', '--deg', '3', '--rel', 'chi:Ibar,TW,Qbar', '--out', r'{tmp_path / 'o'}']) == 0\n"
        f"m = q.measure(r'{f}', deg=2, deg_triple=2, names=('chi', 'Ibar', 'TW', 'Qbar'), extras=(), log=lambda s: None)\n"
        "assert len(m['quads']) == 4 and 'torch' not in [k for k, v in sys.modules.items() if v is not None]\n"
        "print('ok')\n")
    from pathlib import Path
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=str(Path(__file__).resolve().parents[1]))
    assert r.returncode == 0 and r.stdout.strip().endswith("ok"), r.stderr[-2000:]


def test_transfer_of_any_relation_is_scored_inside_the_fitted_range(tmp_path):
    """inside_range keeps test rows in occupied cells of the training region; quad_scan --rel --transfer scores a
    fit of one family on another there, and resolution_check takes --rel."""
    import json
    from src.discovery.quad_scan import inside_range, main as quad_main
    from src.discovery.resolution_check import main as res_main
    rng = np.random.default_rng(0)
    Xtr = rng.uniform(0, 1, (20000, 2))
    Xte = np.array([[0.5, 0.5], [1.2, 0.5], [0.5, -0.1], [0.99, 0.01]])
    assert inside_range(Xtr, Xte).tolist() == [True, False, False, True]
    hole = Xtr[~((Xtr[:, 0] > 0.4) & (Xtr[:, 0] < 0.6) & (Xtr[:, 1] > 0.4) & (Xtr[:, 1] < 0.6))]
    assert inside_range(hole, Xte).tolist() == [False, False, False, True]         # an empty region inside the range
    # two toy families with the same exact relations: ids E1_k and E2_k in one file
    import h5py
    fa, fb, f = tmp_path / "a.h5", tmp_path / "b.h5", tmp_path / "ab.h5"
    _write_family(fa, 60, (0.0, 1.0), seed=1, qbar_noise=0.0)
    _write_family(fb, 60, (0.3, 1.3), seed=2, qbar_noise=0.0)
    with h5py.File(fa, "r") as a, h5py.File(fb, "r") as b, h5py.File(f, "w") as g:
        g.attrs["channel_names"] = list(a.attrs["channel_names"])
        for k in ("frames", "valid_mask", "stable_mask", "eos_ids", "split", "eos_features"):
            g[k] = np.concatenate([a[k][()], b[k][()]])
        g["x"], g["u"] = a["x"][()], a["u"][()]
        g["eos_features"].attrs["feature_names"] = list(a["eos_features"].attrs["feature_names"])
    assert quad_main(["--frames", str(f), "--deg", "3", "--rel", "TW:chi,Ibar,M0_M", "--transfer", "E1:E2", "ALL:E2",
                      "--out", str(tmp_path / "o")]) == 0
    rows = [r for r in json.loads((tmp_path / "o" / "quad_scan.json").read_text())["rows"] if r]
    tr = [r for r in rows if r["fit_family"] == "E1" and r["eval_family"] == "E2"]
    assert len(tr) == 1 and 0 <= tr[0]["inside"]["frac"] <= 1 and tr[0]["robust"] < 1e-3   # few toy stars per cell
    assert any(r["fit_family"] is None and r["eval_family"] == "E2" for r in rows)
    assert "inside the fitted range" in (tmp_path / "o" / "quad_scan.md").read_text()
    _variant_of(fa, tmp_path / "v.h5", "E1_")
    assert res_main(["--frames", str(fa), "--variant", f"same={tmp_path / 'v.h5'}:E1_", "--rel", "TW:chi,Ibar@3",
                     "--out", str(tmp_path / "r")]) == 0
    rr = json.loads((tmp_path / "r" / "resolution_check.json").read_text())["variants"]["same"]
    assert len(rr) == 1 and rr[0]["deg"] == 3 and rr[0]["delta"]["max"] < 1e-6


def test_resolution_check_takes_the_circumferential_axis_ratio(tmp_path):
    """Frames with Rp_circ_over_Re (schema 4): resolution_check scores relations of Rpc, with sigma as an input;
    an identical rerun gives Delta = 0, and Rpc 0.1 % higher in one EOS only shows up as an EOS-dependent change."""
    import json
    import h5py
    from src.discovery.resolution_check import main as res_main
    fa = tmp_path / "a.h5"
    _write_family(fa, 60, (0.0, 1.0), seed=3)
    with h5py.File(fa, "r+") as h:
        names = list(h.attrs["channel_names"])
        F = h["frames"][()]
        rp = F[:, names.index("Rp_over_Re")].astype(float)
        rpc = 1 - 0.8 * (1 - rp)                                        # a smooth function of the shape
        del h["frames"]
        h["frames"] = np.concatenate([F, rpc[:, None].astype(np.float32)], axis=1)
        h.attrs["channel_names"] = names + ["Rp_circ_over_Re"]
    _variant_of(fa, tmp_path / "same.h5", "E3_")
    _variant_of(fa, tmp_path / "bump.h5", "E3_")
    with h5py.File(tmp_path / "bump.h5", "r+") as g:
        F = g["frames"][()]
        F[0, -1] *= 1.001
        g["frames"][...] = F
    rel = ["--rel", "Rpc:C,sigma,chi@3", "--rel", "Rpc:Rp_Re@3"]
    assert res_main(["--frames", str(fa), "--variant", f"same={tmp_path / 'same.h5'}:E3_",
                     "--variant", f"bump={tmp_path / 'bump.h5'}:E3_", *rel, "--out", str(tmp_path / "r")]) == 0
    res = json.loads((tmp_path / "r" / "resolution_check.json").read_text())
    same, bump = res["variants"]["same"], res["variants"]["bump"]
    assert len(same) == 2 and all(r["delta"]["max"] < 1e-6 for r in same)
    assert all(1e-4 < r["delta"]["max"] < 2e-3 for r in bump)
    assert "Rpc" in res["channels"]["bump"]


def test_resolution_check_refit_absorbs_a_change_that_is_a_function_of_the_inputs(tmp_path):
    """W/M scaled by (1 + 2e-3 ln Ibar) in every EOS: the fixed production fit sees an EOS-dependent change (stars at
    one node have different Ibar), a refit does not. W/M 0.1 % higher in every other EOS: both see it."""
    import h5py
    from src.discovery.resolution_check import run
    fa = tmp_path / "a.h5"
    _write_family(fa, 60, (0.0, 1.0), seed=5)
    for name, fn in (("smooth", lambda F, names, k: F[names.index("I_bar")]),
                     ("bump", lambda F, names, k: None)):
        _variant_of(fa, tmp_path / f"{name}.h5", "E5_")
        with h5py.File(tmp_path / f"{name}.h5", "r+") as g:
            names = list(g.attrs["channel_names"])
            F = g["frames"][()].astype(np.float64)
            for k in range(len(F)):
                ib = F[k, names.index("I_bar")]
                s = (1 + 2e-3 * np.log(ib)) if name == "smooth" else (1 + 1e-3 * (k % 2))
                F[k, names.index("T_W")] /= s                    # T/W = chi^2 / (2 Ibar W/M): W/M times s
            g["frames"][...] = F.astype(np.float32)
    rel = [("WM", ("Ibar", "chi"), 3)]
    res = run(str(fa), [("smooth", [(str(tmp_path / "smooth.h5"), "E5_")]), ("bump", [(str(tmp_path / "bump.h5"), "E5_")])],
              u_min=0.45, relations=rel)
    fixed = {v: res["variants"][v][0] for v in ("smooth", "bump")}
    re = {v: res["refit"][v][0] for v in ("smooth", "bump")}
    assert fixed["smooth"]["delta_eos"]["robust"] > 1e-4
    assert re["smooth"]["delta_out_of_fold"]["robust"] < 0.05 * fixed["smooth"]["delta_eos"]["robust"]
    assert re["bump"]["n_scored"] > 0 and re["bump"]["delta_out_of_fold"]["p99"] > 5e-4
    assert re["smooth"]["out_of_fold"]["var"]["robust"] < 2 * re["smooth"]["out_of_fold"]["prod"]["robust"] + 1e-6
    assert abs(re["smooth"]["in_sample_difference"]["value"]) < 1e-6
    assert re["bump"]["in_sample_difference"]["value"] > 1e-4 > re["bump"]["in_sample_difference"]["boot_std"]


def test_resolution_check_refit_by_spin_band(tmp_path):
    """W/M 0.1 % higher in every other EOS, only at u >= 0.7: the refit's spin bands put the change there."""
    import h5py
    from src.discovery.resolution_check import report, run
    fa = tmp_path / "a.h5"
    _write_family(fa, 60, (0.0, 1.0), seed=5)
    _variant_of(fa, tmp_path / "hi.h5", "E5_")
    with h5py.File(tmp_path / "hi.h5", "r+") as g:
        names = list(g.attrs["channel_names"])
        F = g["frames"][()].astype(np.float64)
        hi = np.asarray(g["u"][()]) >= 0.7
        for k in range(len(F)):
            F[k, names.index("T_W"), :, hi] /= 1 + 1e-3 * (k % 2)
        g["frames"][...] = F.astype(np.float32)
    res = run(str(fa), [("hi", [(str(tmp_path / "hi.h5"), "E5_")])], u_min=0.45, relations=[("WM", ("Ibar", "chi"), 3)])
    b = res["refit"]["hi"][0]["by_u"]
    lo_d, hi_d = (abs(b[k]["in_sample_difference"]["value"]) for k in ("0.0-0.7", "0.7-1.0"))
    assert hi_d > 1e-4 and lo_d < 0.3 * hi_d
    assert b["0.0-0.7"]["n_stars"] > 0 and b["0.7-1.0"]["n_stars"] > 0
    assert "By spin" in report(res)


def test_resolution_check_smooth_correction_keeps_the_population_fit(tmp_path):
    """W/M scaled by (1 + 2e-3 ln Ibar), a function of the inputs: removing a degree-1 fit to Delta leaves nothing.
    W/M 0.1 % higher in every other EOS: no smooth function of the inputs removes it, at any degree."""
    import h5py
    from src.discovery.resolution_check import report, run
    fa = tmp_path / "a.h5"
    _write_family(fa, 60, (0.0, 1.0), seed=5)
    for name in ("smooth", "bump"):
        _variant_of(fa, tmp_path / f"{name}.h5", "E5_")
        with h5py.File(tmp_path / f"{name}.h5", "r+") as g:
            names = list(g.attrs["channel_names"])
            F = g["frames"][()].astype(np.float64)
            for k in range(len(F)):
                ib = F[k, names.index("I_bar")]
                F[k, names.index("T_W")] /= (1 + 2e-3 * np.log(ib)) if name == "smooth" else (1 + 1e-3 * (k % 2))
            g["frames"][...] = F.astype(np.float32)
    res = run(str(fa), [("smooth", [(str(tmp_path / "smooth.h5"), "E5_")]), ("bump", [(str(tmp_path / "bump.h5"), "E5_")])],
              u_min=0.45, relations=[("WM", ("Ibar", "chi"), 3)])
    sm, bu = (res["smooth"][v][0]["by_degree"] for v in ("smooth", "bump"))
    fixed = res["variants"]["smooth"][0]["delta_eos"]["robust"]
    assert sorted(sm, key=int) == ["0", "1", "2", "3"]
    assert sm["0"]["delta_robust"] > 0.5 * fixed and sm["1"]["delta_robust"] < 0.05 * fixed
    assert abs(sm["1"]["all"]["difference"]["value"]) < 0.05 * fixed
    assert min(q["delta_robust"] for q in bu.values()) > 3e-4
    assert "smooth part of Δ removed" in report(res)


def test_ctov_channel_makes_compactness_a_decoder_output(tmp_path):
    """With C_TOV as a frame channel, C and sigma are monomials of channels (no head), the data values are
    unchanged, and the latent step takes C_TOV and its Jacobian from the representation itself."""
    import importlib.util
    from pathlib import Path
    from types import SimpleNamespace
    from src.data.frames import ChannelNormalizer, load_frames
    from src.discovery.quad_search import data_logs, latent
    from src.discovery.representations import PCARep
    spec = importlib.util.spec_from_file_location("add_ctov", Path(__file__).resolve().parents[1] / "scripts" / "add_ctov_channel.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    f, g = tmp_path / "q.h5", tmp_path / "q_ctov.h5"
    _write_family(f, 60, (0.0, 1.0), seed=4, qbar_noise=0.0)
    mod.add_ctov_channel(str(f), str(g))
    with pytest.raises(ValueError):
        mod.add_ctov_channel(str(g), str(tmp_path / "again.h5"))
    d0, d1 = load_frames(f), load_frames(g)
    assert d1.channel_names == d0.channel_names + ["C_TOV"] and d1.frames.shape[1] == d0.frames.shape[1] + 1
    assert np.allclose(d1.frames[:, -1, 3, 4], d1.eos_features[:, d1.feature_names.index("C_TOV")])
    a0, b0 = exponents("C", d0.channel_names)
    a1, b1 = exponents("C", d1.channel_names)
    assert b0 == 1 and b1 == 0 and a1[-1] == 1 and a1[:-1] == a0
    assert exponents("sigma", d1.channel_names)[0][-1] == -3 and exponents("sigma", d1.channel_names)[1] == 0
    lc = np.log(d0.eos_features[:, d0.feature_names.index("C_TOV")].astype(float))
    c0 = data_logs(d0.frames, d0.channel_names, lc, ["C", "lnCTOV"])
    c1 = data_logs(d1.frames, d1.channel_names, lc, ["C", "lnCTOV"])
    ok = np.isfinite(c0["C"])
    assert np.allclose(c0["C"][ok], c1["C"][ok], atol=1e-6) and np.array_equal(ok, np.isfinite(c1["C"]))
    norm = ChannelNormalizer.fit(d1, "train")
    ids = list(d1.eos_ids)
    ref = SimpleNamespace(data=d1, channel_names=list(d1.channel_names), mean=norm.mean, std=norm.std,
                          train_ids=[ids[i] for i in d1.indices("train")], test_ids=[ids[i] for i in d1.indices("test")])
    rep = PCARep(ref, 3)
    rep.label = "pca3"
    lat = latent(rep, str(g), u_min=0.45, names=("chi", "Ibar", "TW", "C"), extras=("lnCTOV",))
    assert lat["ctov"] == "decoder channel" and lat["floor"]["C"] < 0.02 and lat["floor"]["lnCTOV"] < 0.02
    assert len(lat["quads"]) == 4 and len(lat["focus"]) == 1 and lat["focus"][0]["subset"][-1] == "lnCTOV"
    lat0 = latent(PCARep(SimpleNamespace(**{**ref.__dict__, "data": d0, "channel_names": list(d0.channel_names),
                                            "mean": norm.mean[:-1], "std": norm.std[:-1]}), 3), str(f), u_min=0.45,
                  names=("chi", "Ibar", "TW", "C"), extras=("lnCTOV",))
    assert lat0["ctov"] == "head on the codes"


def test_shape_relations_published_forms_and_flattening_measures(tmp_path):
    """shape_relations: an axis ratio that is an exact function of (C, Ibar, T/W) is found with them and not with
    (C, sigma); the coordinate radii come from per-EOS tables through the aux file, and an exact form of Gao, Shao &
    Steinhoff in them is recovered; errors relative to the flattening and of the ratio an eccentricity implies."""
    import json
    import h5py
    import pandas as pd
    from src.discovery.shape_relations import main as shape_main, measures
    f, run = tmp_path / "f.h5", tmp_path / "run"
    run.mkdir()
    _write_family(f, 60, (0.0, 1.0), seed=1, qbar_noise=0.0)
    with h5py.File(f, "r+") as h:
        n = list(h.attrs["channel_names"])
        F = h["frames"][()].astype(float)
        ch = lambda c: F[:, n.index(c)]                                              # noqa: E731
        C = h["eos_features"][:, 0][:, None, None] * ch("M_over_MTOV") / ch("R_e_over_RTOV")
        chi, ibar, tw = ch("chi"), ch("I_bar"), ch("T_W")
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.exp(-0.2 + 0.1 * np.log(tw) + 0.05 * np.log(C) + 0.02 * np.log(ibar) * np.log(tw))
            g = 0.9 + 0.3 * chi - 0.05 * np.log(ibar) + 0.02 * chi * np.log(ibar)    # e_i / (r_e Omega), exact
            e = g * chi / (ibar * C / 0.85)                                          # r_e / R_e = 0.85
        F[:, n.index("Rp_over_Re")] = np.where(tw > 0, ratio, 1.0)
        h["frames"][...] = F.astype(np.float32)
        ids = [s.decode() for s in h["eos_ids"][()]]
        nx, nu = F.shape[2:]
        ix, ju = [a.ravel() for a in np.meshgrid(np.arange(nx), np.arange(nu), indexing="ij")]
        for k, eid in enumerate(ids):
            pd.DataFrame({"i_x": ix, "j_u": ju, "r_ratio": (1 / np.sqrt(1 + e[k] ** 2)).ravel(), "r_e": 8.5, "R_e": 10.0,
                          "chi": chi[k].ravel()}).to_parquet(run / f"{eid[3:]}.parquet")   # ids E1_k: tag E1
    aux = tmp_path / "aux.h5"
    assert shape_main(["aux", "--frames", str(f), "--run", f"E1={run}", "--out", str(aux)]) == 0
    with h5py.File(aux, "r") as h:
        assert h.attrs["n_missing"] == 0 and h.attrs["max_abs_chi_difference"] < 1e-6
    assert shape_main(["fit", "--frames", str(f), "--aux", str(aux), "--deg", "3", "--deg2", "4", "--deg4", "3",
                       "--out", str(tmp_path / "o")]) == 0
    rows = json.loads((tmp_path / "o" / "shape_relations.json").read_text())["rows"]
    get = lambda dep, ins, model, where=None: next(r for r in rows if r["dep"] == dep and r["inputs"] == list(ins)   # noqa: E731
                                                   and r["model"] == model and r["where"] == where)
    cand, two = get("Rp_Re", ("C", "Ibar", "TW"), "degree 3"), get("Rp_Re", ("C", "sigma"), "degree 4")
    assert cand["robust"] < 1e-5 and two["robust"] > 20 * cand["robust"] and "flat_max" in cand
    assert get("Rp_Re", ("C", "sigma"), "PVLS25")["n_coef"] == 15
    assert get("Rp_Re", ("C", "Ibar", "chi", "WM"), "degree 3")["n_coef"] == 35
    gss = get("g", ("chi", "Ibar"), "GSS23")
    assert gss["n_coef"] == 16 and gss["max"] < 1e-5 and gss["ratio_max"] < 1e-5      # the exact form, float32 frames
    assert get("g", ("chi", "Ibar"), "GSS23", ["chi", 0.2, 0.6])["range"]["chi"][1] <= 0.6
    assert "implied ratio" in (tmp_path / "o" / "shape_relations.md").read_text()
    assert shape_main(["fit", "--frames", str(f), "--c-min", "0.09", "--deg", "3", "--deg2", "4", "--deg4", "3",
                       "--out", str(tmp_path / "c")]) == 0                             # a compactness cut on every fit
    cut = json.loads((tmp_path / "c" / "shape_relations.json").read_text())["rows"]
    assert all(r["range"]["C"][0] >= 0.09 for r in cut if "C" in r["range"]) and cut[0]["n_test"] < two["n_test"]
    assert "C ≥ 0.09" in (tmp_path / "c" / "shape_relations.md").read_text().splitlines()[0]
    # one fit for every family scored on E1, and the same relation in the resolution check, with coordinate radii
    assert shape_main(["transfer", "--frames", str(f), "--aux", str(aux), "--rel", "rr:Ci,Ibar,chi@4",
                       "--rel", "Rp_Re:C,Ibar,chi,WM@3", "--pair", "ALL:E1", "--out", str(tmp_path / "t")]) == 0
    tr = [r for r in json.loads((tmp_path / "t" / "transfer.json").read_text())["rows"] if r]
    assert len(tr) == 4 and {tuple(r["inputs"]) for r in tr} == {("Ci", "Ibar", "chi"), ("C", "Ibar", "chi", "WM")}
    assert all(r["eval_family"] == "E1" and "inside" in r for r in tr)
    from src.discovery.resolution_check import main as res_main
    v, auxv = tmp_path / "v.h5", tmp_path / "auxv.h5"
    _variant_of(f, v, "E1_")
    assert shape_main(["aux", "--frames", str(v), "--run", str(run), "--out", str(auxv)]) == 0     # bare ids
    assert res_main(["--frames", str(f), "--variant", f"same={v}:E1_", "--aux", f"{f}={aux}", "--aux", f"{v}={auxv}",
                     "--rel", "rr:C,Ibar,chi@3", "--rel", "Rp_Re:C,Ibar,chi,WM@3", "--out", str(tmp_path / "r")]) == 0
    rr = json.loads((tmp_path / "r" / "resolution_check.json").read_text())
    assert [r["dep"] for r in rr["variants"]["same"]] == ["rr", "Rp_Re"] and "rr" in rr["channels"]["same"]
    assert all(r["delta"]["max"] < 1e-6 for r in rr["variants"]["same"])
    m = measures("Rp_Re", np.full(200, 0.8), np.full(200, 0.808))
    assert abs(m["max"] - 0.01) < 1e-12 and abs(m["flat_max"] - 0.04) < 1e-12
    m = measures("g", np.ones(200), np.full(200, 1.01), rr_true=np.full(200, 0.8))    # d ln r = -e^2/(1+e^2) d ln e
    assert abs(m["ratio_max"] - 0.0036) < 1e-4 and abs(m["flat_max"] - 0.0144) < 4e-4


def test_shape_closed_forms_recover_an_exact_flattening_form(tmp_path):
    """shape_closed_forms: 1 - ratio = t (a + b C + c L t) exactly is recovered by the degree-2 flattening form and by
    a 3-term selection, with its coefficients; the static limit is built in."""
    import json
    import h5py
    from src.discovery.shape_closed_forms import main as cf_main
    f = tmp_path / "f.h5"
    _write_family(f, 60, (0.0, 1.0), seed=1, qbar_noise=0.0)
    with h5py.File(f, "r+") as h:
        n = list(h.attrs["channel_names"])
        F = h["frames"][()].astype(float)
        C = h["eos_features"][:, 0][:, None, None] * F[:, n.index("M_over_MTOV")] / F[:, n.index("R_e_over_RTOV")]
        tw, ibar = F[:, n.index("T_W")], F[:, n.index("I_bar")]
        with np.errstate(invalid="ignore"):
            flat = tw * (1.5 - 2.0 * C + 0.3 * np.log(ibar / 10.0) * tw)
        F[:, n.index("Rp_over_Re")] = np.where(tw > 0, 1 - flat, 1.0)
        h["frames"][...] = F.astype(np.float32)
    assert cf_main(["--frames", str(f), "--deg", "3", "--k", "3", "--out", str(tmp_path / "o")]) == 0
    res = json.loads((tmp_path / "o" / "shape_closed_forms.json").read_text())["forms"]
    assert set(res) == {"proper_TW", "proper_4"}                                   # no aux: no coordinate ratio
    fits = {(r["kind"], r["tag"]): r for r in res["proper_TW"]["fits"]}
    d2, s3 = fits[("flat", "degree 2")], fits[("flat", "select 3")]
    assert d2["max"] < 1e-5 and s3["max"] < 1e-5 and fits[("log", "degree 2")]["robust"] > 100 * d2["robust"]
    got = dict(zip(s3["terms"], s3["coef"]))
    from src.discovery.shape_closed_forms import maclaurin_flattening
    e = 0.6                                                                        # the spheroid's own relations
    tm = 1.5 / e ** 2 * (1 - e * 0.8 / np.arcsin(e)) - 1
    sm = 0.75 * (2 * 0.8 * (3 - 2 * e ** 2) * np.arcsin(e) / e ** 3 - 6 * 0.64 / e ** 2) / 0.8
    assert abs(maclaurin_flattening(np.array([tm]), "t")[0] - 0.2) < 1e-6
    assert abs(maclaurin_flattening(np.array([sm]), "sigma")[0] - 0.2) < 1e-6
    assert abs(maclaurin_flattening(np.array([1e-3]), "t")[0] / (15 / 4 * 1e-3) - 1) < 0.02     # 1 - c/a -> (15/4) T/W
    assert cf_main(["--frames", str(f), "--deg", "3", "--k", "4", "--kinds", "cen", "mac", "--out", str(tmp_path / "m")]) == 0
    kinds = {r["kind"] for r in json.loads((tmp_path / "m" / "shape_closed_forms.json").read_text())["forms"]["proper_TW"]["fits"]}
    assert kinds == {"cen", "mac"}
    assert set(got) == {"1", "C", "L t"} and abs(got["1"] - 1.5) < 1e-3 and abs(got["C"] + 2.0) < 1e-2 and abs(got["L t"] - 0.3) < 1e-2


def test_circumferential_axis_ratio_and_published_shape_functions(tmp_path):
    """The circumferential-type ratio is read from the frames channel Rp_circ_over_Re; the published shape
    functions are scored with their own coefficients, and a channel equal to Papigkiotis et al.'s Eq. (25)
    is reproduced exactly; the transcribed coefficients give R_p = R_e without rotation (their check)."""
    import json
    import h5py
    from src.discovery.shape_relations import main as shape_main, published_circ
    C = np.linspace(0.0876, 0.3095, 50)
    r0 = published_circ(C, np.zeros_like(C))
    assert np.abs(r0["PVLS25 Eq. (25)"] - 1).max() < 3e-3 and np.abs(r0["AlGendy & Morsink 2014"] - 1).max() == 0
    s = np.full_like(C, 0.05)
    r = published_circ(C, s)
    assert np.abs(r["PVLS25 Eq. (25)"] - r["AlGendy & Morsink 2014"]).max() < 2e-3          # two fits, slow rotation
    assert np.abs(r["PVLS25 Eq. (26), from e"] - r["PVLS25 Eq. (25)"]).max() < 3e-3
    f = tmp_path / "f.h5"
    _write_family(f, 60, (0.0, 1.0), seed=1, qbar_noise=0.0)
    with h5py.File(f, "r+") as h:
        n = list(h.attrs["channel_names"])
        F = h["frames"][()].astype(float)
        ch = lambda c: F[:, n.index(c)]                                              # noqa: E731
        Cs = h["eos_features"][:, 0][:, None, None] * ch("M_over_MTOV") / ch("R_e_over_RTOV")
        with np.errstate(invalid="ignore", divide="ignore"):
            sig = np.where(ch("I_bar") > 0, ch("chi") ** 2 / (ch("I_bar") ** 2 * Cs ** 3), 0.0)
        rpc = np.where(ch("chi") > 0, published_circ(Cs, sig)["PVLS25 Eq. (25)"], 1.0)
        G = np.concatenate([F, rpc[:, None]], 1).astype(np.float32)
        del h["frames"]
        h["frames"] = G
        h.attrs["channel_names"] = n + ["Rp_circ_over_Re"]
    assert shape_main(["fit", "--frames", str(f), "--deg", "3", "--deg2", "4", "--deg4", "3", "--out", str(tmp_path / "o")]) == 0
    res = json.loads((tmp_path / "o" / "shape_relations.json").read_text())
    pub = {(p["form"], p["region"]): p for p in res["published"]}
    assert ("PVLS25 Eq. (25)", "all stars") in pub and pub[("PVLS25 Eq. (25)", "all stars")]["max"] < 1e-6
    assert all(p["region"] in ("sigma <= 0.1", "all stars") for p in pub.values() if p["form"].startswith("AlGendy"))
    rows = [x for x in res["rows"] if x["dep"] == "Rpc"]
    assert {tuple(x["inputs"]) for x in rows} >= {("C", "sigma"), ("C", "Ibar", "chi"), ("C", "Ibar", "TW")}
    assert "flat_robust" in rows[0] and "Published shape functions" in (tmp_path / "o" / "shape_relations.md").read_text()


def test_engine_hierarchy_finds_one_eos_number_and_drops_identities(tmp_path):
    """engine: a relation with one EOS-dependent term is universal at m = 1 (not at m = 0), its EOS number is the
    generating parameter, and it is measured from the other half of a test EOS's stars; exact identities and
    subsets exact given C_TOV are classified; the end-to-end run finds the toy frames' exact chi(Ibar, T/W)."""
    import json
    from src.discovery.engine import Hierarchy, classify, halves, main as engine_main, measured_residuals
    rng = np.random.default_rng(0)
    n_eos, per = 80, 120
    a = rng.uniform(0, 1, n_eos)
    g = np.repeat(np.arange(n_eos), per)
    X = rng.uniform(0, 1, (n_eos * per, 2))
    F0 = 0.3 * X[:, 0] - 0.2 * X[:, 1] ** 2 + 0.1 * X[:, 0] * X[:, 1]
    F1 = 0.01 * (1 + X[:, 0] ** 2 - 0.5 * X[:, 1])
    y = F0 + a[g] * F1
    H0 = Hierarchy(6, 3, 0).fit(X, y, g, n_eos)
    H1 = Hierarchy(6, 3, 1).fit(X, y, g, n_eos)
    r0 = y - H0.base(X)
    r1 = y - H1.predict(X, H1.zeta[g])
    assert np.std(r0) > 1e-3 and np.std(r1) < 1e-7
    assert abs(np.corrcoef(H1.zeta[:, 0], a)[0, 1]) > 0.9999
    ix, iu = rng.integers(0, 64, len(y)), rng.integers(0, 32, len(y))
    rm = measured_residuals(H1, X, y, g, halves(ix, iu))                 # the EOS number from the other half
    assert np.nanmax(np.abs(rm)) < 1e-6
    names = ["M_over_MTOV", "R_e_over_RTOV", "Rp_over_Re", "chi", "eta", "I_bar", "Omega_over_OmegaK", "T_W", "M0_over_M"]
    assert classify(("chi", "Ibar", "MOmega"), names) == "exact"
    assert classify(("M", "R", "C"), names) == "exact_given_ctov"
    assert classify(("chi", "Ibar", "TW"), names) == "relation"
    f = tmp_path / "f.h5"
    _write_family(f, 120, (0.0, 1.0), seed=1)
    assert engine_main(["--frames", str(f), "--sizes", "3", "--names", "chi", "Ibar", "TW", "M0_M", "--m-max", "1",
                        "--workers", "1", "--u-min", "0.2", "--out", str(tmp_path / "o")]) == 0
    res = json.loads((tmp_path / "o" / "engine.json").read_text())
    rels = {(r["dep"], tuple(r["inputs"])): r for r in res["relations"] if r}
    exact = rels[("chi", ("Ibar", "TW"))]
    assert exact["levels"][0]["test"]["robust"] < 1e-4                  # W/M(Ibar, chi) is exact in the toy
    m0 = rels[("M0_M", ("chi", "Ibar"))]                                 # M0/M carries the EOS parameter a
    assert m0["levels"][1]["measured"]["robust"] < 0.2 * m0["levels"][0]["test"]["robust"]
    assert "zeta_features" in m0["levels"][1] and "How many relations" in (tmp_path / "o" / "engine.md").read_text()
    n = len((tmp_path / "o" / "relations.jsonl").read_text().splitlines())
    assert engine_main(["--frames", str(f), "--sizes", "3", "--names", "chi", "Ibar", "TW", "M0_M", "--m-max", "1",
                        "--workers", "1", "--u-min", "0.2", "--out", str(tmp_path / "o")]) == 0     # resumes: nothing redone
    assert len((tmp_path / "o" / "relations.jsonl").read_text().splitlines()) == n
    assert engine_main(["--report", str(tmp_path / "o"), str(tmp_path / "o"), "--out", str(tmp_path / "r")]) == 0
    assert engine_main(["--frames", str(f), "--sizes", "3", "--names", "chi", "Ibar", "TW", "M0_M", "--m-max", "0",
                        "--inputs", "chi", "Ibar", "--workers", "1", "--u-min", "0.2", "--out", str(tmp_path / "m")]) == 0
    rm = [json.loads(x) for x in (tmp_path / "m" / "relations.jsonl").read_text().splitlines()]
    assert sorted(r["dep"] for r in rm) == ["M0_M", "TW"] and all(sorted(r["inputs"]) == ["Ibar", "chi"] for r in rm)
    assert (tmp_path / "r" / "engine.md").exists()


def test_formulas_fit_a_family_qur_and_tag_the_families(tmp_path):
    """formulas: a relation exact in one toy family gets a short explicit formula there; in a second family whose
    W/M is shifted by 1 % it is tagged with the first family only and the offset (0.5 % in chi) is reported."""
    import json
    import h5py
    from src.discovery.formulas import main as formulas_main, select
    fa, fb, f = tmp_path / "a.h5", tmp_path / "b.h5", tmp_path / "ab.h5"
    _write_family(fa, 60, (0.0, 1.0), seed=1)
    _write_family(fb, 60, (0.0, 1.0), seed=2, shift=0.01)
    with h5py.File(fa, "r") as a, h5py.File(fb, "r") as b, h5py.File(f, "w") as g:
        g.attrs["channel_names"] = list(a.attrs["channel_names"])
        for k in ("frames", "valid_mask", "stable_mask", "eos_ids", "split", "eos_features"):
            g[k] = np.concatenate([a[k][()], b[k][()]])
        g["x"], g["u"] = a["x"][()], a["u"][()]
        g["eos_features"].attrs["feature_names"] = list(a["eos_features"].attrs["feature_names"])
    rel = {"subset": ["chi", "Ibar", "TW"], "dep": "chi", "inputs": ["Ibar", "TW"], "levels": [{"m": 0, "test": {"robust": 1e-6}}]}
    for d in ("c1", "c2"):
        (tmp_path / d).mkdir()
        (tmp_path / d / "relations.jsonl").write_text(json.dumps(rel) + "\n")
    assert len(select([rel])) == 1 and select([rel], max_scatter=1e-7) == []
    assert formulas_main(["--frames", str(f), "--catalog", f"E1={tmp_path / 'c1'}", f"E2={tmp_path / 'c2'}", "--u-min", "0.2",
                          "--workers", "1", "--out", str(tmp_path / "o")]) == 0
    F = {x["family"]: x for x in json.loads((tmp_path / "o" / "formulas.json").read_text())["formulas"] if x}
    e1 = F["E1"]
    assert e1["test"]["max"] < 1e-4 and e1["n_terms"] < e1["pool"] and e1["tags"] == ["E1"]
    assert abs(abs(e1["other"]["E2"]["bias"]) - 0.005) < 1e-3                  # chi = sqrt(2 Ibar T/W W/M)
    md = (tmp_path / "o" / "QURS.md").read_text()
    assert "ℓ_Ī = ln(Ī /" in md and "| term | a |" in md


def test_short_formulas_and_plots(tmp_path):
    """short_formulas: on toy frames with families 'pqcd' and 'eos106' (W/M shifted by 1 % in the second) the short
    formula is no longer than v1, within 2x of the best fit, and predict_log reproduces its accuracy; the catalog and
    the three plots are written."""
    import json
    import h5py
    from src.discovery.formulas import main as formulas_main
    from src.discovery.short_formulas import main as short_main
    from src.discovery.qur_plots import main as plots_main
    fa, fb, f = tmp_path / "a.h5", tmp_path / "b.h5", tmp_path / "ab.h5"
    _write_family(fa, 60, (0.0, 1.0), seed=1)
    _write_family(fb, 60, (0.0, 1.0), seed=2, shift=0.01)
    with h5py.File(fa, "r") as a, h5py.File(fb, "r") as b, h5py.File(f, "w") as g:
        g.attrs["channel_names"] = list(a.attrs["channel_names"])
        for k in ("frames", "valid_mask", "stable_mask", "split", "eos_features"):
            g[k] = np.concatenate([a[k][()], b[k][()]])
        g["eos_ids"] = np.array([f"pqcd_{k}" for k in range(60)] + [f"eos106_{k}" for k in range(60)], dtype="S")
        g["x"], g["u"] = a["x"][()], a["u"][()]
        g["eos_features"].attrs["feature_names"] = list(a["eos_features"].attrs["feature_names"])
    rel = {"subset": ["chi", "Ibar", "TW"], "dep": "chi", "inputs": ["Ibar", "TW"], "levels": [{"m": 0, "test": {"robust": 2e-5}}]}
    for d in ("c1", "c2"):
        (tmp_path / d).mkdir()
        (tmp_path / d / "relations.jsonl").write_text(json.dumps(rel) + "\n")
    assert formulas_main(["--frames", str(f), "--catalog", f"pqcd={tmp_path / 'c1'}", f"eos106={tmp_path / 'c2'}",
                          "--u-min", "0.2", "--workers", "1", "--out", str(tmp_path / "v1")]) == 0
    assert short_main(["--frames", str(f), "--v1", str(tmp_path / "v1" / "formulas.json"), "--u-min", "0.2",
                       "--workers", "1", "--out", str(tmp_path / "v2")]) == 0
    S = {x["family"]: x for x in json.loads((tmp_path / "v2" / "short_formulas.json").read_text())["formulas"] if x}
    s = S["pqcd"]
    assert s["n_terms"] <= s["v1_terms"] and s["within_tol"] and s["test"]["robust"] <= 2 * 2e-5
    assert len(s["pareto"]) == 15 and s["tags"] == ["pQCD"] and abs(abs(s["other"]["eos106"]["bias"]) - 0.005) < 1e-3
    md = (tmp_path / "v2" / "QURS.md").read_text()
    assert "χ(Ī, T/W)" in md and "    " in md
    assert plots_main(["--frames", str(f), "--short", str(tmp_path / "v2" / "short_formulas.json"), "--u-min", "0.2",
                       "--out", str(tmp_path / "plots")]) == 0
    assert {p.name for p in (tmp_path / "plots").glob("*.png")} == {"overview.png", "pareto.png", "residuals.png"}


def test_qur_showcase_runs_on_two_toy_families(tmp_path):
    """qur_showcase: both figures are written from toy frames with families 'pqcd' and 'eos106' and a circumferential
    ratio channel, and the NICER pulsars' sigma are computed (J0030: about 0.02)."""
    import json
    import h5py
    from src.discovery.qur_showcase import main as show_main, sigma_of
    from src.discovery.shape_relations import published_circ
    assert abs(sigma_of(1.34, 12.7, 205.5) - 0.0193) < 1e-3
    fa, fb, f = tmp_path / "a.h5", tmp_path / "b.h5", tmp_path / "ab.h5"
    _write_family(fa, 120, (0.0, 1.0), seed=1, qbar_noise=0.0)
    _write_family(fb, 120, (0.0, 1.0), seed=2, shift=0.01, qbar_noise=0.0)
    with h5py.File(fa, "r") as a, h5py.File(fb, "r") as b, h5py.File(f, "w") as g:
        n = list(a.attrs["channel_names"])
        F = np.concatenate([a["frames"][()], b["frames"][()]]).astype(float)
        feats = np.concatenate([a["eos_features"][()], b["eos_features"][()]])
        ch = lambda c: F[:, n.index(c)]                                              # noqa: E731
        Cs = feats[:, 0][:, None, None] * ch("M_over_MTOV") / ch("R_e_over_RTOV")
        with np.errstate(invalid="ignore", divide="ignore"):
            sig = np.where(ch("I_bar") > 0, ch("chi") ** 2 / (ch("I_bar") ** 2 * Cs ** 3), 0.0)
        rpc = np.where(ch("chi") > 0, published_circ(Cs, sig)["PVLS25 Eq. (25)"], 1.0)
        g["frames"] = np.concatenate([F, rpc[:, None]], 1).astype(np.float32)
        g.attrs["channel_names"] = n + ["Rp_circ_over_Re"]
        for k in ("valid_mask", "stable_mask", "split"):
            g[k] = np.concatenate([a[k][()], b[k][()]])
        g["eos_features"] = feats
        g["eos_features"].attrs["feature_names"] = list(a["eos_features"].attrs["feature_names"])
        g["eos_ids"] = np.array([f"pqcd_{k}" for k in range(120)] + [f"eos106_{k}" for k in range(120)], dtype="S")
        g["x"], g["u"] = a["x"][()], a["u"][()]
    assert show_main(["--frames", str(f), "--out", str(tmp_path / "o")]) == 0
    assert {p.name for p in (tmp_path / "o").glob("*.png")} == {"interesting.png", "nicer.png"}
    res = json.loads((tmp_path / "o" / "showcase.json").read_text())
    assert set(res["nicer"]["pulsars"]) == {"J0437−4715", "J0030+0451", "J0740+6620", "J1231−1411"}
    # measurable inputs only: pQCD fits scored on both families, NICER figure with one row per family
    assert show_main(["--frames", str(f), "--out", str(tmp_path / "m"), "--set", "measurable"]) == 0
    assert {p.name for p in (tmp_path / "m").glob("*.png")} == {"interesting.png", "nicer.png"}
    res = json.loads((tmp_path / "m" / "showcase.json").read_text())
    assert {"pqcd", "eos106", "pulsars"} <= set(res["nicer"]) and set(res["interesting"]) == {"a", "b", "c", "d"}


def test_qur_function_plots_on_toy_formulas(tmp_path):
    """qur_function_plots: the three figures are drawn from formula records (as in short_formulas.json) on toy frames
    with families 'pqcd' and 'eos106'."""
    import json
    import h5py
    from src.discovery.qur_function_plots import main as fplots_main
    fa, fb, f = tmp_path / "a.h5", tmp_path / "b.h5", tmp_path / "ab.h5"
    _write_family(fa, 120, (0.0, 1.0), seed=1, qbar_noise=0.0)
    _write_family(fb, 120, (0.0, 1.0), seed=2, qbar_noise=0.0)
    with h5py.File(fa, "r") as a, h5py.File(fb, "r") as b, h5py.File(f, "w") as g:
        g.attrs["channel_names"] = list(a.attrs["channel_names"])
        for k in ("frames", "valid_mask", "stable_mask", "split", "eos_features"):
            g[k] = np.concatenate([a[k][()], b[k][()]])
        g["eos_features"].attrs["feature_names"] = list(a["eos_features"].attrs["feature_names"])
        g["eos_ids"] = np.array([f"pqcd_{k}" for k in range(120)] + [f"eos106_{k}" for k in range(120)], dtype="S")
        g["x"], g["u"] = a["x"][()], a["u"][()]

    def rec(fam, dep, ins, charts):
        return {"family": fam, "dep": dep, "inputs": list(ins), "shown_inputs": list(ins), "charts": charts,
                "dep_chart": "log", "x0": {n: 1.0 for n in ins}, "y0": 1.0, "terms": [[0] * len(ins), [1] + [0] * (len(ins) - 1)],
                "coef": [0.1, 0.05], "n_terms": 2, "test": {"robust": 0.004}}
    F = [rec("pqcd", "M0_M", ("C",), ["lin"]), rec("eos106", "M0_M", ("C",), ["lin"]),
         rec("pqcd", "chi", ("Ibar", "TW"), ["log", "log"]), rec("pqcd", "Ibar", ("chi", "Qbar"), ["lin", "log"])]
    (tmp_path / "s.json").write_text(json.dumps({"meta": {}, "formulas": F}))
    assert fplots_main(["--frames", str(f), "--short", str(tmp_path / "s.json"), "--out", str(tmp_path / "o")]) == 0
    assert {p.name for p in (tmp_path / "o").glob("*.png")} == {"m0m_vs_C.png", "chi_vs_TW.png", "iq.png"}
    F.append(rec("pqcd", "TW", ("chi", "Ibar"), ["log", "log"]))
    (tmp_path / "s.json").write_text(json.dumps({"meta": {}, "formulas": F}))
    assert fplots_main(["--frames", str(f), "--short", str(tmp_path / "s.json"), "--out", str(tmp_path / "m"),
                        "--set", "measurable"]) == 0
    assert {p.name for p in (tmp_path / "m").glob("*.png")} == {"m0m_vs_C.png", "tw_vs_chi.png", "iq.png"}


def test_qur_plots_measurable_lookup_merges_equivalent_inputs():
    """qur_plots --set measurable: a headline input set stands for every equivalent one (any three of C, sigma, chi,
    Ibar) and the most accurate formula is drawn; a set with other information is not taken."""
    import src.discovery.qur_plots as QP
    rec = lambda ins, r: {"family": "pqcd", "dep": "Rpc", "shown_inputs": list(ins), "test": {"robust": r}}  # noqa: E731
    F = [rec(("Ibar", "C", "sigma"), 6e-5), rec(("chi", "C", "sigma"), 2e-5), rec(("chi", "C", "Qbar"), 1e-5)]
    old = dict(QP._SET)
    try:
        QP._SET.update(headline=QP.HEADLINE_MEAS, equivalent=True)
        assert QP.find(F, "pqcd", "Rpc", ("C", "sigma", "Ibar"))["shown_inputs"] == ["chi", "C", "sigma"]
        assert QP.find(F, "pqcd", "Rpc", ("C", "sigma")) is None
    finally:
        QP._SET.update(old)
    assert QP.find(F, "pqcd", "Rpc", ("C", "sigma", "Ibar"))["shown_inputs"] == ["Ibar", "C", "sigma"]


def test_row_groups_keeps_grid_rows_together():
    """qur_new_plot.row_groups: stars of one grid row (values closer than the gap) form one group; separated rows form
    separate groups; a wide continuous range is cut into parts no wider than `width`."""
    from src.discovery.qur_new_plot import row_groups
    rows = np.log(np.r_[0.17 + np.linspace(0, 1e-3, 6), np.full(4, 0.19), np.full(3, 0.22)])
    g = row_groups(rows[::-1].copy())[::-1]
    assert len(np.unique(g)) == 3 and len(np.unique(g[:6])) == 1
    wide = np.linspace(0.0, 0.3, 300)
    gw = row_groups(wide)
    assert all(np.ptp(wide[gw == k]) <= 0.06 + 1e-12 for k in np.unique(gw)) and len(np.unique(gw)) == 5


def test_slow_spin_recovers_known_functions_and_propagates_errors(tmp_path):
    """Fit on stars that follow exact functions of (C, sigma): the outputs come back, chi obeys its identity, units are
    right for a textbook star, and M, R errors give the analytic spread of the compactness."""
    from src.discovery import slow_spin as ss
    rng = np.random.default_rng(0)
    C, s = rng.uniform(0.08, 0.3, 6000), rng.uniform(0, 0.25, 6000)
    s[:300] = 0
    row = np.where(s == 0, 0, 1 + (s * 20).astype(int))
    d = {"C": C, "sigma": s, "row": row, "eos": np.zeros(6000, int), "M": np.full(6000, 1.4),
         "M0_M": np.exp(0.6 * C + 0.1 * C**2 + 0.01 * s), "Ibar": np.exp(4 - 9 * C + 0.2 * s), "Qbar": np.exp(3 - 8 * C),
         "flat_pc": s * (0.8 - C + 0.1 * s), "flat_p": s * (0.9 - C), "TW": s * (0.3 + 0.2 * C)}
    ft = ss.fit(d)
    P = ss.evaluate(ft, C, s)
    for n in ss.CHANNEL:
        k = s > 0
        assert np.abs(P[n][k] / d[n][k] - 1).max() < 1e-4, n
    assert np.allclose(P["chi"], P["Ibar"] * np.sqrt(s * C**3))
    assert abs(ss.compactness(1.4, 12.0) - 0.17227) < 1e-4 and abs(ss.spin_parameter(1.4, 12.0, 716.36) - 0.1884) < 5e-4
    ft["errors"] = ss.errors(ft, d)
    # flat_p = sigma (0.9 - C) has exactly two terms, 0.7 - 0.2 delta
    c = np.array(ft["outputs"]["flat_p"]["short"])
    assert (c != 0).sum() == 2 and np.allclose(c[:2], [0.7, -0.2], atol=1e-6)
    assert ft["outputs"]["flat_p"]["formula"] == "1 − R_p/R_e = σ·(0.7 -0.2 δ)"
    assert ft["errors"]["Ibar"][-1]["robust"] < 1e-5
    star = {"name": "x", "M_Msun": "1.4", "M_minus": "0.07", "M_plus": "0.07", "R_km": "12", "R_minus": "0", "R_plus": "0", "spin_Hz": "300"}
    o = ss.apply(ft, [star])[0]
    assert o["inside"] == 1.0 and abs((o["C"]["hi"] - o["C"]["lo"]) / 2 / o["C"]["median"] - 0.05) < 0.002
    assert abs(o["Mb_Msun"]["median"] / (1.4 * np.exp(0.6 * 0.17227 + 0.1 * 0.17227**2)) - 1) < 2e-3
