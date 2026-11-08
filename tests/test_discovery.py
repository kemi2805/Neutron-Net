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
