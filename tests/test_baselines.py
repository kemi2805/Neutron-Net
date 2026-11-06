import numpy as np
import torch

from src.baselines.pca import MaskedPCA, fit_z_to_pca


def _low_rank(n=40, d=60, k=3, seed=0):
    rng = np.random.default_rng(seed)
    mean = rng.normal(size=d)
    W = np.linalg.qr(rng.normal(size=(d, k)))[0].T  # (k, d) orthonormal rows
    A = rng.normal(size=(n, k)) * np.array([3.0, 2.0, 1.0])[:k]
    return mean + A @ W, rng


def test_masked_pca_recovers_missing_entries():
    X, rng = _low_rank()
    M = rng.random(X.shape) > 0.2
    pca = MaskedPCA(3).fit(np.where(M, X, np.nan), M)
    Xhat = pca.decode(pca.encode(np.where(M, X, np.nan), M))
    assert np.abs(Xhat - X)[~M].max() < 1e-3  # held-out entries recovered
    # a new row encoded from a third of its entries
    x_new = pca.mean_ + np.array([[1.0, -2.0, 0.5]]) @ pca.components_
    m_new = rng.random(x_new.shape) < 0.33
    np.testing.assert_allclose(pca.decode(pca.encode(x_new, m_new)), x_new, atol=1e-4)


def test_pca_zero_components_is_mean():
    X, rng = _low_rank()
    M = np.ones_like(X, bool)
    pca = MaskedPCA(0).fit(X, M)
    assert pca.components_.shape == (0, X.shape[1])
    np.testing.assert_allclose(pca.decode(pca.encode(X, M))[0], X.mean(0))


def test_mlp_z_to_pca_beats_mean():
    rng = np.random.default_rng(1)
    z = rng.uniform(-1, 1, size=(80, 1))
    d = 50
    W = np.linalg.qr(rng.normal(size=(d, 2)))[0].T
    X = np.column_stack([np.sin(2 * z[:, 0]), z[:, 0] ** 2]) @ W  # nonlinear in z, rank 2
    M = rng.random(X.shape) > 0.1
    pca = MaskedPCA(2).fit(np.where(M, X, np.nan), M)
    model = fit_z_to_pca(z, X, M, pca, hidden=32, steps=1500, lr=1e-2)
    with torch.no_grad():
        pred = model(torch.as_tensor(z, dtype=torch.float32)).numpy()
    err = ((pred - X) ** 2).mean()
    base = ((X.mean(0) - X) ** 2).mean()
    assert err < 1e-2 * base, (err, base)
