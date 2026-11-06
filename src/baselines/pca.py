"""Linear baselines for the latent model, on flattened (normalised) frames with missing values.

* :class:`MaskedPCA`: PCA-k fitted by EM imputation (missing entries are re-imputed from the rank-k
  reconstruction until convergence). ``encode`` solves a ridge least-squares problem on the observed
  entries only, so a frame can be encoded from any subset of its pixels (held-out-pixel test).
* :class:`ZToPCA` / :func:`fit_z_to_pca`: an MLP from a given per-EOS latent (e.g. physics features
  such as C_TOV, or auto-decoder codes) to the PCA coefficients, trained with a masked loss in data space.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


class MaskedPCA:
    def __init__(self, n_components: int, n_iter: int = 200, tol: float = 1e-7, ridge: float = 1e-6):
        self.n_components, self.n_iter, self.tol, self.ridge = n_components, n_iter, tol, ridge

    def fit(self, X: np.ndarray, M: np.ndarray) -> "MaskedPCA":
        """X: (N, D) with arbitrary values (NaN ok) where M is False; M: (N, D) bool."""
        X = np.asarray(X, dtype=np.float64)
        M = np.asarray(M, dtype=bool) & np.isfinite(X)
        X0 = np.where(M, X, 0.0)
        cnt = M.sum(0)
        mean = X0.sum(0) / np.maximum(cnt, 1)
        k = min(self.n_components, X.shape[0], X.shape[1])
        W = np.zeros((0, X.shape[1]))
        Xf = np.where(M, X, mean)
        prev = np.inf
        self.n_iter_ = 0
        if k > 0:
            for it in range(self.n_iter):
                mean = Xf.mean(0)
                C = Xf - mean
                _, _, vt = np.linalg.svd(C, full_matrices=False)
                W = vt[:k]
                R = mean + (C @ W.T) @ W
                err = float(((R - X0) ** 2)[M].mean()) if M.any() else 0.0
                Xf = np.where(M, X, R)
                self.n_iter_ = it + 1
                if np.isfinite(prev) and abs(prev - err) <= self.tol * max(prev, 1e-12):
                    break
                prev = err
        self.mean_, self.components_ = mean, W
        return self

    def encode(self, X: np.ndarray, M: np.ndarray) -> np.ndarray:
        """Coefficients (N, k) from the observed entries of each row."""
        X = np.asarray(X, dtype=np.float64)
        M = np.asarray(M, dtype=bool) & np.isfinite(X)
        k = self.components_.shape[0]
        A = np.zeros((X.shape[0], k))
        for i in range(X.shape[0]):
            o = M[i]
            if k == 0 or not o.any():
                continue
            Wo = self.components_[:, o].T  # (n_obs, k)
            r = X[i, o] - self.mean_[o]
            A[i] = np.linalg.solve(Wo.T @ Wo + self.ridge * np.eye(k), Wo.T @ r)
        return A

    def decode(self, A: np.ndarray) -> np.ndarray:
        return self.mean_ + np.asarray(A) @ self.components_


class ZToPCA(nn.Module):
    """x_hat(z) = mean + MLP(standardised z) @ components."""

    def __init__(self, z_mean, z_std, pca: MaskedPCA, hidden: int = 64, n_layers: int = 2):
        super().__init__()
        f = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32)  # noqa: E731
        self.register_buffer("z_mean", f(z_mean))
        self.register_buffer("z_std", f(z_std))
        self.register_buffer("mean", f(pca.mean_))
        self.register_buffer("components", f(pca.components_))
        dims = [len(z_mean)] + [hidden] * n_layers
        layers = []
        for a, b in zip(dims[:-1], dims[1:]):
            layers += [nn.Linear(a, b), nn.SiLU()]
        self.mlp = nn.Sequential(*layers, nn.Linear(dims[-1], pca.components_.shape[0]))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.mean + self.mlp((z - self.z_mean) / self.z_std) @ self.components


def fit_z_to_pca(
    z: np.ndarray,
    X: np.ndarray,
    M: np.ndarray,
    pca: MaskedPCA,
    hidden: int = 64,
    n_layers: int = 2,
    steps: int = 2000,
    lr: float = 1e-2,
    weight_decay: float = 0.0,
    seed: int = 0,
) -> ZToPCA:
    """Full-batch AdamW on the masked data-space MSE. z: (N, d), X/M: (N, D)."""
    torch.manual_seed(seed)
    z = np.asarray(z, dtype=np.float64).reshape(len(z), -1)
    std = z.std(0)
    model = ZToPCA(z.mean(0), np.where(std > 0, std, 1.0), pca, hidden, n_layers)
    zt = torch.as_tensor(z, dtype=torch.float32)
    M = np.asarray(M, dtype=bool) & np.isfinite(X)
    xt = torch.as_tensor(np.where(M, X, 0.0), dtype=torch.float32)
    mt = torch.as_tensor(M, dtype=torch.float32)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for _ in range(steps):
        loss = (((model(zt) - xt) ** 2) * mt).sum() / mt.sum().clamp_min(1.0)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
    return model.eval()
