"""Model-free control: how universal is a relation directly in the RNS frames? (plan, Phase 7.4)

For an observable subset and one dependent member, fit ln y_dep = P(ln y_others) with a full
polynomial (total degree `deg`) to the stars of the TRAIN EOS, then score the residuals on the
TEST EOS (relative: residuals of logarithms). This is the regression route of the literature
(Papigkiotis et al.; the simplest form of Krueger & Voelkel's ranking) and needs no network. A
relation that is universal has a small test residual; the polynomial's own misfit sets a floor,
reported by the train residual.

The polynomial is written in Chebyshev polynomials of the inputs mapped to [-1, 1] on the training
range, and solved with unit-norm columns and a fixed singular-value cutoff. It spans the same
space as the monomials of total degree <= deg, but stays well conditioned at high degree. Standardised
monomials did not: at degree 12 their condition number made ``lstsq``'s default cutoff (which grows
with the number of rows) discard parts of the fit, so the residual depended on how many training
stars were used and jumped up with degree (chi(Ibar, T/W) on the pQCD frames: 0.15 / 0.14 / 0.22 / 72 %
at degree 6 / 9 / 12 / 15, and 1.9 % at degree 12 with all training stars).
"""
from __future__ import annotations

import itertools

import numpy as np

RCOND = 1e-13          # relative singular-value cutoff of the least-squares solve, independent of the row count


def exponents(k: int, deg: int) -> list[tuple[int, ...]]:
    """Exponent tuples (p_1..p_k) with p_1 + ... + p_k <= deg, by total degree (the monomials' order)."""
    out = []
    for d in range(deg + 1):
        for comb in itertools.combinations_with_replacement(range(k), d):
            out.append(tuple(comb.count(j) for j in range(k)))
    return out


def cheb_features(Z: np.ndarray, deg: int) -> np.ndarray:
    """Columns T_p1(z_1) ... T_pk(z_k) for every exponent tuple of total degree <= deg; Z: (n, k)."""
    n, k = Z.shape
    T = np.empty((k, deg + 1, n))
    T[:, 0] = 1.0
    if deg >= 1:
        T[:, 1] = Z.T
    for d in range(2, deg + 1):
        T[:, d] = 2.0 * Z.T * T[:, d - 1] - T[:, d - 2]
    return np.stack([np.prod([T[j, p[j]] for j in range(k)], axis=0) for p in exponents(k, deg)], 1)


def lstsq(A: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Least squares with unit-norm columns and the fixed cutoff RCOND (minimum-norm if rank deficient)."""
    s = np.linalg.norm(A, axis=0)
    s[s == 0] = 1.0
    coef, *_ = np.linalg.lstsq(A / s, y, rcond=RCOND)
    return coef / s


class Polynomial:
    """Total-degree polynomial in k inputs, fitted by least squares on finite rows of the training set."""

    def __init__(self, deg: int):
        self.deg = deg

    def _features(self, X: np.ndarray) -> np.ndarray:
        return cheb_features(2.0 * (X - self.lo) / self.span - 1.0, self.deg)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "Polynomial":
        self.lo, hi = X.min(0), X.max(0)
        self.span = np.where(hi > self.lo, hi - self.lo, 1.0)
        self.coef = lstsq(self._features(X), y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self._features(X) @ self.coef


def fit_relation(train_y: np.ndarray, train_X: np.ndarray, test_y: np.ndarray, test_X: np.ndarray,
                 deg: int) -> dict:
    """train/test_y: (P,), X: (P, k). Returns RMS and 95th-percentile |residual| (train, test)."""
    ok_tr = np.isfinite(train_y) & np.isfinite(train_X).all(1)
    ok_te = np.isfinite(test_y) & np.isfinite(test_X).all(1)
    if ok_tr.sum() < 10 or ok_te.sum() < 10:
        raise ValueError(f"too few finite stars for a relation fit (train {ok_tr.sum()}, test {ok_te.sum()})")
    P = Polynomial(deg).fit(train_X[ok_tr], train_y[ok_tr])
    r_tr = train_y[ok_tr] - P.predict(train_X[ok_tr])
    r_te = test_y[ok_te] - P.predict(test_X[ok_te])
    return {"train_rms": float(np.sqrt(np.mean(r_tr**2))), "test_rms": float(np.sqrt(np.mean(r_te**2))),
            "test_p95": float(np.quantile(np.abs(r_te), 0.95)), "test_median_abs": float(np.median(np.abs(r_te))),
            "train_median_abs": float(np.median(np.abs(r_tr))), "n_train": int(ok_tr.sum()), "n_test": int(ok_te.sum())}


def poly_fit_predict(train_y: np.ndarray, train_X: np.ndarray, test_X: np.ndarray, deg: int) -> np.ndarray:
    """Predictions at test_X of the polynomial fitted as in fit_relation (finite training rows only)."""
    ok = np.isfinite(train_y) & np.isfinite(train_X).all(1)
    return Polynomial(deg).fit(train_X[ok], train_y[ok]).predict(test_X)
