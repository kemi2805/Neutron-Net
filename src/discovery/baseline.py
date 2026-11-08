"""Model-free control: how universal is a relation directly in the RNS frames? (plan, Phase 7.4)

For an observable subset and one dependent member, fit ln y_dep = P(ln y_others) with a full
polynomial (total degree `deg`, inputs standardised) to the stars of the TRAIN EOS, then score
the residuals on the TEST EOS (relative: residuals of logarithms). This is the regression route of
the literature (Papigkiotis et al.; the simplest form of Krueger & Voelkel's ranking) and needs no
network. A relation that is universal has a small test residual; the polynomial's own misfit sets
a floor, reported by the train residual.
"""
from __future__ import annotations

import itertools

import numpy as np


def poly_features(X: np.ndarray, deg: int) -> np.ndarray:
    n, k = X.shape
    cols = [np.ones(n)]
    for d in range(1, deg + 1):
        for comb in itertools.combinations_with_replacement(range(k), d):
            cols.append(np.prod(X[:, comb], axis=1))
    return np.stack(cols, 1)


def fit_relation(train_y: np.ndarray, train_X: np.ndarray, test_y: np.ndarray, test_X: np.ndarray,
                 deg: int) -> dict:
    """train/test_y: (P,), X: (P, k). Returns RMS and 95th-percentile |residual| (train, test)."""
    ok_tr = np.isfinite(train_y) & np.isfinite(train_X).all(1)
    ok_te = np.isfinite(test_y) & np.isfinite(test_X).all(1)
    if ok_tr.sum() < 10 or ok_te.sum() < 10:
        raise ValueError(f"too few finite stars for a relation fit (train {ok_tr.sum()}, test {ok_te.sum()})")
    mu, sd = train_X[ok_tr].mean(0), train_X[ok_tr].std(0)
    sd[sd == 0] = 1.0
    Ftr = poly_features((train_X[ok_tr] - mu) / sd, deg)
    coef, *_ = np.linalg.lstsq(Ftr, train_y[ok_tr], rcond=None)
    r_tr = train_y[ok_tr] - Ftr @ coef
    r_te = test_y[ok_te] - poly_features((test_X[ok_te] - mu) / sd, deg) @ coef
    return {"train_rms": float(np.sqrt(np.mean(r_tr**2))), "test_rms": float(np.sqrt(np.mean(r_te**2))),
            "test_p95": float(np.quantile(np.abs(r_te), 0.95)), "test_median_abs": float(np.median(np.abs(r_te))),
            "train_median_abs": float(np.median(np.abs(r_tr))), "n_train": int(ok_tr.sum()), "n_test": int(ok_te.sum())}


def poly_fit_predict(train_y: np.ndarray, train_X: np.ndarray, test_X: np.ndarray, deg: int) -> np.ndarray:
    """Predictions at test_X of the polynomial fitted as in fit_relation (finite training rows only)."""
    ok = np.isfinite(train_y) & np.isfinite(train_X).all(1)
    mu, sd = train_X[ok].mean(0), train_X[ok].std(0)
    sd[sd == 0] = 1.0
    coef, *_ = np.linalg.lstsq(poly_features((train_X[ok] - mu) / sd, deg), train_y[ok], rcond=None)
    return poly_features((test_X - mu) / sd, deg) @ coef

