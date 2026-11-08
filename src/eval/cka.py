"""Is the learned latent stable across seeds, and what physics does it carry? (plan, Phase 6.5)

Raw codes are meaningless across runs: the auto-decoder is free to rotate, rescale or bend its
latent space. So runs are compared by linear CKA (Kornblith et al. 2019) of their train codes,
which is invariant under orthogonal transforms and isotropic scaling of either side, and the codes
are compared with the EOS features by CKA and by how well a linear map from z predicts each
standardised feature (R^2, train EOS, least squares with intercept).

    python -m src.eval.cka RUN_A RUN_B [RUN_C ...] [--out cka.json]

Each RUN is a training directory with last.pt (src.train / src.eval.capacity_sweep).
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from src.train import load_model


def linear_cka(X: np.ndarray, Y: np.ndarray) -> float:
    """Linear CKA of two representations of the same n samples: X (n, p), Y (n, q)."""
    X = np.asarray(X, np.float64) - np.mean(X, 0)
    Y = np.asarray(Y, np.float64) - np.mean(Y, 0)
    hsic = np.linalg.norm(Y.T @ X, "fro") ** 2
    return float(hsic / (np.linalg.norm(X.T @ X, "fro") * np.linalg.norm(Y.T @ Y, "fro")))


def linear_r2(Z: np.ndarray, y: np.ndarray) -> float:
    A = np.column_stack([Z, np.ones(len(Z))])
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    resid = y - A @ coef
    return float(1 - resid.var() / y.var()) if y.var() > 0 else float("nan")


def load_codes(run: Path) -> tuple[np.ndarray, list[str], dict]:
    model, ck = load_model(Path(run) / "last.pt")
    return model.codes.weight.detach().numpy(), list(ck["train_eos_ids"]), ck


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", type=Path, nargs="+")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args(argv)
    codes = {}
    ids0 = None
    for r in a.runs:
        Z, ids, ck = load_codes(r)
        if ids0 is None:
            ids0, ck0 = ids, ck
        elif ids != ids0:
            raise ValueError(f"{r}: different train EOS order than {a.runs[0]}")
        codes[str(r)] = Z
    out = {"pairs": {}, "features": {}}
    for (ra, za), (rb, zb) in itertools.combinations(codes.items(), 2):
        out["pairs"][f"{Path(ra).name} vs {Path(rb).name}"] = linear_cka(za, zb)
    # against the EOS features of the training file (same EOS order as the codes)
    from src.data.frames import load_frames
    data = load_frames(ck0["config"]["data"]["path"])
    pos = {e: i for i, e in enumerate(data.eos_ids)}
    rows = np.array([pos[e] for e in ids0])
    if data.eos_features is not None:
        F = data.eos_features[rows].astype(np.float64)
        ok = np.isfinite(F).all(0)
        Fs = (F[:, ok] - F[:, ok].mean(0)) / F[:, ok].std(0)
        names = [n for n, k in zip(data.feature_names, ok) if k]
        phys4 = [names.index(n) for n in ("C_TOV", "M_TOV", "R_1p4", "log10_Lambda_1p4") if n in names]
        for r, Z in codes.items():
            out["features"][Path(r).name] = {
                "cka_all_features": linear_cka(Z, Fs), "cka_phys4": linear_cka(Z, Fs[:, phys4]),
                "r2_from_z": {n: linear_r2(Z, Fs[:, j]) for j, n in enumerate(names)}}
    text = json.dumps(out, indent=1)
    print(text)
    if a.out:
        a.out.write_text(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
