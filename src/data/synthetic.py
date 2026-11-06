"""Synthetic ``frames.h5`` with the real schema, for tests and pipeline development.

Each EOS has two hidden parameters ``a`` (compactness-like) and ``b`` (stiffness-like). The fields
are smooth, loosely shaped like rotating-NS observables on the normalised grid
x = eps_c/eps_TOV, u = sqrt(y), and contain known structure:

* universal (EOS-independent) channels:  R_p/R_e(u), Omega/Omega_K(u)
* universal relations between channels: Q_bar = g(I_bar), chi, I_bar, T/W, M0/M depend on the EOS
  only through the stellar compactness C = C_TOV * (M/M_TOV) / (R_e/R_TOV)
* non-universal channels: M/M_TOV and R_e/R_TOV depend on (a, b) directly

I_bar and Q_bar are NaN on the static row u = 0 (0/0 in real data). Part of the high-x,
near-mass-shedding corner and a few random stars are marked invalid.

    python -m src.data.synthetic --out data/synthetic/frames.h5
"""
from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import numpy as np

CHANNELS = ["M/M_TOV", "R_e/R_TOV", "R_p/R_e", "chi", "I_bar", "Q_bar", "Omega/Omega_K", "T/W", "M0/M"]
FEATURES = ["C_TOV", "a", "b"]


def make_grid(n_x: int = 24, n_u: int = 16, x_range=(0.3, 1.3)) -> tuple[np.ndarray, np.ndarray]:
    x = np.geomspace(x_range[0], x_range[1], n_x)
    u = np.sin(0.5 * np.pi * np.linspace(0.0, 1.0, n_u))  # denser towards mass shedding (u = 1)
    return x, u


def iq_relation(ibar: np.ndarray) -> np.ndarray:
    """The universal I-Q relation built into the synthetic data."""
    li = np.log(ibar)
    return np.exp(-1.0 + 0.85 * li + 0.03 * li**2)


def synthetic_fields(a: float, b: float, x: np.ndarray, u: np.ndarray) -> np.ndarray:
    """(C, N_x, N_u) frame for hidden EOS parameters (a, b) in [-1, 1]."""
    lx = np.log(x)[:, None]
    uu = u[None, :]
    y = uu**2
    c_tov = 0.28 + 0.04 * a

    m = np.exp(-(0.9 + 0.25 * b) * lx**2) * (1.0 + (0.18 + 0.03 * a + 0.02 * b * lx) * y)
    re = np.exp(-(0.25 + 0.05 * b) * lx - 0.05 * a * lx**2) * (1.0 + (0.45 + 0.05 * a) * y**1.5)
    rp_re = 1.0 - 0.42 * y + 0.0 * lx
    om = uu * (1.25 - 0.25 * uu**2) + 0.0 * lx
    comp = c_tov * m / re
    chi = (0.75 - 0.6 * (comp - 0.2)) * uu * (0.85 + 0.15 * y)
    ibar = 1.2 * comp**-1.5 * (1.0 + 0.15 * y)
    qbar = iq_relation(ibar)
    tw = (0.10 + 0.1 * (comp - 0.2)) * y
    m0_m = 1.0 + 0.55 * comp + 0.05 * comp * y

    out = np.stack([m, re, rp_re, chi, ibar, qbar, om, tw, m0_m]).astype(np.float64)
    out[[CHANNELS.index("I_bar"), CHANNELS.index("Q_bar")], :, 0] = np.nan  # 0/0 on the static row
    return out


def assign_splits(n: int, rng: np.random.Generator, fracs=(0.8, 0.1, 0.1)) -> np.ndarray:
    n_val = max(1, int(round(fracs[1] * n))) if n >= 3 else 0
    n_test = max(1, int(round(fracs[2] * n))) if n >= 3 else 0
    split = np.array(["train"] * n, dtype=object)
    perm = rng.permutation(n)
    split[perm[:n_val]] = "val"
    split[perm[n_val : n_val + n_test]] = "test"
    return split.astype(str)


def write_synthetic_frames(
    path: str | Path,
    n_eos: int = 64,
    n_x: int = 24,
    n_u: int = 16,
    seed: int = 0,
    hole_frac: float = 0.02,
    noise_std: float = 0.0,
) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    x, u = make_grid(n_x, n_u)
    params = rng.uniform(-1.0, 1.0, size=(n_eos, 2))

    frames = np.stack([synthetic_fields(a, b, x, u) for a, b in params])
    if noise_std > 0:
        frames *= 1.0 + noise_std * rng.standard_normal(frames.shape)

    lx = np.log(x)[None, :, None]
    x_cut = (0.15 + 0.1 * params[:, 1])[:, None, None]  # EOS-dependent failed corner
    valid = ~((lx > x_cut) & (u[None, None, :] > 0.9))
    valid &= rng.random(valid.shape) >= hole_frac
    frames = np.where(valid[:, None], frames, np.nan).astype(np.float32)

    feats = np.column_stack([0.28 + 0.04 * params[:, 0], params]).astype(np.float32)
    str_dt = h5py.string_dtype()
    with h5py.File(path, "w") as f:
        f.attrs["channel_names"] = np.array(CHANNELS, dtype=object)
        f.attrs["synthetic"] = True
        f.attrs["seed"] = seed
        f.create_dataset("frames", data=frames, compression="gzip")
        f.create_dataset("valid_mask", data=valid)
        f.create_dataset("x", data=x)
        f.create_dataset("u", data=u)
        f.create_dataset("eos_ids", data=np.array([f"syn_{i:04d}" for i in range(n_eos)], dtype=object), dtype=str_dt)
        f.create_dataset("split", data=assign_splits(n_eos, rng).astype(object), dtype=str_dt)
        d = f.create_dataset("eos_features", data=feats)
        d.attrs["feature_names"] = np.array(FEATURES, dtype=object)
    return path


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default="data/synthetic/frames.h5")
    p.add_argument("--n-eos", type=int, default=64)
    p.add_argument("--n-x", type=int, default=24)
    p.add_argument("--n-u", type=int, default=16)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--noise-std", type=float, default=0.0)
    a = p.parse_args()
    out = write_synthetic_frames(a.out, a.n_eos, a.n_x, a.n_u, a.seed, noise_std=a.noise_std)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
