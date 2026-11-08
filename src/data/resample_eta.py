"""Resample frames.h5 from (x, u) to (x, eta) for the coordinate test (plan, Phase 7.4).

eta = chi / chi_Kep(x) is the frames' own channel: 0 for the static star, 1 at mass shedding,
normalised per constant-e_c column. The universality score is invariant under reparametrisations of
the star family, so a decoder retrained on (x, eta) frames must give the same ranking of relations.

Grid: node j of eta is the population median of eta at u node j (so the scored region, from the
first rotating row to the last interior row, covers comparable stars), with eta = 0 and 1 exactly at
the ends. Every EOS's stars move under the reparametrisation (eta(u) differs per EOS and column by up
to ~10 % at slow rotation, and 1 - eta ~ 7.5 (1 - u)^2 near mass shedding).

Per column, everything is interpolated in u, where the frames are smooth (in eta they are not: near
mass shedding 1 - eta ~ (1 - u)^2, so a quantity linear in u looks like sqrt(1 - eta)). A cubic spline
eta(u) through the valid rotating nodes and the Kepler node is inverted at each target eta (on a fine u
grid), and each channel's cubic spline in u is evaluated there; the error is ~1e-6 for smooth
channels, ~100x below a monotone (PCHIP) interpolation in eta. The node just below Kepler
(u = 0.9989) is dropped first: it lies within RNS precision of the Kepler model and eta is not
monotone across it. Targets below the first rotating node are extrapolated only within EXTRAP_MAX in
eta, otherwise left invalid; nothing is extrapolated past mass shedding. The static and Kepler rows are copied (the same stars in both charts).
Stability: a node is stable when x < x_crit(u*), u* the column's u at that eta (x_crit as in the
u frames, from Phase 5's critical line).

    python -m src.data.resample_eta IN.h5 OUT.h5
"""
from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import numpy as np
from scipy.interpolate import CubicSpline

EXTRAP_MAX = 0.03
NEAR_KEPLER = (0.998, 0.9995)       # the node dropped before interpolating


def eta_grid(eta: np.ndarray, valid: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Population-median eta at each u node; exactly 0 and 1 at the ends; strictly increasing."""
    g = np.array([np.median(eta[:, :, j][valid[:, :, j] & np.isfinite(eta[:, :, j])]) for j in range(len(u))])
    g[0], g[-1] = 0.0, 1.0
    if g[-2] >= 1.0:                      # the near-Kepler node can overshoot 1 within RNS precision
        g[-2] = 0.5 * (g[-3] + 1.0)
    if not np.all(np.diff(g) > 0):
        raise ValueError(f"median eta grid not increasing: {g}")
    return g


def resample(frames, valid, x, u, x_crit, channel_names, grid=None):
    """frames (K, C, Nx, Nu) on u -> (K, C, Nx, Ne) on the eta grid; valid and stable masks."""
    K, C, Nx, Nu = frames.shape
    ie = channel_names.index("eta")
    eta = frames[:, ie]
    if grid is None:
        grid = eta_grid(eta, valid, u)
    i0, i1 = int(np.argmin(u)), int(np.argmax(u))
    drop = (u > NEAR_KEPLER[0]) & (u < NEAR_KEPLER[1])
    rows = np.flatnonzero((u > 0) & ~drop)                 # rotating nodes + Kepler
    out = np.full((K, C, Nx, len(grid)), np.nan, np.float32)
    ok = np.zeros((K, Nx, len(grid)), bool)
    stable = np.zeros((K, Nx, len(grid)), bool)
    out[:, :, :, 0], ok[:, :, 0] = frames[:, :, :, i0], valid[:, :, i0]
    out[:, :, :, -1], ok[:, :, -1] = frames[:, :, :, i1], valid[:, :, i1]
    inner = np.arange(1, len(grid) - 1)
    for k in range(K):
        xc = x_crit[k]
        okc = np.isfinite(xc)
        for ix in range(Nx):
            r = rows[valid[k, ix, rows] & np.isfinite(eta[k, ix, rows])]
            if len(r) < 5:
                continue
            e = eta[k, ix, r]
            if not np.all(np.diff(e) > 0):
                continue                                    # non-monotone column: leave invalid
            ur = u[r]
            se = CubicSpline(ur, e)
            fine = np.linspace(ur[0] - 0.1, ur[-1], 4000)
            ef = np.minimum(np.maximum.accumulate(se(fine)), e[-1])
            tgt = grid[inner]
            use = (tgt >= e[0] - EXTRAP_MAX) & (tgt <= e[-1]) & (tgt >= ef[0])
            if not use.any():
                continue
            ustar = np.interp(tgt[use], ef, fine)             # u at each target eta
            Y = frames[k, :, ix, r]                          # (len(r), C)
            fin = np.isfinite(Y).all(0)
            vals = np.full((C, use.sum()), np.nan)
            vals[fin] = CubicSpline(ur, Y[:, fin], axis=0)(ustar).T
            for c in np.flatnonzero(~fin):                  # a channel with gaps: its own finite nodes
                g = np.isfinite(Y[:, c])
                if g.sum() >= 4:
                    vals[c] = CubicSpline(ur[g], Y[g, c])(ustar)
            vals[ie] = tgt[use]
            out[k, :, ix, inner[use]] = vals.T
            ok[k, ix, inner[use]] = True
            if okc.sum() >= 2:
                stable[k, ix, inner[use]] = x[ix] < np.interp(ustar, u[okc], xc[okc])
        # static and Kepler rows: the same stars as in the u frames
        if okc.any():
            stable[k, :, 0] = x < (xc[i0] if okc[i0] else np.inf)
            stable[k, :, -1] = x < (xc[i1] if okc[i1] else np.nan)
    return out, ok, stable & ok, grid


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inp", type=Path)
    ap.add_argument("out", type=Path)
    a = ap.parse_args(argv)
    with h5py.File(a.inp, "r") as f:
        names = [n.decode() if isinstance(n, bytes) else str(n) for n in f.attrs["channel_names"]]
        frames, valid = f["frames"][()], f["valid_mask"][()].astype(bool)
        x, u, x_crit = f["x"][()], f["u"][()], f["x_crit"][()]
        stable_u = f["stable_mask"][()]
        new, ok, stable, grid = resample(frames, valid, x, u, x_crit, names)
        with h5py.File(a.out, "w") as g:
            for k in f.attrs:
                g.attrs[k] = f.attrs[k]
            g.attrs["coordinate"] = "eta"
            g.attrs["resampled_from"] = str(a.inp)
            g.attrs["resample_note"] = ("u dataset holds eta = chi/chi_Kep(x) nodes (population median of eta at the "
                                        "source u nodes); src/data/resample_eta.py")
            g["frames"] = new
            g["valid_mask"] = ok
            g["stable_mask"] = stable
            g["x"], g["u"] = x, grid
            for k in ("eos_ids", "split", "eos_features"):
                f.copy(f[k], g, k)
    # the stability rule reproduces the u frames' mask on their own grid (static and Kepler rows)
    agree = np.mean(stable[:, :, [0, -1]] == (stable_u[:, :, [0, -1]] & ok[:, :, [0, -1]]))
    print(f"eta grid: {np.round(grid, 5).tolist()}")
    print(f"valid nodes: u frames {valid.mean():.4f}, eta frames {ok.mean():.4f}; first rotating row valid "
          f"{ok[:, :, 1].mean():.3f}; stable {stable.mean():.4f} (u frames {stable_u.mean():.4f}); "
          f"static/Kepler stability agreement {agree:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
