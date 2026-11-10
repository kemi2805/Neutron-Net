"""The universality score: how far a change of EOS moves stars OFF a relation (plan, Phase 7.2).

For an observable subset S (k members, as logarithms) at one star with code z and grid position
(s = ln x, u):

    T = span{d y_S/ds, d y_S/du}      (the star family's surface; along a row only d/ds)
    N = (1 - P_T) d y_S/dz            (the normal part of the EOS response)

With codimension 1 (triples on the 2-D domain, pairs on a row) the normal is one unit vector n and
N reduces to the row vector g = n^T d y_S/dz. Whitening z with the population covariance Sigma of
the training codes, |g Sigma^(1/2)| is, to first order, the standard deviation over the EOS
population of the star's displacement normal to the relation. Divided by |n_i| it becomes the
scatter of member i at fixed other members (in ln y_i, i.e. relative): the number published QURs
quote. It is independent of the metric chosen in observable space and of reparametrisations of
(x, u); under z -> A z it is invariant because Sigma transforms with it.
"""
from __future__ import annotations

import numpy as np

try:                      # only decoder_log_jacobians needs PyTorch
    import torch
except ImportError:
    torch = None

from src.discovery.observables import OBSERVABLES, exponents


def decoder_log_jacobians(decoder, mean, std, z, x, u, device="cpu", batch: int = 8192):
    """Physical channel values and Jacobians of their logarithms with respect to (s = ln x, u, z).

    z: (P, d) codes per point, x, u: (P,). Returns vals (P, C) and J (P, C, 2 + d); channels that
    are <= 0 at a point give NaN rows there (their logarithm is undefined)."""
    dec = decoder.to(device).eval()
    mu = torch.as_tensor(np.asarray(mean), dtype=torch.float32, device=device)
    sd = torch.as_tensor(np.asarray(std), dtype=torch.float32, device=device)
    vals, jacs = [], []
    for i in range(0, len(x), batch):
        s = torch.log(torch.as_tensor(x[i:i + batch], dtype=torch.float32, device=device)).requires_grad_(True)
        uu = torch.as_tensor(u[i:i + batch], dtype=torch.float32, device=device).requires_grad_(True)
        zz = torch.as_tensor(z[i:i + batch], dtype=torch.float32, device=device).requires_grad_(True)
        phys = dec(zz, torch.exp(s), uu) * sd + mu
        J = []
        for c in range(phys.shape[1]):
            gs, gu, gz = torch.autograd.grad(phys[:, c].sum(), (s, uu, zz), retain_graph=c < phys.shape[1] - 1)
            J.append(torch.cat([gs[:, None], gu[:, None], gz], 1))
        J = torch.stack(J, 1)                                   # (B, C, 2 + d)
        v = phys.detach()
        with torch.no_grad():
            Jl = J / v[:, :, None]                              # d ln f = df / f
            Jl[v <= 0] = float("nan")
        vals.append(v.cpu().numpy()), jacs.append(Jl.cpu().numpy())
    return np.concatenate(vals), np.concatenate(jacs)


def observable_logs(vals, J, channel_names, ln_ctov, dln_ctov_dz, names):
    """ln y and its Jacobian (P, 2 + d) for each observable in `names`.

    ln_ctov: (P,) ln C_TOV of the point's EOS; dln_ctov_dz: (d,) or (P, d), its gradient in z."""
    lnv = np.log(np.where(vals > 0, vals, np.nan))
    d = J.shape[2] - 2
    g = np.broadcast_to(np.asarray(dln_ctov_dz, float), (len(vals), d))
    out = {}
    for n in names:
        a, b = exponents(n, channel_names)
        a = np.asarray(a)
        use = a != 0                       # 0 * ln(0) would be NaN on the static row (chi = 0, I_bar undefined)
        ly = lnv[:, use] @ a[use] + b * ln_ctov
        Jy = np.einsum("c,pck->pk", a[use], J[:, use])
        Jy[:, 2:] += b * g
        out[n] = (ly, Jy)
    return out


def triple_score(Jys, sigma_half: np.ndarray):
    """Codimension-1 score of three observables on the 2-D domain.

    Jys: three arrays (P, 2 + d). Returns scatter (P, 3) of each member at fixed other two,
    the normal displacement |g Sigma^(1/2)| (P,), the tangent's singular-value ratio (P,), the
    naive per-member EOS response |(d ln y_i / dz) Sigma^(1/2)| (P, 3) for comparison and the
    whitened normal response g (P, d): the EOS direction that moves the star off the relation."""
    J = np.stack(Jys, 1)                                        # (P, 3, 2 + d)
    A, B = J[:, :, :2], J[:, :, 2:]
    n = np.cross(A[:, :, 0], A[:, :, 1])
    nn = np.linalg.norm(n, axis=1, keepdims=True)
    n = n / np.where(nn > 0, nn, np.nan)
    g = np.einsum("pi,pid->pd", n, B) @ sigma_half
    disp = np.linalg.norm(g, axis=1)
    sv = np.full((len(A), 2), np.nan)                           # (P, 2); stars with a non-finite
    fin = np.isfinite(A).all((1, 2))                            # Jacobian (a channel <= 0) stay NaN
    sv[fin] = np.linalg.svd(A[fin], compute_uv=False)
    naive = np.linalg.norm(B @ sigma_half, axis=2)
    with np.errstate(divide="ignore", invalid="ignore"):
        scatter = disp[:, None] / np.abs(n)
        ratio = sv[:, 1] / sv[:, 0]
    return {"scatter": scatter, "disp": disp, "sv_ratio": ratio, "naive": naive, "n_abs": np.abs(n), "g": g}


def pair_score_row(Jys, sigma_half: np.ndarray):
    """Codimension-1 score of two observables along a row (static or Kepler: only d/ds)."""
    J = np.stack(Jys, 1)                                        # (P, 2, 2 + d)
    t, B = J[:, :, 0], J[:, :, 2:]
    n = np.stack([-t[:, 1], t[:, 0]], 1)
    nn = np.linalg.norm(n, axis=1, keepdims=True)
    n = n / np.where(nn > 0, nn, np.nan)
    g = np.einsum("pi,pid->pd", n, B) @ sigma_half
    disp = np.linalg.norm(g, axis=1)
    naive = np.linalg.norm(B @ sigma_half, axis=2)
    with np.errstate(divide="ignore", invalid="ignore"):
        scatter = disp[:, None] / np.abs(n)
    return {"scatter": scatter, "disp": disp, "naive": naive, "n_abs": np.abs(n), "g": g}


def sqrtm_psd(S: np.ndarray) -> np.ndarray:
    w, V = np.linalg.eigh(S)
    return (V * np.sqrt(np.clip(w, 0, None))) @ V.T
