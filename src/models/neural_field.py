"""Auto-decoder (DeepSDF style) with a neural-field decoder f(z, x, u) -> C channels.

* One learnable latent ``z`` per training EOS (``nn.Embedding``); no encoder. Codes for unseen EOS are
  obtained by :func:`infer_latents` with the decoder frozen.
* The decoder is a coordinate MLP on deterministic, low-frequency Fourier features of (x, u), with
  every layer FiLM-modulated by z. SiLU activations keep it smooth, so autograd derivatives
  d/dx, d/du, d/dz are clean (needed for critical lines and the universality score).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn


def masked_mse(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Mean squared error over the entries where ``mask`` is True."""
    m = mask.to(pred.dtype)
    return ((pred - target) ** 2 * m).sum() / m.sum().clamp_min(1.0)


class FourierEncoding(nn.Module):
    """[c, sin(k pi c / 2), cos(k pi c / 2)] for k = 1..n_freqs, per coordinate c in [-1, 1]."""

    def __init__(self, n_coords: int = 2, n_freqs: int = 4):
        super().__init__()
        self.register_buffer("freqs", 0.5 * math.pi * torch.arange(1, n_freqs + 1, dtype=torch.float32))
        self.out_dim = n_coords * (1 + 2 * n_freqs)

    def forward(self, c: torch.Tensor) -> torch.Tensor:  # (B, n_coords)
        ang = (c[..., None] * self.freqs).flatten(-2)
        return torch.cat([c, torch.sin(ang), torch.cos(ang)], dim=-1)


class NeuralField(nn.Module):
    def __init__(
        self,
        latent_dim: int,
        n_channels: int,
        hidden: int = 128,
        n_layers: int = 4,
        n_freqs: int = 4,
        film_hidden: int = 64,
        x_range=(0.3, 1.3),
        u_range=(0.0, 1.0),
        log_x: bool = True,
    ):
        super().__init__()
        self.latent_dim, self.hidden, self.n_layers, self.log_x = latent_dim, hidden, n_layers, log_x
        xr = [math.log(v) for v in x_range] if log_x else list(x_range)
        self.register_buffer("lo", torch.tensor([xr[0], u_range[0]], dtype=torch.float32))
        self.register_buffer("hi", torch.tensor([xr[1], u_range[1]], dtype=torch.float32))
        self.enc = FourierEncoding(2, n_freqs)
        self.inp = nn.Linear(self.enc.out_dim, hidden)
        self.layers = nn.ModuleList(nn.Linear(hidden, hidden) for _ in range(n_layers - 1))
        self.film = nn.Sequential(
            nn.Linear(latent_dim, film_hidden), nn.SiLU(), nn.Linear(film_hidden, 2 * hidden * n_layers)
        )
        with torch.no_grad():  # start close to an unmodulated MLP, but with non-zero dz gradients
            self.film[-1].weight.mul_(0.1)
            self.film[-1].bias.zero_()
        self.out = nn.Linear(hidden, n_channels)
        self.act = nn.SiLU()

    def coords(self, x: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        xx = torch.log(x) if self.log_x else x
        c = torch.stack([xx.reshape(-1), u.reshape(-1)], dim=-1)
        return 2.0 * (c - self.lo) / (self.hi - self.lo) - 1.0

    def forward(self, z: torch.Tensor, x: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        """z: (B, d) or (d,); x, u: (B,) -> (B, C)."""
        c = self.coords(x, u)
        b = c.shape[0]
        z = z.reshape(-1, self.latent_dim).expand(b, -1)
        film = self.film(z).view(b, self.n_layers, 2, self.hidden)
        h = self.act(self.inp(self.enc(c)) * (1.0 + film[:, 0, 0]) + film[:, 0, 1])
        for i, layer in enumerate(self.layers, start=1):
            h = self.act(layer(h) * (1.0 + film[:, i, 0]) + film[:, i, 1])
        return self.out(h)


class AutoDecoder(nn.Module):
    def __init__(self, n_codes: int, n_channels: int, latent_dim: int = 4, code_init_std: float = 0.1, **field_kwargs):
        super().__init__()
        self.codes = nn.Embedding(n_codes, latent_dim)
        nn.init.normal_(self.codes.weight, 0.0, code_init_std)
        self.decoder = NeuralField(latent_dim, n_channels, **field_kwargs)

    def forward(self, eos: torch.Tensor, x: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.codes(eos), x, u)


def decode_grid(decoder: NeuralField, z: torch.Tensor, x: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    """Evaluate on the full tensor grid: z (K, d), x (N_x,), u (N_u,) -> (K, C, N_x, N_u)."""
    k, nx, nu = z.shape[0], x.numel(), u.numel()
    xx, uu = torch.meshgrid(x, u, indexing="ij")
    p = nx * nu
    zz = z[:, None, :].expand(k, p, z.shape[1]).reshape(k * p, -1)
    out = decoder(zz, xx.reshape(-1).repeat(k), uu.reshape(-1).repeat(k))
    return out.view(k, nx, nu, -1).permute(0, 3, 1, 2)


def infer_latents(
    decoder: NeuralField,
    pixels,
    steps: int = 300,
    lr: float = 2e-2,
    latent_reg: float = 1e-4,
    init: torch.Tensor | None = None,
) -> tuple[torch.Tensor, float]:
    """Fit one code per EOS in ``pixels`` (a :class:`~src.data.frames.PixelSet`) with the decoder frozen.

    Full-batch Adam from ``init`` (default: zeros), so the result is deterministic. Returns the
    codes (n_codes, d) and the final masked reconstruction MSE.
    """
    device = pixels.target.device
    z = torch.zeros(pixels.n_codes, decoder.latent_dim, device=device) if init is None else init.clone().to(device)
    z.requires_grad_(True)
    opt = torch.optim.Adam([z], lr=lr)
    flags = [p.requires_grad for p in decoder.parameters()]
    for p in decoder.parameters():
        p.requires_grad_(False)
    try:
        with torch.enable_grad():
            for _ in range(steps):
                pred = decoder(z[pixels.eos], pixels.x, pixels.u)
                loss = masked_mse(pred, pixels.target, pixels.mask) + latent_reg * z.pow(2).sum(1).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
        with torch.no_grad():
            rec = masked_mse(decoder(z[pixels.eos], pixels.x, pixels.u), pixels.target, pixels.mask).item()
    finally:
        for p, f in zip(decoder.parameters(), flags):
            p.requires_grad_(f)
    return z.detach(), rec
