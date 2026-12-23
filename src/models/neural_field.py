"""Auto-decoder (DeepSDF style) with a neural-field decoder f(z, x, u) -> C channels.

* One learnable latent ``z`` per training EOS (``nn.Embedding``); no encoder. Codes for unseen EOS are
  obtained by :func:`infer_latents` with the decoder frozen.
* The decoder is a coordinate MLP on deterministic, low-frequency Fourier features of (x, u), with
  every layer FiLM-modulated by z. SiLU activations keep it smooth, so autograd derivatives
  d/dx, d/du, d/dz are clean (needed for critical lines and the universality score).
"""
from __future__ import annotations

import math

import numpy as np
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

    def forward(self, z: torch.Tensor, x: torch.Tensor, u: torch.Tensor, index: torch.Tensor | None = None) -> torch.Tensor:
        """z: (B, d) or (d,); x, u: (B,) -> (B, C). With ``index`` (B,), z is (K, d) and pixel b has the code
        z[index[b]]: the same function as z[index], with the FiLM factors computed once per code instead of
        once per pixel (on a CPU they are the most expensive part)."""
        c = self.coords(x, u)
        b = c.shape[0]
        if index is not None:
            film = self.film(z).view(-1, self.n_layers, 2, self.hidden)
            h = self.inp(self.enc(c))
            for i in range(self.n_layers):
                if i:
                    h = self.layers[i - 1](h)
                g = film[:, i].index_select(0, index)
                h = self.act(h * (1.0 + g[:, 0]) + g[:, 1])
            return self.out(h)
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
        if eos.device.type == "cpu" and len(eos) > self.codes.num_embeddings:
            return self.decoder(self.codes.weight, x, u, index=eos)      # same function, FiLM once per code
        return self.decoder(self.codes(eos), x, u)


def decode_grid(decoder: NeuralField, z: torch.Tensor, x: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    """Evaluate on the full tensor grid: z (K, d), x (N_x,), u (N_u,) -> (K, C, N_x, N_u)."""
    k, nx, nu = z.shape[0], x.numel(), u.numel()
    xx, uu = torch.meshgrid(x, u, indexing="ij")
    p = nx * nu
    zz = z[:, None, :].expand(k, p, z.shape[1]).reshape(k * p, -1)
    out = decoder(zz, xx.reshape(-1).repeat(k), uu.reshape(-1).repeat(k))
    return out.view(k, nx, nu, -1).permute(0, 3, 1, 2)


def _loss_backward_chunked(decoder, z, pixels, latent_reg: float, chunk: int = 8192) -> None:
    """Gradient of the full-batch loss of :func:`infer_latents` in z, accumulated over pixel chunks: the same sum,
    normalised by the full batch's mask count, but in pieces that stay in a CPU's cache."""
    total = pixels.mask.sum().to(z.dtype).clamp_min(1.0)
    (latent_reg * z.pow(2).sum(1).mean()).backward()
    for i in range(0, len(pixels), chunk):
        s = slice(i, i + chunk)
        ids, local = torch.unique(pixels.eos[s], return_inverse=True)
        err = (decoder(z[ids], pixels.x[s], pixels.u[s], index=local) - pixels.target[s]) ** 2
        ((err * pixels.mask[s].to(z.dtype)).sum() / total).backward()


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
                opt.zero_grad(set_to_none=True)
                if device.type == "cpu":
                    _loss_backward_chunked(decoder, z, pixels, latent_reg)
                else:
                    pred = decoder(z[pixels.eos], pixels.x, pixels.u)
                    loss = masked_mse(pred, pixels.target, pixels.mask) + latent_reg * z.pow(2).sum(1).mean()
                    loss.backward()
                opt.step()
        with torch.no_grad():
            rec = masked_mse(decoder(z[pixels.eos], pixels.x, pixels.u), pixels.target, pixels.mask).item()
    finally:
        for p, f in zip(decoder.parameters(), flags):
            p.requires_grad_(f)
    return z.detach(), rec


def _per_code_se(decoder, z, pixels, chunk: int = 1 << 18) -> tuple[torch.Tensor, torch.Tensor]:
    """Masked squared-error sum and entry count of each code over its own pixels, (n_codes,) each."""
    se = torch.zeros(pixels.n_codes, device=z.device)
    cnt = torch.zeros(pixels.n_codes, device=z.device)
    with torch.no_grad():
        for i in range(0, len(pixels), chunk):
            s = slice(i, i + chunk)
            m = pixels.mask[s].to(z.dtype)
            err = ((decoder(z[pixels.eos[s]], pixels.x[s], pixels.u[s]) - pixels.target[s]) ** 2 * m).sum(1)
            se.index_add_(0, pixels.eos[s], err)
            cnt.index_add_(0, pixels.eos[s], m.sum(1))
    return se, cnt


def _fit_group(job):
    """One group of :func:`infer_latents_multistart` (top level, so that worker processes can run it)."""
    decoder, rep, steps, lr, latent_reg, init = job
    zg, _ = infer_latents(decoder, rep, steps, lr, latent_reg, init=init)
    return (zg, *_per_code_se(decoder, zg, rep))


def infer_latents_multistart(
    decoder: NeuralField,
    pixels,
    bank: torch.Tensor,
    n_starts: int = 4,
    steps: int = 300,
    lr: float = 2e-2,
    latent_reg: float = 1e-4,
    screen: int = 128,
    seed: int = 0,
    max_rows: int = 400_000,
    workers: int = 1,
) -> tuple[torch.Tensor, float, dict]:
    """Codes from several starts: z = 0 and, per EOS, the ``n_starts`` codes of ``bank`` (e.g. the
    learned training codes) that fit a random subset of ``screen`` of its pixels best. Every start is
    refined exactly as in :func:`infer_latents`; per EOS the start with the lowest masked MSE over
    all its pixels is kept. EOS are fitted in groups of at most ``max_rows`` replicated pixels (GPU
    memory). ``workers`` > 1 (CPU only): one EOS per group, fitted by that many single-threaded
    processes. Returns the codes, their MSE over all pixels and which start won."""
    if workers > 1:
        if pixels.target.device.type != "cpu":
            raise ValueError("workers > 1 is for CPU runs")
        max_rows = 1
    device = pixels.target.device
    bank = bank.to(device)
    K, S = pixels.n_codes, n_starts + 1
    g = torch.Generator().manual_seed(seed)
    # screening: each bank code's error on a pixel subset of every EOS
    eos_cpu = pixels.eos.cpu()
    sub = []
    for k in range(K):
        idx = torch.nonzero(eos_cpu == k).squeeze(1)
        sub.append(idx[torch.randperm(len(idx), generator=g)[:screen]])
    sub = torch.cat(sub).to(device)
    se_e, x_s, u_s = pixels.eos[sub], pixels.x[sub], pixels.u[sub]
    t_s, m_s = pixels.target[sub], pixels.mask[sub].to(bank.dtype)
    cnt = torch.zeros(K, device=device).index_add_(0, se_e, m_s.sum(1)).clamp_min(1.0)
    scores = torch.empty(len(bank), K, device=device)
    with torch.no_grad():
        for b in range(len(bank)):
            err = ((decoder(bank[b].expand(len(sub), -1), x_s, u_s) - t_s) ** 2 * m_s).sum(1)
            scores[b] = torch.zeros(K, device=device).index_add_(0, se_e, err) / cnt
    best = torch.topk(scores, n_starts, dim=0, largest=False).indices.T          # (K, n_starts)
    init = torch.cat([torch.zeros(K, 1, bank.shape[1], device=device), bank[best]], 1)   # (K, S, d)
    # all starts of a group of EOS at once (code j*S + s sees the pixels of the group's EOS j); codes are
    # independent, and Adam's per-element steps make the result independent of the grouping
    per_eos = torch.bincount(pixels.eos, minlength=K).cpu()
    groups, cur, rows = [], [], 0
    for k in range(K):
        if cur and rows + int(per_eos[k]) * S > max_rows:
            groups.append(cur)
            cur, rows = [], 0
        cur.append(k)
        rows += int(per_eos[k]) * S
    groups.append(cur)
    z_all = torch.empty(K, S, bank.shape[1], device=device)
    se = torch.empty(K, S, device=device)
    cnt = torch.empty(K, S, device=device)
    def group_job(grp):
        g_t = torch.as_tensor(grp, device=device)
        local = torch.full((K,), -1, dtype=torch.long, device=device)
        local[g_t] = torch.arange(len(grp), device=device)
        sel = local[pixels.eos] >= 0
        e = local[pixels.eos[sel]]
        rep = pixels.__class__(
            eos=(e[:, None] * S + torch.arange(S, device=device)[None]).reshape(-1),
            x=pixels.x[sel].repeat_interleave(S), u=pixels.u[sel].repeat_interleave(S),
            target=pixels.target[sel].repeat_interleave(S, 0), mask=pixels.mask[sel].repeat_interleave(S, 0),
            eos_index=np.repeat(np.asarray(pixels.eos_index)[grp], S))
        return decoder, rep, steps, lr, latent_reg, init[g_t].reshape(len(grp) * S, -1)

    def store(results):
        for grp, (zg, s_, c_) in zip(groups, results):
            g_t = torch.as_tensor(grp, device=device)
            z_all[g_t], se[g_t], cnt[g_t] = zg.reshape(len(grp), S, -1), s_.reshape(len(grp), S), c_.reshape(len(grp), S)

    if workers > 1:
        import multiprocessing as mp
        with mp.get_context("spawn").Pool(workers, initializer=torch.set_num_threads, initargs=(1,)) as pool:
            store(pool.imap(_fit_group, map(group_job, groups)))
    else:
        store(map(_fit_group, map(group_job, groups)))
    z_all, se, cnt = z_all.reshape(K * S, -1), se.reshape(-1), cnt.reshape(-1)
    mse = (se / cnt.clamp_min(1.0)).reshape(K, S)
    win = mse.argmin(1)
    z = z_all.reshape(K, S, -1)[torch.arange(K, device=device), win]
    se_w, cnt_w = se.reshape(K, S)[torch.arange(K, device=device), win], cnt.reshape(K, S)[:, 0]
    rec = float(se_w.sum() / cnt_w.sum().clamp_min(1.0))         # as infer_latents: over all masked entries
    info = {"winner_counts": torch.bincount(win, minlength=S).tolist(),
            "mse_zero_start": float(mse[:, 0].mean()), "mse_best": float(mse.min(1).values.mean())}
    return z, rec, info
