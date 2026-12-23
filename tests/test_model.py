import numpy as np
import pytest
import torch

from src.data.frames import ChannelNormalizer, make_pixel_set
from src.models.neural_field import AutoDecoder, NeuralField, decode_grid, infer_latents, masked_mse


@pytest.mark.parametrize("latent_dim", [1, 3, 8])
def test_shapes(latent_dim):
    torch.manual_seed(0)
    m = AutoDecoder(n_codes=5, n_channels=9, latent_dim=latent_dim, hidden=16, n_layers=3)
    eos = torch.tensor([0, 1, 4, 4])
    x, u = torch.tensor([0.3, 0.7, 1.0, 1.3]), torch.tensor([0.0, 0.5, 0.9, 1.0])
    assert m(eos, x, u).shape == (4, 9)
    z = torch.randn(latent_dim)  # a single code broadcasts over all points
    assert m.decoder(z, x, u).shape == (4, 9)
    xs, us = torch.linspace(0.3, 1.3, 6), torch.linspace(0, 1, 5)
    grid = decode_grid(m.decoder, m.codes.weight[:2], xs, us)
    assert grid.shape == (2, 9, 6, 5)
    pt = m.decoder(m.codes.weight[1], xs[3:4], us[2:3])
    torch.testing.assert_close(grid[1, :, 3, 2], pt[0])


def test_masked_mse_ignores_masked():
    pred, target = torch.zeros(3, 2), torch.tensor([[1.0, 100.0], [1.0, -7.0], [1.0, 3.0]])
    mask = torch.tensor([[True, False], [True, False], [True, False]])
    assert masked_mse(pred, target, mask).item() == pytest.approx(1.0)


def test_autograd_wrt_x_u_z():
    torch.manual_seed(0)
    f = NeuralField(latent_dim=3, n_channels=4, hidden=16, n_layers=3)
    z = torch.randn(7, 3, requires_grad=True)
    x = torch.linspace(0.35, 1.25, 7).requires_grad_(True)
    u = torch.linspace(0.05, 0.95, 7).requires_grad_(True)
    out = f(z, x, u)
    gx, gu, gz = torch.autograd.grad(out[:, 0].sum(), (x, u, z), create_graph=True)
    for g in (gx, gu, gz):
        assert torch.isfinite(g).all() and g.abs().sum() > 0
    # smooth activations -> second derivatives exist too (e.g. for gradients of Jacobian-based scores)
    (gxx,) = torch.autograd.grad(gx.sum(), x)
    assert torch.isfinite(gxx).all() and gxx.abs().sum() > 0
    # analytic gradients agree with finite differences (double precision)
    f64 = f.double()
    args = (z.detach().double()[:3].requires_grad_(), x.detach().double()[:3].requires_grad_(),
            u.detach().double()[:3].requires_grad_())
    assert torch.autograd.gradcheck(lambda a, b, c: f64(a, b, c), args, eps=1e-6, atol=1e-5)


def test_overfit_one_eos(data):
    torch.manual_seed(0)
    norm = ChannelNormalizer.fit(data)
    ps = make_pixel_set(data, norm, data.indices("train")[:1])
    m = AutoDecoder(n_codes=1, n_channels=data.n_channels, latent_dim=2, hidden=64, n_layers=3,
                    x_range=(data.x[0], data.x[-1]))
    opt = torch.optim.Adam(m.parameters(), lr=3e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 1500)
    for _ in range(1500):
        loss = masked_mse(m(ps.eos, ps.x, ps.u), ps.target, ps.mask)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    assert loss.item() < 1e-4, loss.item()


def test_infer_latents_freezes_decoder_and_is_deterministic(data):
    torch.manual_seed(0)
    norm = ChannelNormalizer.fit(data)
    ps = make_pixel_set(data, norm, data.indices("val"))
    m = AutoDecoder(n_codes=3, n_channels=data.n_channels, latent_dim=2, hidden=16, n_layers=2)
    before = [p.detach().clone() for p in m.decoder.parameters()]
    z1, l1 = infer_latents(m.decoder, ps, steps=20)
    z2, l2 = infer_latents(m.decoder, ps, steps=20)
    assert z1.shape == (ps.n_codes, 2) and np.isfinite(l1)
    torch.testing.assert_close(z1, z2)
    assert l1 == l2
    for p, b in zip(m.decoder.parameters(), before):
        assert p.requires_grad and torch.equal(p, b) and p.grad is None


def test_film_once_per_code_and_chunked_code_fit_are_the_same_function():
    """The CPU path (FiLM factors once per code, code fits accumulated over pixel chunks) gives the values and
    gradients of the plain forward pass, for the training step and for the code fits."""
    from src.data.frames import PixelSet
    from src.models.neural_field import _loss_backward_chunked, masked_mse
    torch.manual_seed(0)
    K, P = 20, 600
    m = AutoDecoder(n_codes=K, n_channels=5, latent_dim=4, hidden=32, n_layers=4, n_freqs=3, film_hidden=16).double()
    with torch.no_grad():
        m.decoder.film[-1].bias.normal_(0, 0.1)
    eos = torch.sort(torch.randint(0, K, (P,)))[0]
    px = PixelSet(eos=eos, x=torch.rand(P).double() * 0.9 + 0.35, u=torch.rand(P).double(),
                  target=torch.randn(P, 5).double(), mask=torch.rand(P, 5) > 0.2, eos_index=np.arange(K))
    plain = m.decoder(m.codes(eos), px.x, px.u)
    assert torch.allclose(m(eos, px.x, px.u), plain, atol=1e-13)                 # P > K: the per-code path

    def grads(pred):
        m.zero_grad()
        masked_mse(pred, px.target, px.mask).backward()
        return torch.cat([p.grad.flatten() for p in m.parameters()])
    g0, g1 = grads(m.decoder(m.codes(eos), px.x, px.u)), grads(m(eos, px.x, px.u))
    assert g0.norm() > 0 and (g0 - g1).norm() < 1e-12 * g0.norm()
    z = torch.randn(K, 4).double().requires_grad_(True)
    (masked_mse(m.decoder(z[eos], px.x, px.u), px.target, px.mask) + 1e-3 * z.pow(2).sum(1).mean()).backward()
    a, z.grad = z.grad.clone(), None
    _loss_backward_chunked(m.decoder, z, px, 1e-3, chunk=70)
    assert (a - z.grad).norm() < 1e-12 * a.norm()


def test_multistart_code_fits_in_worker_processes_match_the_serial_fit():
    """One EOS per single-threaded process gives the codes, errors and winners of the same groups fitted in turn;
    with equal star counts per EOS (as in the frames) also those of all EOSs fitted together."""
    from src.data.frames import PixelSet
    from src.models.neural_field import infer_latents_multistart
    torch.manual_seed(1)
    K, P = 5, 400
    dec = NeuralField(3, 4, hidden=16, n_layers=3, n_freqs=2, film_hidden=8)
    bank = torch.randn(12, 3)
    eos = torch.arange(K).repeat_interleave(P // K)
    x, u = torch.rand(P) * 0.9 + 0.35, torch.rand(P)
    with torch.no_grad():
        target = dec(torch.randn(K, 3)[eos], x, u)
    px = PixelSet(eos=eos, x=x, u=u, target=target, mask=torch.ones(P, 4, dtype=torch.bool), eos_index=np.arange(K))
    kw = dict(steps=60, screen=32)
    z0, r0, i0 = infer_latents_multistart(dec, px, bank, 2, max_rows=1, **kw)
    z1, r1, i1 = infer_latents_multistart(dec, px, bank, 2, workers=2, **kw)
    z2, r2, i2 = infer_latents_multistart(dec, px, bank, 2, **kw)
    assert torch.allclose(z0, z1, atol=1e-5) and abs(r0 - r1) < 1e-5 * r0
    assert torch.allclose(z2, z1, atol=1e-3) and abs(r2 - r1) < 1e-3 * r2
    assert i0["winner_counts"] == i1["winner_counts"] == i2["winner_counts"]
