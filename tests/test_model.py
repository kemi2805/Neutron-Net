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
