"""Verificación numérica de los marginales de VP / VE / sub-VP.

Simula el SDE forward con Euler-Maruyama a paso fino y compara media y
desviación empíricas contra el perturbation kernel en forma cerrada.
"""
import pytest
import torch

from src.config import SDEConfig
from src.sampling.integrators import euler_maruyama
from src.sde.base import get_sde
from src.utils.seed import torch_generator

CFG = SDEConfig()


@pytest.mark.parametrize("name", ["vp", "ve", "subvp"])
def test_marginal_matches_simulation(name):
    sde = get_sde(name, CFG)
    n = 20000
    x0 = torch.tensor([1.5, -0.5]).repeat(n, 1)  # punto fijo => kernel exacto
    ts = torch.linspace(0.0, 0.6, 601)
    g = torch_generator(0)
    traj = euler_maruyama(sde.f, sde.g, x0, ts, generator=g)
    x_end = traj[-1]

    t_end = ts[-1].expand(n)
    mean, sigma = sde.marginal_prob(x0, t_end)
    emp_mean = x_end.mean(dim=0)
    emp_std = x_end.std(dim=0)

    assert torch.allclose(emp_mean, mean[0], atol=0.05), f"{name}: media {emp_mean} vs {mean[0]}"
    assert torch.allclose(emp_std, sigma[0].expand(2), rtol=0.06, atol=0.02), (
        f"{name}: std {emp_std} vs {sigma[0]}"
    )


@pytest.mark.parametrize("name", ["vp", "ve", "subvp"])
def test_sigma_clamped_near_zero(name):
    """t -> 0: sigma no colapsa a 0 (estabilidad numérica)."""
    sde = get_sde(name, CFG)
    _, sigma = sde.marginal_coeffs(torch.zeros(4))
    assert (sigma > 0).all()


def test_vp_variance_preserving():
    """VP: alpha^2 + sigma^2 = 1 para todo t."""
    sde = get_sde("vp", CFG)
    t = torch.linspace(CFG.eps_t, CFG.T, 50)
    alpha, sigma = sde.marginal_coeffs(t)
    assert torch.allclose(alpha**2 + sigma**2, torch.ones_like(alpha), atol=1e-4)


def test_subvp_below_vp():
    """sub-VP: sigma_subvp = 1 - alpha^2 <= sigma_vp = sqrt(1 - alpha^2)."""
    vp = get_sde("vp", CFG)
    subvp = get_sde("subvp", CFG)
    t = torch.linspace(0.05, CFG.T, 50)
    _, s_vp = vp.marginal_coeffs(t)
    _, s_sub = subvp.marginal_coeffs(t)
    assert (s_sub <= s_vp + 1e-6).all()


def test_prior_shapes():
    for name in ("vp", "ve", "subvp"):
        sde = get_sde(name, CFG)
        x = sde.prior_sample(17, generator=torch_generator(0))
        assert x.shape == (17, 2)
