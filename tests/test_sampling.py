"""Shapes de integradores/samplers y combinaciones sampler-integrador."""
import pytest
import torch

from src.config import ModelConfig, SDEConfig
from src.models.mlp import build_model
from src.models.parametrizations import make_score_fn
from src.sampling.flow_ode import sample_flow_ode
from src.sampling.integrators import check_combination, euler, euler_maruyama, heun
from src.sampling.pf_ode import sample_pf_ode
from src.sampling.reverse_sde import sample_reverse_sde
from src.sde.base import get_sde
from src.utils.seed import torch_generator

SDE_CFG = SDEConfig()


def _model():
    torch.manual_seed(0)
    return build_model(ModelConfig(hidden_dim=32, n_layers=2, time_embed_dim=16))


def test_integrators_shapes_and_endpoint():
    drift = lambda x, t: -x
    x0 = torch.ones(5, 2)
    ts = torch.linspace(0, 1, 11)
    for integ in (euler, heun):
        traj = integ(drift, x0, ts)
        assert traj.shape == (11, 5, 2)
        assert torch.equal(traj[0], x0)
    traj = euler_maruyama(drift, lambda t: torch.zeros(5, 1), x0, ts, generator=torch_generator(0))
    # sin difusión, EM == Euler
    assert torch.allclose(traj, euler(drift, x0, ts), atol=1e-6)


def test_heun_more_accurate_than_euler():
    """dx/dt = -x, x(1) = e^-1: Heun (2º orden) debe superar a Euler."""
    drift = lambda x, t: -x
    x0 = torch.ones(1, 2)
    ts = torch.linspace(0, 1, 11)
    exact = torch.exp(torch.tensor(-1.0))
    err_e = (euler(drift, x0, ts)[-1] - exact).abs().max()
    err_h = (heun(drift, x0, ts)[-1] - exact).abs().max()
    assert err_h < err_e


@pytest.mark.parametrize("sde_name", ["vp", "ve", "subvp"])
def test_samplers_shapes(sde_name):
    sde = get_sde(sde_name, SDE_CFG)
    model = _model()
    score_fn = make_score_fn(model, "eps_pred", sde)
    n, steps = 16, 8
    x, traj, ts = sample_reverse_sde(sde, score_fn, n, steps, generator=torch_generator(1))
    assert x.shape == (n, 2) and traj.shape == (steps + 1, n, 2) and len(ts) == steps + 1
    x, traj, ts = sample_pf_ode(sde, score_fn, n, steps, integrator="heun", generator=torch_generator(1))
    assert x.shape == (n, 2) and traj.shape == (steps + 1, n, 2)
    assert ts[0] == SDE_CFG.T and abs(ts[-1] - SDE_CFG.eps_t) < 1e-6


def test_flow_ode_shapes():
    model = _model()
    x, traj, ts = sample_flow_ode(model, 16, 8, generator=torch_generator(2))
    assert x.shape == (16, 2) and traj.shape == (9, 16, 2)
    assert ts[0] == 0.0 and ts[-1] == 1.0


def test_shared_seeds_give_same_init():
    """Reverse-SDE y PF-ODE deben poder partir de las mismas semillas."""
    sde = get_sde("vp", SDE_CFG)
    a = sde.prior_sample(32, generator=torch_generator(42))
    b = sde.prior_sample(32, generator=torch_generator(42))
    assert torch.equal(a, b)


def test_combination_rules():
    check_combination("reverse_sde", "euler_maruyama")
    check_combination("pf_ode", "heun")
    check_combination("flow_ode", "euler")
    with pytest.raises(ValueError):
        check_combination("reverse_sde", "euler")
    with pytest.raises(ValueError):
        check_combination("pf_ode", "euler_maruyama")
