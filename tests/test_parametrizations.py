"""Test analítico de las conversiones score <-> eps <-> v (VP y sub-VP)."""
import pytest
import torch

from src.config import SDEConfig
from src.models import parametrizations as P
from src.sde.base import get_sde

CFG = SDEConfig()


@pytest.mark.parametrize("name", ["vp", "subvp", "ve"])
def test_roundtrips_analytic(name):
    torch.manual_seed(0)
    sde = get_sde(name, CFG)
    n = 256
    # float64: con sigma pequeño (t -> 0) float32 sufre cancelación numérica.
    x0 = (torch.randn(n, 2) * 1.5).double()
    t = (torch.rand(n) * (CFG.T - CFG.eps_t) + CFG.eps_t).double()
    eps = torch.randn(n, 2).double()
    alpha, sigma = sde.marginal_coeffs(t)
    x_t = alpha * x0 + sigma * eps

    # eps -> v -> eps
    v = P.eps_to_v(eps, x_t, alpha, sigma)
    assert torch.allclose(P.v_to_eps(v, x_t, alpha, sigma), eps, atol=1e-4)

    # definición directa de v con el x0 verdadero
    assert torch.allclose(v, alpha * eps - sigma * x0, atol=1e-4)

    # v -> x0
    assert torch.allclose(P.v_to_x0(v, x_t, alpha, sigma), x0, atol=1e-4)

    # eps -> x0
    assert torch.allclose(P.eps_to_x0(eps, x_t, alpha, sigma), x0, atol=1e-4)

    # score <-> eps
    score = P.eps_to_score(eps, sigma)
    assert torch.allclose(P.score_to_eps(score, sigma), eps, atol=1e-5)
    # score del kernel gaussiano: -(x_t - alpha x0) / sigma^2
    assert torch.allclose(score, -(x_t - alpha * x0) / sigma**2, atol=1e-4)

    # v -> score consistente
    assert torch.allclose(P.v_to_score(v, x_t, alpha, sigma), score, atol=1e-3)


def test_flow_matching_target():
    x0 = torch.randn(10, 2)
    x1 = torch.randn(10, 2)
    assert torch.equal(P.flow_matching_target(x0, x1), x1 - x0)


def test_make_score_fn_shapes():
    from src.config import ModelConfig
    from src.models.mlp import build_model

    sde = get_sde("vp", CFG)
    model = build_model(ModelConfig(hidden_dim=32, n_layers=2, time_embed_dim=16))
    for name in ("eps_pred", "v_pred"):
        fn = P.make_score_fn(model, name, sde)
        out = fn(torch.randn(8, 2), torch.rand(8) * 0.9 + 0.05)
        assert out.shape == (8, 2)
    with pytest.raises(ValueError):
        P.make_score_fn(model, "flow_matching", sde)
