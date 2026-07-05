"""Pérdidas: DSM (eps / v) y Flow Matching con path condicional lineal."""
from __future__ import annotations

import torch

from ..models import parametrizations as P
from ..sde.base import SDE


def _uniform_t(n: int, lo: float, hi: float, device) -> torch.Tensor:
    return torch.rand(n, device=device) * (hi - lo) + lo


def dsm_loss(model: torch.nn.Module, sde: SDE, x0: torch.Tensor, param: str = "eps") -> torch.Tensor:
    """Denoising score matching con target eps o v.

    t ~ U(eps_t, T); x_t = alpha x0 + sigma eps; MSE contra el target.
    """
    t = _uniform_t(x0.shape[0], sde.eps_t, sde.T, x0.device)
    x_t, eps = sde.perturb(x0, t)
    alpha, sigma = sde.marginal_coeffs(t)
    if param == "eps":
        target = eps
    elif param == "v":
        target = alpha * eps - sigma * x0
    else:
        raise ValueError(f"param={param!r} debe ser 'eps' o 'v'")
    pred = model(x_t, t)
    return torch.mean((pred - target) ** 2)


def flow_matching_loss(model: torch.nn.Module, x1: torch.Tensor) -> torch.Tensor:
    """Conditional Flow Matching con interpolación lineal (OT condicional).

    x0 ~ N(0, I) (base), x1 ~ datos; x_t = (1-t) x0 + t x1; target u = x1 - x0.
    """
    x0 = torch.randn_like(x1)
    t = torch.rand(x1.shape[0], device=x1.device)
    x_t = (1.0 - t).reshape(-1, 1) * x0 + t.reshape(-1, 1) * x1
    target = P.flow_matching_target(x0, x1)
    pred = model(x_t, t)
    return torch.mean((pred - target) ** 2)
