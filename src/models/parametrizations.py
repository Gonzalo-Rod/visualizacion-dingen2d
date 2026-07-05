"""Conversiones entre parametrizaciones: score <-> eps <-> v, y target de FM.

Convención del kernel afín: x_t = alpha_t x_0 + sigma_t eps, con
v := alpha_t eps - sigma_t x_0. Las fórmulas generales usan (alpha^2 + sigma^2)
para que también valgan fuera de VP (donde alpha^2 + sigma^2 = 1).
"""
from __future__ import annotations

from typing import Callable

import torch

ScoreFn = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]


def eps_to_score(eps: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    """score = grad log p_t(x_t | x_0) = -eps / sigma."""
    return -eps / sigma


def score_to_eps(score: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    return -sigma * score


def eps_to_x0(eps: torch.Tensor, x_t: torch.Tensor, alpha: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    return (x_t - sigma * eps) / alpha


def eps_to_v(eps: torch.Tensor, x_t: torch.Tensor, alpha: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    """v = alpha eps - sigma x0, con x0 despejado de x_t."""
    x0 = eps_to_x0(eps, x_t, alpha, sigma)
    return alpha * eps - sigma * x0


def v_to_eps(v: torch.Tensor, x_t: torch.Tensor, alpha: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    """alpha v + sigma x_t = (alpha^2 + sigma^2) eps."""
    return (alpha * v + sigma * x_t) / (alpha**2 + sigma**2)


def v_to_x0(v: torch.Tensor, x_t: torch.Tensor, alpha: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    """alpha x_t - sigma v = (alpha^2 + sigma^2) x0."""
    return (alpha * x_t - sigma * v) / (alpha**2 + sigma**2)


def v_to_score(v: torch.Tensor, x_t: torch.Tensor, alpha: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    return eps_to_score(v_to_eps(v, x_t, alpha, sigma), sigma)


def flow_matching_target(x0: torch.Tensor, x1: torch.Tensor) -> torch.Tensor:
    """Path condicional lineal x_t = (1-t) x0 + t x1 => u = x1 - x0."""
    return x1 - x0


def make_score_fn(model: torch.nn.Module, model_name: str, sde) -> ScoreFn:
    """score(x, t) a partir de un modelo eps_pred o v_pred y su SDE.

    Permite reutilizar el mismo modelo entrenado en reverse-SDE y PF-ODE.
    """
    if model_name not in ("eps_pred", "v_pred"):
        raise ValueError(f"No hay score para model={model_name!r} (flow matching no es un score model)")

    def score_fn(x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        alpha, sigma = sde.marginal_coeffs(t)
        out = model(x, t)
        if model_name == "eps_pred":
            return eps_to_score(out, sigma)
        return v_to_score(out, x, alpha, sigma)

    return score_fn
