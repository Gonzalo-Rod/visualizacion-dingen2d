"""Interfaz SDE forward: dx = f(x,t) dt + g(t) dw.

Cada subclase define el drift `f`, la difusión `g`, el perturbation kernel
p_t(x|x_0) = N(alpha_t * x_0, sigma_t^2 I) en forma cerrada, y el prior en t=T.
"""
from __future__ import annotations

from abc import ABC, abstractmethod

import torch

_SIGMA_FLOOR = 1e-5  # clamp numérico para t -> 0


def _expand(t: torch.Tensor) -> torch.Tensor:
    """(batch,) -> (batch, 1) para broadcasting sobre coordenadas."""
    return t.reshape(-1, 1)


class SDE(ABC):
    """SDE forward con kernel afín x_t = alpha_t x_0 + sigma_t eps."""

    def __init__(self, T: float = 1.0, eps_t: float = 1e-3):
        self.T = T
        self.eps_t = eps_t

    @abstractmethod
    def f(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """Drift f(x, t); x: (n, 2), t: (n,)."""

    @abstractmethod
    def g(self, t: torch.Tensor) -> torch.Tensor:
        """Coeficiente de difusión g(t); devuelve (n, 1)."""

    @abstractmethod
    def marginal_coeffs(self, t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(alpha_t, sigma_t) del kernel p_t(x|x_0), cada uno (n, 1)."""

    @abstractmethod
    def prior_sample(
        self, n: int, device: str = "cpu", generator: torch.Generator | None = None
    ) -> torch.Tensor:
        """Muestras del prior p_T (n, 2)."""

    def marginal_prob(self, x0: torch.Tensor, t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Media y desviación de p_t(x|x_0)."""
        alpha, sigma = self.marginal_coeffs(t)
        return alpha * x0, sigma

    def perturb(
        self, x0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Muestrea x_t ~ p_t(x|x_0). Devuelve (x_t, eps)."""
        if noise is None:
            noise = torch.randn_like(x0)
        mean, sigma = self.marginal_prob(x0, t)
        return mean + sigma * noise, noise

    def _clamp_sigma(self, sigma: torch.Tensor) -> torch.Tensor:
        return sigma.clamp_min(_SIGMA_FLOOR)


def get_sde(name: str, cfg) -> SDE:
    """Construye un SDE desde SDEConfig."""
    from .subvp import SubVPSDE
    from .ve import VESDE
    from .vp import VPSDE

    common = dict(T=cfg.T, eps_t=cfg.eps_t)
    if name == "vp":
        return VPSDE(beta_min=cfg.beta_min, beta_max=cfg.beta_max, **common)
    if name == "ve":
        return VESDE(sigma_min=cfg.sigma_min, sigma_max=cfg.sigma_max, **common)
    if name == "subvp":
        return SubVPSDE(beta_min=cfg.beta_min, beta_max=cfg.beta_max, **common)
    raise ValueError(f"SDE desconocido: {name!r}")
