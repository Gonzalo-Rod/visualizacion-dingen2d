"""sub-VP SDE (Song et al. 2021).

dx = -1/2 beta(t) x dt + sqrt(beta(t) (1 - e^{-2 int_0^t beta})) dw
Kernel: alpha_t = exp(-1/2 int beta),  sigma_t = 1 - alpha_t^2  (<= VP: por eso "sub").
"""
from __future__ import annotations

import torch

from .base import SDE, _expand


class SubVPSDE(SDE):
    def __init__(self, beta_min: float = 0.1, beta_max: float = 20.0, T: float = 1.0, eps_t: float = 1e-3):
        super().__init__(T=T, eps_t=eps_t)
        self.beta_min = beta_min
        self.beta_max = beta_max

    def beta(self, t: torch.Tensor) -> torch.Tensor:
        return self.beta_min + t * (self.beta_max - self.beta_min)

    def _int_beta(self, t: torch.Tensor) -> torch.Tensor:
        return self.beta_min * t + 0.5 * (self.beta_max - self.beta_min) * t**2

    def f(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return -0.5 * _expand(self.beta(t)) * x

    def g(self, t: torch.Tensor) -> torch.Tensor:
        discount = 1.0 - torch.exp(-2.0 * self._int_beta(t))
        return _expand(torch.sqrt(self.beta(t) * discount.clamp_min(1e-12)))

    def marginal_coeffs(self, t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        log_alpha = -0.5 * self._int_beta(t)
        alpha = torch.exp(_expand(log_alpha))
        sigma = self._clamp_sigma(1.0 - alpha**2)
        return alpha, sigma

    def prior_sample(self, n: int, device: str = "cpu", generator: torch.Generator | None = None) -> torch.Tensor:
        return torch.randn(n, 2, device=device, generator=generator)
