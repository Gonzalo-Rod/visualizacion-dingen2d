"""VE-SDE (Variance Exploding, SMLD/NCSN continuo).

dx = sqrt(d[sigma^2(t)]/dt) dw,  sigma(t) = sigma_min (sigma_max/sigma_min)^t
Kernel: alpha_t = 1,  sigma_t = sigma(t) (con sigma(0) ~ sigma_min ~ 0).
"""
from __future__ import annotations

import math

import torch

from .base import SDE, _expand


class VESDE(SDE):
    def __init__(self, sigma_min: float = 0.01, sigma_max: float = 5.0, T: float = 1.0, eps_t: float = 1e-3):
        super().__init__(T=T, eps_t=eps_t)
        self.sigma_min = sigma_min
        self.sigma_max = sigma_max
        self._log_ratio = math.log(sigma_max / sigma_min)

    def sigma(self, t: torch.Tensor) -> torch.Tensor:
        return self.sigma_min * (self.sigma_max / self.sigma_min) ** t

    def f(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return torch.zeros_like(x)

    def g(self, t: torch.Tensor) -> torch.Tensor:
        # g(t)^2 = d sigma^2(t) / dt = 2 log(smax/smin) sigma(t)^2
        return _expand(self.sigma(t) * math.sqrt(2.0 * self._log_ratio))

    def marginal_coeffs(self, t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        alpha = torch.ones_like(_expand(t))
        sigma = self._clamp_sigma(_expand(self.sigma(t)))
        return alpha, sigma

    def prior_sample(self, n: int, device: str = "cpu", generator: torch.Generator | None = None) -> torch.Tensor:
        return self.sigma_max * torch.randn(n, 2, device=device, generator=generator)
