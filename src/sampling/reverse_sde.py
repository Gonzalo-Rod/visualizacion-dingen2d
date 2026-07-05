"""Reverse-time SDE: dx = [f(x,t) - g^2(t) score(x,t)] dt + g(t) dw̄ (t: T -> eps_t)."""
from __future__ import annotations

import torch

from ..models.parametrizations import ScoreFn
from ..sde.base import SDE
from .integrators import euler_maruyama


@torch.no_grad()
def sample_reverse_sde(
    sde: SDE,
    score_fn: ScoreFn,
    n_samples: int,
    steps: int,
    device: str = "cpu",
    generator: torch.Generator | None = None,
    x_init: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Devuelve (muestras, trayectoria (steps+1, n, 2), ts)."""
    ts = torch.linspace(sde.T, sde.eps_t, steps + 1, device=device)
    x = sde.prior_sample(n_samples, device=device, generator=generator) if x_init is None else x_init.clone()

    def drift(xt: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        g2 = sde.g(t) ** 2
        return sde.f(xt, t) - g2 * score_fn(xt, t)

    def diffusion(t: torch.Tensor) -> torch.Tensor:
        return sde.g(t)

    traj = euler_maruyama(drift, diffusion, x, ts, generator=generator)
    return traj[-1], traj, ts
