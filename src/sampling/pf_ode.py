"""Probability Flow ODE: dx/dt = f(x,t) - 1/2 g^2(t) score(x,t) (t: T -> eps_t).

Determinista; comparte marginales con el reverse-SDE del mismo modelo.
"""
from __future__ import annotations

import torch

from ..models.parametrizations import ScoreFn
from ..sde.base import SDE
from .integrators import INTEGRATORS


@torch.no_grad()
def sample_pf_ode(
    sde: SDE,
    score_fn: ScoreFn,
    n_samples: int,
    steps: int,
    integrator: str = "heun",
    device: str = "cpu",
    generator: torch.Generator | None = None,
    x_init: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Devuelve (muestras, trayectoria (steps+1, n, 2), ts)."""
    if integrator not in ("euler", "heun"):
        raise ValueError("pf_ode requiere integrator euler o heun")
    ts = torch.linspace(sde.T, sde.eps_t, steps + 1, device=device)
    x = sde.prior_sample(n_samples, device=device, generator=generator) if x_init is None else x_init.clone()

    def drift(xt: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        g2 = sde.g(t) ** 2
        return sde.f(xt, t) - 0.5 * g2 * score_fn(xt, t)

    traj = INTEGRATORS[integrator](drift, x, ts)
    return traj[-1], traj, ts
