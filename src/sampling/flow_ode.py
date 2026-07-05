"""ODE de Flow Matching: dx/dt = u_theta(x, t), t: 0 -> 1 (base -> datos)."""
from __future__ import annotations

import torch

from .integrators import INTEGRATORS


@torch.no_grad()
def sample_flow_ode(
    model: torch.nn.Module,
    n_samples: int,
    steps: int,
    integrator: str = "euler",
    device: str = "cpu",
    generator: torch.Generator | None = None,
    x_init: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Devuelve (muestras, trayectoria (steps+1, n, 2), ts). Base: N(0, I)."""
    if integrator not in ("euler", "heun"):
        raise ValueError("flow_ode requiere integrator euler o heun")
    ts = torch.linspace(0.0, 1.0, steps + 1, device=device)
    if x_init is None:
        x = torch.randn(n_samples, 2, device=device, generator=generator)
    else:
        x = x_init.clone()

    def drift(xt: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return model(xt, t)

    traj = INTEGRATORS[integrator](drift, x, ts)
    return traj[-1], traj, ts
