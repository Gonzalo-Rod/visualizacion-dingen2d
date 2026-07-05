"""Integradores numéricos genéricos sobre un t-grid dado.

Todos devuelven la trayectoria completa (len(ts), n, 2), incluyendo el
estado inicial, para poder reutilizarla en las animaciones sin recomputar.
"""
from __future__ import annotations

from typing import Callable

import torch

DriftFn = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
DiffusionFn = Callable[[torch.Tensor], torch.Tensor]


def _t_batch(t: torch.Tensor, n: int) -> torch.Tensor:
    return t.expand(n)


@torch.no_grad()
def euler(drift: DriftFn, x0: torch.Tensor, ts: torch.Tensor) -> torch.Tensor:
    """Euler explícito para ODE dx/dt = drift(x, t)."""
    x = x0.clone()
    traj = [x.clone()]
    for i in range(len(ts) - 1):
        t, dt = ts[i], ts[i + 1] - ts[i]
        x = x + drift(x, _t_batch(t, x.shape[0])) * dt
        traj.append(x.clone())
    return torch.stack(traj)


@torch.no_grad()
def heun(drift: DriftFn, x0: torch.Tensor, ts: torch.Tensor) -> torch.Tensor:
    """Heun (2º orden): promedio de pendientes en t y t+dt."""
    x = x0.clone()
    traj = [x.clone()]
    for i in range(len(ts) - 1):
        t, t_next = ts[i], ts[i + 1]
        dt = t_next - t
        n = x.shape[0]
        d1 = drift(x, _t_batch(t, n))
        x_pred = x + d1 * dt
        d2 = drift(x_pred, _t_batch(t_next, n))
        x = x + 0.5 * (d1 + d2) * dt
        traj.append(x.clone())
    return torch.stack(traj)


@torch.no_grad()
def euler_maruyama(
    drift: DriftFn,
    diffusion: DiffusionFn,
    x0: torch.Tensor,
    ts: torch.Tensor,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Euler-Maruyama para SDE dx = drift dt + diffusion dW.

    Funciona con t-grid creciente (forward) o decreciente (reverse);
    el ruido escala con sqrt(|dt|).
    """
    x = x0.clone()
    traj = [x.clone()]
    for i in range(len(ts) - 1):
        t, dt = ts[i], ts[i + 1] - ts[i]
        n = x.shape[0]
        z = torch.randn(x.shape, device=x.device, generator=generator)
        g = diffusion(_t_batch(t, n))
        x = x + drift(x, _t_batch(t, n)) * dt + g * dt.abs().sqrt() * z
        traj.append(x.clone())
    return torch.stack(traj)


INTEGRATORS = {"euler": euler, "heun": heun, "euler_maruyama": euler_maruyama}


def check_combination(sampler: str, integrator: str) -> None:
    """Valida combinaciones coherentes sampler-integrador."""
    ode_samplers = ("pf_ode", "flow_ode")
    if sampler == "reverse_sde" and integrator != "euler_maruyama":
        raise ValueError("reverse_sde es estocástico: usa integrator=euler_maruyama")
    if sampler in ode_samplers and integrator == "euler_maruyama":
        raise ValueError(f"{sampler} es determinista: usa integrator=euler o heun")
