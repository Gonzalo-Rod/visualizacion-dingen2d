"""Evaluación de campos vectoriales (score / velocidad) sobre una grilla."""
from __future__ import annotations

from typing import Callable

import numpy as np
import torch


def make_grid(xlim, ylim, n: int) -> tuple[torch.Tensor, np.ndarray, np.ndarray]:
    """Grilla regular n x n. Devuelve (puntos (n^2, 2), X, Y)."""
    xs = np.linspace(xlim[0], xlim[1], n)
    ys = np.linspace(ylim[0], ylim[1], n)
    X, Y = np.meshgrid(xs, ys)
    pts = torch.tensor(np.stack([X.ravel(), Y.ravel()], axis=1), dtype=torch.float32)
    return pts, X, Y


@torch.no_grad()
def eval_field(
    fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    grid_pts: torch.Tensor,
    t_val: float,
    device: str = "cpu",
) -> np.ndarray:
    """Evalúa fn(x, t) en la grilla para un t escalar. Devuelve (n^2, 2)."""
    t = torch.full((grid_pts.shape[0],), float(t_val), device=device)
    return fn(grid_pts.to(device), t).cpu().numpy()


def normalize_arrows(V: np.ndarray, length: float = 0.55) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Flechas de longitud fija coloreadas por log-magnitud (el score varía
    en órdenes de magnitud con t; la dirección es lo informativo)."""
    mag = np.linalg.norm(V, axis=1)
    unit = V / (mag[:, None] + 1e-9)
    return unit[:, 0] * length, unit[:, 1] * length, np.log10(mag + 1e-6)
