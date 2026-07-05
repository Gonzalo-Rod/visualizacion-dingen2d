"""Catálogo de distribuciones sintéticas 2D.

Cada distribución expone `sample(n, seed)` y devuelve un tensor `(n, 2)`
float32 normalizado a una escala espacial común (aprox. dentro de [-3.5, 3.5]).
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import torch

_SamplerFn = Callable[[int, np.random.Generator], np.ndarray]


class Distribution2D:
    """Distribución 2D muestreable y reproducible."""

    def __init__(self, name: str, fn: _SamplerFn):
        self.name = name
        self._fn = fn

    def sample(self, n: int, seed: int | None = None) -> torch.Tensor:
        rng = np.random.default_rng(seed)
        pts = self._fn(n, rng).astype(np.float32)
        return torch.from_numpy(pts)


def _two_moons(n: int, rng: np.random.Generator) -> np.ndarray:
    n_up = n // 2
    n_dn = n - n_up
    th_up = rng.uniform(0.0, np.pi, n_up)
    th_dn = rng.uniform(0.0, np.pi, n_dn)
    up = np.stack([np.cos(th_up), np.sin(th_up)], axis=1)
    dn = np.stack([1.0 - np.cos(th_dn), -np.sin(th_dn) + 0.5], axis=1)
    pts = np.concatenate([up, dn], axis=0)
    pts -= np.array([0.5, 0.25])
    pts *= 2.2
    pts += rng.normal(0.0, 0.12, pts.shape)
    return pts


def _eight_gaussians(n: int, rng: np.random.Generator) -> np.ndarray:
    angles = np.arange(8) * (2.0 * np.pi / 8.0)
    centers = 3.0 * np.stack([np.cos(angles), np.sin(angles)], axis=1)
    idx = rng.integers(0, 8, n)
    return centers[idx] + rng.normal(0.0, 0.25, (n, 2))


def _checkerboard(n: int, rng: np.random.Generator) -> np.ndarray:
    # Tablero 4x4 sobre [-3.2, 3.2]; celdas de 1.6 en patrón alternado.
    cell = 1.6
    cells = [(i, j) for i in range(4) for j in range(4) if (i + j) % 2 == 0]
    idx = rng.integers(0, len(cells), n)
    ij = np.array(cells)[idx]
    offs = rng.uniform(0.0, cell, (n, 2))
    return (ij * cell - 3.2) + offs


def _spirals(n: int, rng: np.random.Generator) -> np.ndarray:
    n1 = n // 2
    n2 = n - n1
    out = []
    for m, sign in ((n1, 1.0), (n2, -1.0)):
        t = np.sqrt(rng.uniform(0.05, 1.0, m)) * 3.0 * np.pi
        r = 0.34 * t
        arm = np.stack([sign * r * np.cos(t), sign * r * np.sin(t)], axis=1)
        out.append(arm)
    pts = np.concatenate(out, axis=0)
    pts += rng.normal(0.0, 0.1, pts.shape)
    return pts


def _concentric_rings(n: int, rng: np.random.Generator) -> np.ndarray:
    radii = np.array([1.0, 2.1, 3.2])
    # Probabilidad proporcional al perímetro para densidad angular uniforme.
    probs = radii / radii.sum()
    idx = rng.choice(len(radii), n, p=probs)
    theta = rng.uniform(0.0, 2.0 * np.pi, n)
    r = radii[idx] + rng.normal(0.0, 0.08, n)
    return np.stack([r * np.cos(theta), r * np.sin(theta)], axis=1)


def _pinwheel(n: int, rng: np.random.Generator) -> np.ndarray:
    num_classes = 5
    rate = 0.4
    rads = np.linspace(0.0, 2.0 * np.pi, num_classes, endpoint=False)
    feats = rng.normal(size=(n, 2)) * np.array([0.3, 0.05]) + np.array([1.0, 0.0])
    labels = rng.integers(0, num_classes, n)
    angles = rads[labels] + rate * np.exp(feats[:, 0])
    ca, sa = np.cos(angles), np.sin(angles)
    x = ca * feats[:, 0] - sa * feats[:, 1]
    y = sa * feats[:, 0] + ca * feats[:, 1]
    return 1.8 * np.stack([x, y], axis=1)


def _anisotropic_gaussians(n: int, rng: np.random.Generator) -> np.ndarray:
    means = np.array([[-1.6, -1.5], [0.0, 1.5], [1.9, -0.8]])
    covs = []
    for angle, sx, sy in ((0.4, 0.7, 0.12), (-0.9, 0.65, 0.1), (1.2, 0.55, 0.14)):
        R = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
        covs.append(R @ np.diag([sx**2, sy**2]) @ R.T)
    idx = rng.integers(0, len(means), n)
    pts = np.empty((n, 2))
    for k in range(len(means)):
        mask = idx == k
        pts[mask] = rng.multivariate_normal(means[k], covs[k], mask.sum())
    return pts


DISTRIBUTIONS: dict[str, Distribution2D] = {
    name: Distribution2D(name, fn)
    for name, fn in {
        "two_moons": _two_moons,
        "eight_gaussians": _eight_gaussians,
        "checkerboard": _checkerboard,
        "spirals": _spirals,
        "concentric_rings": _concentric_rings,
        "pinwheel": _pinwheel,
        "anisotropic_gaussians": _anisotropic_gaussians,
    }.items()
}


def get_distribution(name: str) -> Distribution2D:
    if name not in DISTRIBUTIONS:
        raise KeyError(f"Distribución desconocida: {name!r}. Opciones: {sorted(DISTRIBUTIONS)}")
    return DISTRIBUTIONS[name]
