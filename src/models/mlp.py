"""MLP pequeño con embedding temporal sinusoidal.

Sirve para las tres parametrizaciones (eps, v, flow matching): siempre
mapea (x, t) -> vector 2D; el significado de la salida lo fija la loss.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn


class SinusoidalTimeEmbedding(nn.Module):
    """Embedding sinusoidal clásico (Transformer/DDPM) para t escalar."""

    def __init__(self, dim: int, max_period: float = 1000.0):
        super().__init__()
        if dim % 2 != 0:
            raise ValueError("time_embed_dim debe ser par")
        self.dim = dim
        half = dim // 2
        freqs = torch.exp(-math.log(max_period) * torch.arange(half) / half)
        self.register_buffer("freqs", freqs)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        # t: (n,) en [0, T]; escalamos para cubrir varias frecuencias.
        args = t.reshape(-1, 1) * self.freqs.reshape(1, -1) * 100.0
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


class TimeConditionedMLP(nn.Module):
    """MLP: concat(x, emb(t)) -> hidden (SiLU) x n_layers -> R^2."""

    def __init__(self, hidden_dim: int = 256, n_layers: int = 4, time_embed_dim: int = 64):
        super().__init__()
        self.time_embed = SinusoidalTimeEmbedding(time_embed_dim)
        dims = [2 + time_embed_dim] + [hidden_dim] * n_layers
        layers: list[nn.Module] = []
        for d_in, d_out in zip(dims[:-1], dims[1:]):
            layers += [nn.Linear(d_in, d_out), nn.SiLU()]
        layers.append(nn.Linear(hidden_dim, 2))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """x: (n, 2), t: (n,) -> (n, 2)."""
        h = torch.cat([x, self.time_embed(t)], dim=-1)
        return self.net(h)


def build_model(model_cfg) -> TimeConditionedMLP:
    return TimeConditionedMLP(
        hidden_dim=model_cfg.hidden_dim,
        n_layers=model_cfg.n_layers,
        time_embed_dim=model_cfg.time_embed_dim,
    )
