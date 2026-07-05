"""Semilla global reproducible para random, numpy y torch."""
from __future__ import annotations

import random

import numpy as np
import torch


def set_seed(seed: int) -> None:
    """Fija las semillas de random, numpy y torch.

    Nota sobre no-determinismo: en CUDA algunas operaciones (atomics,
    convoluciones no deterministas) pueden variar entre ejecuciones.
    Este proyecto usa MLPs pequeños, por lo que en la práctica los
    resultados son deterministas tanto en CPU como en GPU.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def torch_generator(seed: int, device: str | torch.device = "cpu") -> torch.Generator:
    """Generador torch aislado (no toca el estado global)."""
    g = torch.Generator(device=str(device))
    g.manual_seed(seed)
    return g
