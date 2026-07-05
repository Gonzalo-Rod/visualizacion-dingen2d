"""Rutas y guardado/carga de checkpoints (pesos + config exacta usada)."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import yaml


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def checkpoint_path(ckpt_dir: str, model_name: str, sde_name: str, distribution: str) -> Path:
    """Ruta canónica de un checkpoint. Flow matching no depende del SDE."""
    if model_name == "flow_matching":
        fname = f"flow_matching_{distribution}.pt"
    else:
        fname = f"{model_name}_{sde_name}_{distribution}.pt"
    return Path(ckpt_dir) / fname


def save_checkpoint(
    path: str | Path,
    model_state: dict,
    ema_state: dict | None,
    config_dict: dict,
    step: int,
) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    torch.save(
        {"model": model_state, "ema": ema_state, "config": config_dict, "step": step},
        path,
    )
    # Config exacta usada, legible, junto al checkpoint.
    with open(path.with_suffix(".yaml"), "w", encoding="utf-8") as f:
        yaml.safe_dump(config_dict, f, sort_keys=False)


def load_checkpoint(path: str | Path, map_location: str = "cpu") -> dict[str, Any]:
    return torch.load(Path(path), map_location=map_location)


def save_config_next_to(output_path: str | Path, config_dict: dict) -> None:
    """Guarda la config exacta usada junto a un artefacto (video, muestras)."""
    out = Path(output_path)
    with open(out.with_suffix(out.suffix + ".config.yaml"), "w", encoding="utf-8") as f:
        yaml.safe_dump(config_dict, f, sort_keys=False)
