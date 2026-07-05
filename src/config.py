"""Carga y validación de configuración (dataclasses + YAML + overrides CLI)."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import torch
import yaml

DISTRIBUTION_NAMES = (
    "two_moons",
    "eight_gaussians",
    "checkerboard",
    "spirals",
    "concentric_rings",
    "pinwheel",
    "anisotropic_gaussians",
)
MODEL_NAMES = ("eps_pred", "v_pred", "flow_matching")
SDE_NAMES = ("vp", "ve", "subvp")
SAMPLER_NAMES = ("reverse_sde", "pf_ode", "flow_ode")
INTEGRATOR_NAMES = ("euler", "euler_maruyama", "heun")


@dataclass
class DataConfig:
    distribution: str = "two_moons"


@dataclass
class SDEConfig:
    name: str = "vp"
    beta_min: float = 0.1
    beta_max: float = 20.0
    sigma_min: float = 0.01   # VE
    sigma_max: float = 5.0    # VE
    T: float = 1.0
    eps_t: float = 1e-3


@dataclass
class ModelConfig:
    name: str = "eps_pred"
    hidden_dim: int = 256
    n_layers: int = 4
    time_embed_dim: int = 64


@dataclass
class TrainingConfig:
    batch_size: int = 2048
    n_iters: int = 6000
    lr: float = 1e-3
    ema_decay: float = 0.999
    ckpt_every: int = 1000
    log_every: int = 200


@dataclass
class SamplingConfig:
    sampler: str = "pf_ode"
    integrator: str = "heun"
    steps: int = 100
    n_samples: int = 2000


@dataclass
class VizConfig:
    xlim: list[float] = field(default_factory=lambda: [-4.0, 4.0])
    ylim: list[float] = field(default_factory=lambda: [-4.0, 4.0])
    fps: int = 30
    n_frames: int = 120
    dpi: int = 110
    out_dir: str = "outputs/animations"
    n_particles: int = 2000
    n_trails: int = 60
    grid_size: int = 22


@dataclass
class Config:
    seed: int = 42
    device: str = "auto"
    ckpt_dir: str = "checkpoints"
    data: DataConfig = field(default_factory=DataConfig)
    sde: SDEConfig = field(default_factory=SDEConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    sampling: SamplingConfig = field(default_factory=SamplingConfig)
    viz: VizConfig = field(default_factory=VizConfig)

    def resolved_device(self) -> str:
        if self.device == "auto":
            return "cuda" if torch.cuda.is_available() else "cpu"
        return self.device

    def to_dict(self) -> dict:
        return asdict(self)

    def validate(self) -> None:
        checks = [
            (self.data.distribution, DISTRIBUTION_NAMES, "data.distribution"),
            (self.model.name, MODEL_NAMES, "model.name"),
            (self.sde.name, SDE_NAMES, "sde.name"),
            (self.sampling.sampler, SAMPLER_NAMES, "sampling.sampler"),
            (self.sampling.integrator, INTEGRATOR_NAMES, "sampling.integrator"),
        ]
        for value, allowed, key in checks:
            if value not in allowed:
                raise ValueError(f"{key}={value!r} inválido; opciones: {allowed}")
        if self.sampling.steps < 1:
            raise ValueError("sampling.steps debe ser >= 1")
        if not (0.0 < self.sde.eps_t < self.sde.T):
            raise ValueError("se requiere 0 < eps_t < T")


def _deep_update(base: dict, extra: dict) -> dict:
    for k, v in extra.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _deep_update(base[k], v)
        else:
            base[k] = v
    return base


def _from_dict(d: dict) -> Config:
    return Config(
        seed=d["seed"],
        device=d["device"],
        ckpt_dir=d["ckpt_dir"],
        data=DataConfig(**d["data"]),
        sde=SDEConfig(**d["sde"]),
        model=ModelConfig(**d["model"]),
        training=TrainingConfig(**d["training"]),
        sampling=SamplingConfig(**d["sampling"]),
        viz=VizConfig(**d["viz"]),
    )


def load_config(path: str | Path | None = None, overrides: dict[str, Any] | None = None) -> Config:
    """Config = defaults ← YAML ← overrides CLI (dict anidado)."""
    d = asdict(Config())
    if path is not None:
        with open(path, "r", encoding="utf-8") as f:
            loaded = yaml.safe_load(f) or {}
        _deep_update(d, loaded)
    if overrides:
        _deep_update(d, overrides)
    cfg = _from_dict(d)
    cfg.validate()
    return cfg
