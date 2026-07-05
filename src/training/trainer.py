"""Loop de entrenamiento con checkpoints periódicos, `best` y EMA."""
from __future__ import annotations

import copy
from pathlib import Path

import torch
from tqdm import tqdm

from ..config import Config
from ..data.distributions import get_distribution
from ..models.mlp import build_model
from ..sde.base import get_sde
from ..utils import io
from ..utils.seed import set_seed
from .losses import dsm_loss, flow_matching_loss


class EMA:
    """Media móvil exponencial de los pesos del modelo."""

    def __init__(self, model: torch.nn.Module, decay: float = 0.999):
        self.decay = decay
        self.shadow = copy.deepcopy(model.state_dict())

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        for k, v in model.state_dict().items():
            if v.dtype.is_floating_point:
                self.shadow[k].mul_(self.decay).add_(v, alpha=1.0 - self.decay)
            else:
                self.shadow[k].copy_(v)

    def state_dict(self) -> dict:
        return self.shadow


def train(cfg: Config) -> Path:
    """Entrena el modelo definido en cfg y devuelve la ruta del checkpoint."""
    set_seed(cfg.seed)
    device = cfg.resolved_device()
    dist = get_distribution(cfg.data.distribution)
    model = build_model(cfg.model).to(device)
    sde = None if cfg.model.name == "flow_matching" else get_sde(cfg.sde.name, cfg.sde)

    opt = torch.optim.Adam(model.parameters(), lr=cfg.training.lr)
    ema = EMA(model, cfg.training.ema_decay)
    ckpt = io.checkpoint_path(cfg.ckpt_dir, cfg.model.name, cfg.sde.name, cfg.data.distribution)
    best_path = ckpt.with_name(ckpt.stem + "_best" + ckpt.suffix)

    running, best = None, float("inf")
    pbar = tqdm(range(1, cfg.training.n_iters + 1), desc=f"train {ckpt.stem}")
    for it in pbar:
        x1 = dist.sample(cfg.training.batch_size).to(device)
        if cfg.model.name == "flow_matching":
            loss = flow_matching_loss(model, x1)
        else:
            param = "eps" if cfg.model.name == "eps_pred" else "v"
            loss = dsm_loss(model, sde, x1, param=param)
        opt.zero_grad()
        loss.backward()
        opt.step()
        ema.update(model)

        val = loss.item()
        running = val if running is None else 0.98 * running + 0.02 * val
        if it % cfg.training.log_every == 0:
            pbar.set_postfix(loss=f"{running:.4f}")
        if it % cfg.training.ckpt_every == 0 or it == cfg.training.n_iters:
            io.save_checkpoint(ckpt, model.state_dict(), ema.state_dict(), cfg.to_dict(), it)
            if running < best:
                best = running
                io.save_checkpoint(best_path, model.state_dict(), ema.state_dict(), cfg.to_dict(), it)
    print(f"Checkpoint final: {ckpt}")
    return ckpt


def load_model(cfg: Config, model_name: str, sde_name: str, use_ema: bool = True):
    """Carga un modelo entrenado compatible con (model, sde, distribution).

    Lanza FileNotFoundError con instrucción de entrenamiento si no existe.
    """
    from ..config import load_config as _  # noqa: F401 (documenta dependencia)

    path = io.checkpoint_path(cfg.ckpt_dir, model_name, sde_name, cfg.data.distribution)
    if not path.exists():
        raise FileNotFoundError(
            f"No existe checkpoint {path}. Entrena primero, p. ej.:\n"
            f"  python main.py train --config configs/default.yaml "
            f"--model {model_name} --sde {sde_name} --distribution {cfg.data.distribution}"
        )
    payload = io.load_checkpoint(path, map_location=cfg.resolved_device())
    stored = payload["config"]
    if stored["model"]["name"] != model_name or stored["data"]["distribution"] != cfg.data.distribution:
        raise ValueError(f"Checkpoint {path} incompatible con la config solicitada")
    from ..config import ModelConfig

    model = build_model(ModelConfig(**stored["model"])).to(cfg.resolved_device())
    state = payload["ema"] if (use_ema and payload.get("ema")) else payload["model"]
    model.load_state_dict(state)
    model.eval()
    return model
