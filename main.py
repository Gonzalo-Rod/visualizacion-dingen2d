from __future__ import annotations

import argparse
from pathlib import Path

from src.config import (
    DISTRIBUTION_NAMES,
    INTEGRATOR_NAMES,
    MODEL_NAMES,
    SAMPLER_NAMES,
    SDE_NAMES,
    Config,
    load_config,
)


def _add_common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--config", type=str, default=None, help="Ruta a YAML de configuración")
    p.add_argument("--distribution", choices=DISTRIBUTION_NAMES)
    p.add_argument("--model", choices=MODEL_NAMES)
    p.add_argument("--sde", choices=SDE_NAMES)
    p.add_argument("--sampler", choices=SAMPLER_NAMES)
    p.add_argument("--integrator", choices=INTEGRATOR_NAMES)
    p.add_argument("--steps", type=int)
    p.add_argument("--seed", type=int)
    p.add_argument("--device", type=str)
    p.add_argument("--n-samples", type=int, dest="n_samples")


def _overrides(args: argparse.Namespace) -> dict:
    ov: dict = {}
    if args.seed is not None:
        ov["seed"] = args.seed
    if args.device is not None:
        ov["device"] = args.device
    if args.distribution is not None:
        ov.setdefault("data", {})["distribution"] = args.distribution
    if args.model is not None:
        ov.setdefault("model", {})["name"] = args.model
    if args.sde is not None:
        ov.setdefault("sde", {})["name"] = args.sde
    sampling = {}
    if args.sampler is not None:
        sampling["sampler"] = args.sampler
    if args.integrator is not None:
        sampling["integrator"] = args.integrator
    if args.steps is not None:
        sampling["steps"] = args.steps
    if args.n_samples is not None:
        sampling["n_samples"] = args.n_samples
    if sampling:
        ov["sampling"] = sampling
    return ov


def cmd_train(cfg: Config) -> None:
    from src.training.trainer import train
    from src.utils.io import checkpoint_path

    ckpt = checkpoint_path(cfg.ckpt_dir, cfg.model.name, cfg.sde.name, cfg.data.distribution)
    if ckpt.exists():
        print(f"Aviso: ya existe {ckpt}; se reentrenará y sobrescribirá.")
    train(cfg)


def cmd_generate(cfg: Config) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import torch

    from src.models.parametrizations import make_score_fn
    from src.sampling.flow_ode import sample_flow_ode
    from src.sampling.integrators import check_combination
    from src.sampling.pf_ode import sample_pf_ode
    from src.sampling.reverse_sde import sample_reverse_sde
    from src.sde.base import get_sde
    from src.training.trainer import load_model
    from src.utils.io import ensure_dir, save_config_next_to
    from src.utils.seed import set_seed, torch_generator
    from src.viz.rendering import C_PARTICLES, setup_axes

    set_seed(cfg.seed)
    device = cfg.resolved_device()
    sampler, integrator = cfg.sampling.sampler, cfg.sampling.integrator
    # Coherencia sampler-integrador: corrige a un default razonable con aviso.
    try:
        check_combination(sampler, integrator)
    except ValueError as e:
        fixed = "euler_maruyama" if sampler == "reverse_sde" else "heun"
        print(f"Aviso: {e}. Usando integrator={fixed}.")
        integrator = fixed

    g = torch_generator(cfg.seed, device)
    if sampler == "flow_ode":
        model = load_model(cfg, "flow_matching", cfg.sde.name)
        samples, _, _ = sample_flow_ode(
            model, cfg.sampling.n_samples, cfg.sampling.steps,
            integrator=integrator, device=device, generator=g,
        )
        label = f"flow_ode ({integrator})"
    else:
        model_name = cfg.model.name if cfg.model.name != "flow_matching" else "eps_pred"
        sde = get_sde(cfg.sde.name, cfg.sde)
        model = load_model(cfg, model_name, cfg.sde.name)
        score_fn = make_score_fn(model, model_name, sde)
        if sampler == "reverse_sde":
            samples, _, _ = sample_reverse_sde(
                sde, score_fn, cfg.sampling.n_samples, cfg.sampling.steps,
                device=device, generator=g,
            )
        else:
            samples, _, _ = sample_pf_ode(
                sde, score_fn, cfg.sampling.n_samples, cfg.sampling.steps,
                integrator=integrator, device=device, generator=g,
            )
        label = f"{sampler} ({model_name}, {cfg.sde.name}, {integrator})"

    out_dir = ensure_dir("outputs/samples")
    model_tag = "flow_matching" if sampler == "flow_ode" else f"{cfg.model.name}_{cfg.sde.name}"
    stem = f"{sampler}_{model_tag}_{cfg.data.distribution}_steps{cfg.sampling.steps}_seed{cfg.seed}"
    pt_path = out_dir / f"{stem}.pt"
    torch.save(samples.cpu(), pt_path)

    fig, ax = plt.subplots(figsize=(6, 6), constrained_layout=True)
    setup_axes(ax, cfg.viz.xlim, cfg.viz.ylim, f"{label} — {cfg.data.distribution} — N={cfg.sampling.steps}")
    xy = samples.cpu().numpy()
    ax.scatter(xy[:, 0], xy[:, 1], s=4, c=C_PARTICLES, alpha=0.6)
    png_path = out_dir / f"{stem}.png"
    fig.savefig(png_path, dpi=cfg.viz.dpi)
    plt.close(fig)
    save_config_next_to(png_path, cfg.to_dict())
    print(f"Muestras: {pt_path}\nFigura:   {png_path}")


def cmd_animate(cfg: Config, animation: str) -> None:
    from src.viz.animators import run_animation

    run_animation(cfg, animation)


def main() -> None:
    parser = argparse.ArgumentParser(description="Difusión vs Flow Matching en 2D (visualizador educativo)")
    sub = parser.add_subparsers(dest="command", required=True)

    p_train = sub.add_parser("train", help="Entrena el modelo definido por la config")
    _add_common(p_train)

    p_gen = sub.add_parser("generate", help="Genera muestras con un sampler y guarda figura + tensor")
    _add_common(p_gen)

    p_anim = sub.add_parser("animate", help="Genera una animación o todas ('all')")
    _add_common(p_anim)
    p_anim.add_argument("--animation", type=str, default="all",
                        help="Nombre de la animación (ver src/viz/animators.py) o 'all'")

    args = parser.parse_args()
    cfg = load_config(args.config, _overrides(args))

    if args.command == "train":
        cmd_train(cfg)
    elif args.command == "generate":
        cmd_generate(cfg)
    elif args.command == "animate":
        cmd_animate(cfg, args.animation)


if __name__ == "__main__":
    main()
