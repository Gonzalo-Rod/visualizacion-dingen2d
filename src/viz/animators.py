"""Las 8 animaciones del proyecto.

Separación cómputo/render: cada animador primero calcula trayectorias/campos
(torch, sin gradientes) y luego construye la FuncAnimation sobre arrays numpy.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import gaussian_filter

from ..config import Config
from ..data.distributions import get_distribution
from ..models.parametrizations import make_score_fn
from ..sampling.flow_ode import sample_flow_ode
from ..sampling.pf_ode import sample_pf_ode
from ..sampling.reverse_sde import sample_reverse_sde
from ..sde.base import get_sde
from ..training.trainer import load_model
from ..utils.seed import set_seed, torch_generator
from .fields import eval_field, make_grid, normalize_arrows
from .rendering import (
    C_DATA,
    C_PARTICLES,
    C_TRAILS,
    save_animation,
    setup_axes,
)

import matplotlib.pyplot as plt

SDE_LABELS = {"vp": "VP", "ve": "VE", "subvp": "sub-VP"}


# ---------------------------------------------------------------- helpers


def _out(cfg: Config, name: str) -> Path:
    return Path(cfg.viz.out_dir) / name


def _diffusion_model_name(cfg: Config) -> str:
    """Modelo de difusión a usar (si la config pide flow_matching, cae a eps_pred)."""
    return cfg.model.name if cfg.model.name in ("eps_pred", "v_pred") else "eps_pred"


def _kernel_frames(sde, x0: torch.Tensor, eps: torch.Tensor, ts: torch.Tensor) -> np.ndarray:
    """x_t = alpha_t x0 + sigma_t eps para cada t (mismo eps => animación suave
    y marginales exactas). Devuelve (frames, n, 2) numpy."""
    frames = []
    for t in ts:
        alpha, sigma = sde.marginal_coeffs(t.expand(x0.shape[0]))
        frames.append((alpha * x0 + sigma * eps).numpy())
    return np.stack(frames)


def _frame_indices(n_states: int, n_frames: int) -> np.ndarray:
    """Índices para submuestrear una trayectoria a n_frames cuadros."""
    n_frames = min(n_frames, n_states)
    return np.round(np.linspace(0, n_states - 1, n_frames)).astype(int)


def _sampling_steps(cfg: Config) -> int:
    """Pasos de integración: al menos tantos como cuadros para video suave."""
    return max(cfg.sampling.steps, cfg.viz.n_frames)


def _generative_animation(
    cfg: Config,
    traj: np.ndarray,
    ts: np.ndarray,
    title: str,
    out_name: str,
    field_fn=None,
    t_label: str = "t",
) -> Path:
    """Render común para reverse-SDE / PF-ODE / FM: partículas + trayectorias
    acumuladas (+ campo vectorial opcional), con datos objetivo de fondo."""
    dist = get_distribution(cfg.data.distribution)
    data_ref = dist.sample(2000, seed=cfg.seed + 7).numpy()
    idx = _frame_indices(traj.shape[0], cfg.viz.n_frames)
    n_trails = min(cfg.viz.n_trails, traj.shape[1])

    fig, ax = plt.subplots(figsize=(6.4, 6.4), constrained_layout=True)
    setup_axes(ax, cfg.viz.xlim, cfg.viz.ylim)
    ax.scatter(data_ref[:, 0], data_ref[:, 1], s=3, c=C_DATA, alpha=0.35, label="objetivo")
    trails = [ax.plot([], [], lw=0.7, c=C_TRAILS, alpha=0.55, zorder=2)[0] for _ in range(n_trails)]
    pts = ax.scatter([], [], s=5, c=C_PARTICLES, alpha=0.75, zorder=3, label="partículas")
    quiv = None
    if field_fn is not None:
        grid_pts, X, Y = make_grid(cfg.viz.xlim, cfg.viz.ylim, cfg.viz.grid_size)
        V0 = eval_field(field_fn, grid_pts, float(ts[idx[0]]), cfg.resolved_device())
        U, V, C = normalize_arrows(V0)
        quiv = ax.quiver(
            X.ravel(), Y.ravel(), U, V, C, cmap="viridis", angles="xy",
            scale_units="xy", scale=1.0, width=0.0025, alpha=0.8, zorder=1,
        )
        cb = fig.colorbar(quiv, ax=ax, shrink=0.8)
        cb.set_label("log10 |campo|")
    ax.legend(loc="upper right", fontsize=8)

    def update(frame: int) -> None:
        k = idx[frame]
        xy = traj[k]
        pts.set_offsets(xy)
        for j, ln in enumerate(trails):
            ln.set_data(traj[: k + 1, j, 0], traj[: k + 1, j, 1])
        if quiv is not None:
            Vf = eval_field(field_fn, grid_pts, float(ts[k]), cfg.resolved_device())
            U, V, C = normalize_arrows(Vf)
            quiv.set_UVC(U, V, C)
        ax.set_title(f"{title} — {t_label} = {ts[k]:.3f}", fontsize=10)

    return save_animation(
        fig, update, len(idx), _out(cfg, out_name), cfg.viz.fps, cfg.viz.dpi, cfg.to_dict()
    )


# ------------------------------------------------------------ animación 1


def anim_forward_comparison(cfg: Config) -> Path:
    """VP, VE y sub-VP sincronizados: mismas muestras iniciales, mismo eps,
    misma escala espacial y mismo intervalo temporal [0, T]."""
    set_seed(cfg.seed)
    dist = get_distribution(cfg.data.distribution)
    x0 = dist.sample(cfg.viz.n_particles, seed=cfg.seed)
    g = torch_generator(cfg.seed + 1)
    eps = torch.randn(x0.shape, generator=g)
    ts = torch.linspace(0.0, cfg.sde.T, cfg.viz.n_frames)

    names = ["vp", "ve", "subvp"]
    frames = {n: _kernel_frames(get_sde(n, cfg.sde), x0, eps, ts) for n in names}

    fig, axes = plt.subplots(1, 3, figsize=(15, 5.2), constrained_layout=True)
    scatters = []
    for ax, n in zip(axes, names):
        setup_axes(ax, cfg.viz.xlim, cfg.viz.ylim, SDE_LABELS[n])
        scatters.append(ax.scatter([], [], s=4, c=C_PARTICLES, alpha=0.6))
    sup = fig.suptitle("", fontsize=12)

    def update(frame: int) -> None:
        for sc, n in zip(scatters, names):
            sc.set_offsets(frames[n][frame])
        sup.set_text(
            f"Proceso forward — {cfg.data.distribution} — t = {ts[frame]:.2f} / {cfg.sde.T:.0f}"
        )

    return save_animation(
        fig, update, len(ts), _out(cfg, "01_forward_comparison"),
        cfg.viz.fps, cfg.viz.dpi, cfg.to_dict(),
    )


# ------------------------------------------------------------ animación 2


def anim_density_evolution(cfg: Config) -> Path:
    """Densidad (histograma 2D suavizado) durante el forward para dos
    distribuciones, misma escala y mismo t-grid."""
    set_seed(cfg.seed)
    d1 = cfg.data.distribution
    d2 = "checkerboard" if d1 != "checkerboard" else "two_moons"
    sde = get_sde(cfg.sde.name, cfg.sde)
    ts = torch.linspace(0.0, cfg.sde.T, cfg.viz.n_frames)
    n_pts, bins = 40000, 90
    extent = [*cfg.viz.xlim, *cfg.viz.ylim]

    hists = {}
    for k, name in enumerate((d1, d2)):
        x0 = get_distribution(name).sample(n_pts, seed=cfg.seed + k)
        eps = torch.randn(x0.shape, generator=torch_generator(cfg.seed + 10 + k))
        frames = _kernel_frames(sde, x0, eps, ts)
        hs = []
        for f in frames:
            h, _, _ = np.histogram2d(
                f[:, 0], f[:, 1], bins=bins, range=[cfg.viz.xlim, cfg.viz.ylim], density=True
            )
            hs.append(gaussian_filter(h.T, sigma=1.3))
        hists[name] = np.stack(hs)

    fig, axes = plt.subplots(1, 2, figsize=(11.6, 5.4), constrained_layout=True)
    images = []
    for ax, name in zip(axes, (d1, d2)):
        setup_axes(ax, cfg.viz.xlim, cfg.viz.ylim, name)
        vmax = hists[name][0].max() * 0.8
        im = ax.imshow(
            hists[name][0], origin="lower", extent=extent, cmap="magma",
            vmin=0.0, vmax=vmax, interpolation="bilinear",
        )
        images.append(im)
        cb = fig.colorbar(im, ax=ax, shrink=0.85)
        cb.set_label("densidad")
    sup = fig.suptitle("", fontsize=12)

    def update(frame: int) -> None:
        for im, name in zip(images, (d1, d2)):
            im.set_data(hists[name][frame])
        sup.set_text(f"Evolución de densidad ({SDE_LABELS[cfg.sde.name]}) — t = {ts[frame]:.2f}")

    return save_animation(
        fig, update, len(ts), _out(cfg, "02_density_evolution"),
        cfg.viz.fps, cfg.viz.dpi, cfg.to_dict(),
    )


# ------------------------------------------------------------ animación 3


def anim_forward_trajectories(cfg: Config) -> Path:
    """Trayectorias forward (Euler-Maruyama) de un subconjunto de partículas;
    las trayectorias permanecen visibles (se acumulan)."""
    set_seed(cfg.seed)
    from ..sampling.integrators import euler_maruyama

    sde = get_sde(cfg.sde.name, cfg.sde)
    dist = get_distribution(cfg.data.distribution)
    n = cfg.viz.n_trails
    x0 = dist.sample(n, seed=cfg.seed)
    steps = _sampling_steps(cfg)
    ts = torch.linspace(0.0, cfg.sde.T, steps + 1)
    g = torch_generator(cfg.seed + 2)
    traj = euler_maruyama(sde.f, sde.g, x0, ts, generator=g).numpy()
    idx = _frame_indices(traj.shape[0], cfg.viz.n_frames)

    fig, ax = plt.subplots(figsize=(6.4, 6.4), constrained_layout=True)
    setup_axes(ax, cfg.viz.xlim, cfg.viz.ylim)
    data_ref = dist.sample(2000, seed=cfg.seed + 7).numpy()
    ax.scatter(data_ref[:, 0], data_ref[:, 1], s=3, c=C_DATA, alpha=0.3, label="datos")
    cmap = plt.get_cmap("plasma")
    trails = [ax.plot([], [], lw=0.9, c=cmap(j / max(n - 1, 1)), alpha=0.6)[0] for j in range(n)]
    pts = ax.scatter([], [], s=14, c=C_PARTICLES, zorder=3, label="partículas")
    ax.legend(loc="upper right", fontsize=8)

    def update(frame: int) -> None:
        k = idx[frame]
        for j, ln in enumerate(trails):
            ln.set_data(traj[: k + 1, j, 0], traj[: k + 1, j, 1])
        pts.set_offsets(traj[k])
        ax.set_title(
            f"Trayectorias forward {SDE_LABELS[cfg.sde.name]} — {cfg.data.distribution} — "
            f"t = {ts[k]:.2f}", fontsize=10,
        )

    return save_animation(
        fig, update, len(idx), _out(cfg, "03_forward_trajectories"),
        cfg.viz.fps, cfg.viz.dpi, cfg.to_dict(),
    )


# ------------------------------------------------------------ animación 4


def anim_score_field(cfg: Config) -> Path:
    """Campo de score aprendido para distintos t, superpuesto con las
    partículas perturbadas correspondientes al t actual (t: T -> eps_t)."""
    set_seed(cfg.seed)
    model_name = _diffusion_model_name(cfg)
    sde = get_sde(cfg.sde.name, cfg.sde)
    model = load_model(cfg, model_name, cfg.sde.name)
    score_fn = make_score_fn(model, model_name, sde)
    device = cfg.resolved_device()

    dist = get_distribution(cfg.data.distribution)
    x0 = dist.sample(cfg.viz.n_particles, seed=cfg.seed)
    eps = torch.randn(x0.shape, generator=torch_generator(cfg.seed + 1))
    ts = torch.linspace(cfg.sde.T, cfg.sde.eps_t, cfg.viz.n_frames)
    part_frames = _kernel_frames(sde, x0, eps, ts)
    grid_pts, X, Y = make_grid(cfg.viz.xlim, cfg.viz.ylim, cfg.viz.grid_size)

    fig, ax = plt.subplots(figsize=(7.2, 6.4), constrained_layout=True)
    setup_axes(ax, cfg.viz.xlim, cfg.viz.ylim)
    pts = ax.scatter([], [], s=4, c=C_PARTICLES, alpha=0.45, zorder=2, label="x_t")
    U, V, C = normalize_arrows(eval_field(score_fn, grid_pts, float(ts[0]), device))
    quiv = ax.quiver(
        X.ravel(), Y.ravel(), U, V, C, cmap="viridis", angles="xy",
        scale_units="xy", scale=1.0, width=0.0028, zorder=1,
    )
    cb = fig.colorbar(quiv, ax=ax, shrink=0.8)
    cb.set_label("log10 |score|")
    ax.legend(loc="upper right", fontsize=8)

    def update(frame: int) -> None:
        t = float(ts[frame])
        pts.set_offsets(part_frames[frame])
        U, V, C = normalize_arrows(eval_field(score_fn, grid_pts, t, device))
        quiv.set_UVC(U, V, C)
        ax.set_title(
            f"Score aprendido ({model_name}, {SDE_LABELS[cfg.sde.name]}) — t = {t:.3f}",
            fontsize=10,
        )

    return save_animation(
        fig, update, len(ts), _out(cfg, "04_score_field"),
        cfg.viz.fps, cfg.viz.dpi, cfg.to_dict(),
    )


# ------------------------------------------------------------ animación 5


def anim_reverse_sde(cfg: Config) -> Path:
    """Reverse-time SDE: ruido -> objetivo con trayectorias acumuladas."""
    set_seed(cfg.seed)
    model_name = _diffusion_model_name(cfg)
    sde = get_sde(cfg.sde.name, cfg.sde)
    model = load_model(cfg, model_name, cfg.sde.name)
    score_fn = make_score_fn(model, model_name, sde)
    device = cfg.resolved_device()

    g = torch_generator(cfg.seed, device)
    _, traj, ts = sample_reverse_sde(
        sde, score_fn, cfg.viz.n_particles, _sampling_steps(cfg), device=device, generator=g
    )
    return _generative_animation(
        cfg, traj.cpu().numpy(), ts.cpu().numpy(),
        f"Reverse-SDE ({model_name}, {SDE_LABELS[cfg.sde.name]}, Euler–Maruyama)",
        "05_reverse_sde",
    )


# ------------------------------------------------------------ animación 6


def anim_pf_ode(cfg: Config) -> Path:
    """Probability Flow ODE con el MISMO modelo, mismas semillas iniciales
    y mismo t-grid que la reverse-SDE (comparación justa)."""
    set_seed(cfg.seed)
    model_name = _diffusion_model_name(cfg)
    sde = get_sde(cfg.sde.name, cfg.sde)
    model = load_model(cfg, model_name, cfg.sde.name)
    score_fn = make_score_fn(model, model_name, sde)
    device = cfg.resolved_device()

    # Mismas semillas iniciales que reverse_sde: mismo generator seed.
    g = torch_generator(cfg.seed, device)
    x_init = sde.prior_sample(cfg.viz.n_particles, device=device, generator=g)
    integrator = cfg.sampling.integrator if cfg.sampling.integrator != "euler_maruyama" else "heun"
    _, traj, ts = sample_pf_ode(
        sde, score_fn, cfg.viz.n_particles, _sampling_steps(cfg),
        integrator=integrator, device=device, x_init=x_init,
    )
    return _generative_animation(
        cfg, traj.cpu().numpy(), ts.cpu().numpy(),
        f"PF-ODE ({model_name}, {SDE_LABELS[cfg.sde.name]}, {integrator})",
        "06_pf_ode",
    )


# ------------------------------------------------------------ animación 7


def anim_flow_matching(cfg: Config) -> Path:
    """Flow Matching: partículas + trayectorias + campo de velocidades,
    simultáneamente, transporte base -> objetivo (t: 0 -> 1)."""
    set_seed(cfg.seed)
    model = load_model(cfg, "flow_matching", cfg.sde.name)
    device = cfg.resolved_device()
    g = torch_generator(cfg.seed, device)
    integrator = cfg.sampling.integrator if cfg.sampling.integrator != "euler_maruyama" else "euler"
    _, traj, ts = sample_flow_ode(
        model, cfg.viz.n_particles, _sampling_steps(cfg),
        integrator=integrator, device=device, generator=g,
    )

    def velocity_fn(x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return model(x, t)

    return _generative_animation(
        cfg, traj.cpu().numpy(), ts.cpu().numpy(),
        f"Flow Matching (ODE, {integrator})", "07_flow_matching",
        field_fn=velocity_fn,
    )


# ------------------------------------------------------------ animación 8


def anim_steps_effect(cfg: Config) -> Path:
    """Efecto del número de pasos N en {10, 25, 50, 100, 250} para PF-ODE y
    Flow Matching (integrador Euler en ambos, mismas semillas por fila)."""
    set_seed(cfg.seed)
    N_LIST = [10, 25, 50, 100, 250]
    device = cfg.resolved_device()

    model_name = _diffusion_model_name(cfg)
    sde = get_sde(cfg.sde.name, cfg.sde)
    diff_model = load_model(cfg, model_name, cfg.sde.name)
    score_fn = make_score_fn(diff_model, model_name, sde)
    fm_model = load_model(cfg, "flow_matching", cfg.sde.name)

    n = cfg.viz.n_particles
    x_init_pf = sde.prior_sample(n, device=device, generator=torch_generator(cfg.seed, device))
    x_init_fm = torch.randn(n, 2, device=device, generator=torch_generator(cfg.seed, device))

    trajs: dict[tuple[str, int], np.ndarray] = {}
    for N in N_LIST:
        _, tr, _ = sample_pf_ode(sde, score_fn, n, N, integrator="euler", device=device, x_init=x_init_pf)
        trajs[("pf", N)] = tr.cpu().numpy()
        _, tr, _ = sample_flow_ode(fm_model, n, N, integrator="euler", device=device, x_init=x_init_fm)
        trajs[("fm", N)] = tr.cpu().numpy()

    fig, axes = plt.subplots(2, len(N_LIST), figsize=(3.1 * len(N_LIST), 6.8), constrained_layout=True)
    scatters = {}
    for i, row in enumerate(("pf", "fm")):
        for j, N in enumerate(N_LIST):
            ax = axes[i, j]
            setup_axes(ax, cfg.viz.xlim, cfg.viz.ylim)
            ax.set_xlabel("")
            ax.set_ylabel("")
            ax.set_xticks([])
            ax.set_yticks([])
            scatters[(row, N)] = ax.scatter([], [], s=2.5, c=C_PARTICLES, alpha=0.55)
    sup = fig.suptitle("", fontsize=12)

    hold = cfg.viz.fps  # 1 s extra sosteniendo el cuadro final
    total = cfg.viz.n_frames + hold

    def update(frame: int) -> None:
        s = min(frame / max(cfg.viz.n_frames - 1, 1), 1.0)
        for i, (row, label) in enumerate((("pf", "PF-ODE"), ("fm", "Flow Matching"))):
            for j, N in enumerate(N_LIST):
                k = int(round(s * N))
                scatters[(row, N)].set_offsets(trajs[(row, N)][k])
                axes[i, j].set_title(f"{label} · N={N} · paso {k}/{N}", fontsize=9)
        sup.set_text(
            f"Efecto del número de pasos (Euler) — {cfg.data.distribution} — progreso {s:0.0%}"
        )

    return save_animation(
        fig, update, total, _out(cfg, "08_steps_effect"),
        cfg.viz.fps, cfg.viz.dpi, cfg.to_dict(),
    )


# ------------------------------------------------------------------ registry

ANIMATIONS = {
    "forward_comparison": anim_forward_comparison,
    "density_evolution": anim_density_evolution,
    "forward_trajectories": anim_forward_trajectories,
    "score_field": anim_score_field,
    "reverse_sde": anim_reverse_sde,
    "pf_ode": anim_pf_ode,
    "flow_matching": anim_flow_matching,
    "steps_effect": anim_steps_effect,
}


def run_animation(cfg: Config, name: str) -> list[Path]:
    """Genera una animación por nombre, o las 8 con 'all'."""
    names = list(ANIMATIONS) if name == "all" else [name]
    out = []
    for nm in names:
        if nm not in ANIMATIONS:
            raise KeyError(f"Animación desconocida: {nm!r}. Opciones: {list(ANIMATIONS)} o 'all'")
        print(f"[animate] {nm}")
        out.append(ANIMATIONS[nm](cfg))
    return out
