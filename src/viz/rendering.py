"""Utilidades de render: FuncAnimation -> mp4 (ffmpeg) con fallback GIF (pillow)."""
from __future__ import annotations

from pathlib import Path
from typing import Callable

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter, FuncAnimation, PillowWriter

from ..utils.io import ensure_dir, save_config_next_to

# Paleta consistente entre animaciones.
C_PARTICLES = "#2563eb"   # partículas activas
C_TRAILS = "#93b4f5"      # trayectorias acumuladas
C_DATA = "#b8b8b8"        # datos objetivo de referencia
C_ARROWS = "viridis"      # colormap para campos vectoriales


def setup_axes(ax, xlim, ylim, title: str = "") -> None:
    """Ejes con escala espacial común y etiquetas."""
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    if title:
        ax.set_title(title, fontsize=10)


def save_animation(
    fig,
    update: Callable[[int], None],
    n_frames: int,
    out_base: str | Path,
    fps: int,
    dpi: int,
    config_dict: dict,
) -> Path:
    """Guarda la animación como .mp4; si ffmpeg no está disponible, .gif.

    `out_base` es la ruta sin extensión. Junto al video se guarda la config
    exacta usada (<video>.config.yaml).
    """
    anim = FuncAnimation(fig, update, frames=n_frames, blit=False)
    out = Path(out_base)
    ensure_dir(out.parent)
    try:
        path = out.with_suffix(".mp4")
        anim.save(str(path), writer=FFMpegWriter(fps=fps, bitrate=3000), dpi=dpi)
    except (FileNotFoundError, RuntimeError) as e:
        print(f"  ffmpeg no disponible ({e}); guardando GIF")
        path = out.with_suffix(".gif")
        anim.save(str(path), writer=PillowWriter(fps=fps), dpi=dpi)
    plt.close(fig)
    save_config_next_to(path, config_dict)
    print(f"  -> {path}")
    return path
