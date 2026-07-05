"""Shapes, dtype, reproducibilidad y escala común del catálogo."""
import torch

from src.data.distributions import DISTRIBUTIONS

REQUIRED = {
    "two_moons", "eight_gaussians", "checkerboard", "spirals",
    "concentric_rings", "pinwheel", "anisotropic_gaussians",
}


def test_catalog_complete():
    assert REQUIRED <= set(DISTRIBUTIONS)


def test_shapes_and_dtype():
    for dist in DISTRIBUTIONS.values():
        x = dist.sample(513, seed=0)
        assert x.shape == (513, 2)
        assert x.dtype == torch.float32


def test_reproducible():
    for dist in DISTRIBUTIONS.values():
        a = dist.sample(100, seed=7)
        b = dist.sample(100, seed=7)
        assert torch.equal(a, b)


def test_common_scale():
    """Todas dentro de la escala espacial común (~[-4, 4])."""
    for name, dist in DISTRIBUTIONS.items():
        x = dist.sample(5000, seed=1)
        assert x.abs().max() < 4.2, f"{name} fuera de escala: {x.abs().max():.2f}"
        assert x.abs().max() > 1.0, f"{name} demasiado concentrada"
