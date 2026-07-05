from .reverse_sde import sample_reverse_sde
from .pf_ode import sample_pf_ode
from .flow_ode import sample_flow_ode

__all__ = ["sample_reverse_sde", "sample_pf_ode", "sample_flow_ode", "run_sampler"]


def run_sampler(sampler: str, **kwargs):
    """Despacho por nombre para la CLI."""
    fns = {"reverse_sde": sample_reverse_sde, "pf_ode": sample_pf_ode, "flow_ode": sample_flow_ode}
    if sampler not in fns:
        raise ValueError(f"Sampler desconocido: {sampler!r}")
    return fns[sampler](**kwargs)
