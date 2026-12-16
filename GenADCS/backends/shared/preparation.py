"""Backend-independent checks before simulation or native conversion."""

from typing import Any, NamedTuple

import numpy as np

from .backend_names import normalize_backend
from .simulationresult.record import check_requested_fields
from .validation import resolve_estimator_models, validate_simulation_config


class RunOptions(NamedTuple):
    backend: str
    seed: int


def checked_seed(seed: object) -> int:
    """Accept Python and NumPy integer scalars across the full Philox key range."""
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or not 0 <= int(seed) < 2**64:
        raise ValueError("seed must be an unsigned 64-bit integer in [0, 2**64)")
    return int(seed)


def run_options(backend: str, seed: object, expected: str | None = None) -> RunOptions:
    """Check the backend before the seed, including calls directly to a native module."""
    name = normalize_backend(backend)
    if expected is not None and name != expected:
        raise ValueError(f"expected {expected} backend, got {name!r}")
    return RunOptions(name, checked_seed(seed))


def prepare_run(
    satellite: Any,
    environment: Any,
    dynamics: Any,
    solver: Any,
    resultsformat: Any,
    backend: str,
    model_satellite: Any = None,
    estimator_models: Any = None,
    *,
    fleet: bool = False,
) -> list[tuple[Any, Any]]:
    """Check models, requested fields and hardware, in that order, after run_options.

    Return resolved pairs so a one-shot iterable of model overrides is consumed
    once. A fleet shares its output schema, so a member may lack a device.
    """
    entries = resolve_estimator_models(satellite, model_satellite, estimator_models, backend)
    check_requested_fields(resultsformat, satellite, environment, dynamics, hardware=not fleet)
    validate_simulation_config(satellite, backend, solver, dynamics)
    return entries
