"""Rust coupled simulation orchestration exposed through PyO3."""

import numpy as np

from ._simulate import simulate as _rust_simulate
from GenADCS.backends.shared.backend_names import normalize_backend
from GenADCS.backends.shared.simulationresult.resultsformat import ResultsFormat
from GenADCS.backends.shared.simulationresult import MonteCarloResult, SatelliteResult, SimulationResult
from GenADCS.backends.shared.split_solver import ignore_thruster_force, warn_thruster_force_ignored
from GenADCS.backends.shared.validation import validate_simulation_config
from GenADCS.backends.shared.space_weather import warn_if_simulation_leaves_space_weather

__all__ = ["MonteCarloResult", "ResultsFormat", "SatelliteResult", "SimulationResult", "simulate"]


def simulate(satellite, environment, dynamics, state, solver, backend="Rust", resultsformat=None, seed=0):
    """Validate configuration and run the Rust simulation entrypoint."""
    backend = normalize_backend(backend)
    validate_simulation_config(satellite, backend)
    split = type(solver).__name__ == "Solver" and getattr(solver, "coupled", None) is None
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or not 0 <= int(seed) < 2**64:
        raise ValueError("seed must be an unsigned 64-bit integer")
    seed = int(seed)
    if split and ignore_thruster_force(solver):
        warn_thruster_force_ignored(satellite)
    warn_if_simulation_leaves_space_weather(environment, dynamics, state, solver)
    return _rust_simulate(
        satellite,
        environment,
        dynamics,
        state,
        solver,
        backend=backend,
        resultsformat=resultsformat,
        seed=seed,
    )
