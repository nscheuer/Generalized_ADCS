"""Rust coupled simulation orchestration exposed through PyO3."""

try:
    from ._simulate import simulate as _rust_simulate
except ModuleNotFoundError as exc:
    if exc.name != "GenADCS.backends.rust._simulate":
        raise
    hint = "From the GenADCS source root, run 'just -f build.rust.just build' in this environment."
    raise ModuleNotFoundError(f"{exc}. {hint}", name=exc.name, path=exc.path) from exc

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
