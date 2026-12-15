"""Rust coupled simulation orchestration exposed through PyO3."""
from ._simulate import simulate as _rust_simulate
from GenADCS.backends.shared.backend_names import normalize_backend
from GenADCS.backends.shared.simulationresult.configuration import records_configuration
from GenADCS.backends.shared.simulationresult.resultsformat import ResultsFormat
from GenADCS.backends.shared.simulationresult import MonteCarloResult, SatelliteResult, SimulationResult
from GenADCS.backends.shared.simulationresult.record import check_requested_fields
from GenADCS.backends.shared.split_solver import ignore_thruster_force, warn_thruster_force_ignored
from GenADCS.backends.shared.validation import validate_simulation_config, warn_if_j_gravity_unused
from GenADCS.backends.shared.space_weather import warn_if_simulation_leaves_space_weather

__all__ = ["MonteCarloResult", "ResultsFormat", "SatelliteResult", "SimulationResult", "simulate"]


@records_configuration()
def simulate(satellite, environment, dynamics, state, solver, backend="Rust", resultsformat=None, seed=0):
    """Validate configuration and run the Rust simulation entrypoint."""
    backend = normalize_backend(backend)
    validate_simulation_config(satellite, backend, solver, dynamics)
    split = type(solver).__name__ == "Solver" and getattr(solver, "coupled", None) is None
    if split and ignore_thruster_force(solver):
        warn_thruster_force_ignored(satellite)
    warn_if_simulation_leaves_space_weather(environment, dynamics, state, solver)
    warn_if_j_gravity_unused(environment, dynamics, solver)
    # Before integrating: a field that cannot be recorded must not cost a run.
    check_requested_fields(resultsformat, satellite, environment, dynamics)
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
