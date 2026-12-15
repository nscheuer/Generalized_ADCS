"""Rust coupled simulation orchestration exposed through PyO3."""
from ._simulate import simulate as _rust_simulate
from GenADCS.backends.shared.backend_names import normalize_backend
from GenADCS.backends.shared.simulationresult.configuration import records_configuration
from GenADCS.backends.shared.simulationresult.resultsformat import ResultsFormat
from GenADCS.backends.shared.simulationresult import MonteCarloResult, SatelliteResult, SimulationResult
from GenADCS.backends.shared.simulationresult.record import (
    check_requested_fields,
    drop_unrequested_fields,
    with_actuator_logs,
)
from GenADCS.backends.shared.split_solver import ignore_thruster_force, warn_thruster_force_ignored
from GenADCS.backends.shared.validation import (
    validate_simulation_config,
    warn_if_j_gravity_unused,
    warn_if_mekf_step_unreliable,
)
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
    warn_if_mekf_step_unreliable(satellite, solver)
    # Before integrating: a field that cannot be recorded must not cost a run.
    check_requested_fields(resultsformat, satellite, environment, dynamics)
    # The AOCS force and torque fields are rebuilt from the actuator logs.
    logged_format = resultsformat
    if resultsformat is not None:
        logged_format = with_actuator_logs(resultsformat, satellite, environment, backend)
    result = _rust_simulate(
        satellite,
        environment,
        dynamics,
        state,
        solver,
        backend=backend,
        resultsformat=logged_format,
        seed=seed,
    )
    return result if resultsformat is None else drop_unrequested_fields(result, resultsformat, logged_format)
