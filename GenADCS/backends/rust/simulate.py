"""Rust coupled simulation orchestration exposed through PyO3."""
from types import SimpleNamespace
from typing import Any, SupportsIndex

from ._simulate import simulate as _rust_simulate
from GenADCS.backends.shared.backend_names import normalize_backend
from GenADCS.backends.shared.simulationresult.configuration import records_configuration
from GenADCS.backends.shared.simulationresult.resultsformat import ResultsFormat
from GenADCS.backends.shared.simulationresult import MonteCarloResult, SatelliteResult, SimulationResult
from GenADCS.backends.shared.simulationresult.record import (
    check_requested_fields,
    drop_unrequested_fields,
    with_actuator_logs,
    with_estimator_records,
)
from GenADCS.backends.shared.split_solver import ignore_thruster_force, warn_thruster_force_ignored
from GenADCS.backends.shared.validation import (
    resolve_estimator_models,
    validate_simulation_config,
    warn_if_j_gravity_unused,
)
from GenADCS.backends.shared.space_weather import warn_if_simulation_leaves_space_weather

__all__ = ["MonteCarloResult", "ResultsFormat", "SatelliteResult", "SimulationResult", "simulate"]


def _prepare_model(satellite, model_satellite, environment):
    """Prepared hardware and ADCS of a model satellite, or ``(None, None)``.

    The model's own dynamics are not prepared: only its geometry and devices
    are read, so it is not checked against the truth dynamics models.
    """
    if model_satellite is None or model_satellite is satellite:
        return None, None
    from .propagation.coupled_propagators._coupled_dynamics import _prepare

    hardware = _prepare(model_satellite, environment, SimpleNamespace(forces=(), torques=()))
    return hardware, model_satellite.adcs


def _model_kwargs(satellite, model_satellite, entries, environment):
    """Keyword arguments that carry the models; empty without a model.

    Each estimator owns its model: ``estimator_models`` holds one
    ``(estimator, model hardware, model ADCS)`` triple per estimator with a
    model, and ``model_runtime``/``model_adcs`` are what the controllers
    assume.
    """
    if model_satellite is satellite:
        model_satellite = None
    if model_satellite is None and all(model is None for _, model in entries):
        return {}
    prepared = {}

    def prepare(model):
        if id(model) not in prepared:
            prepared[id(model)] = _prepare_model(satellite, model, environment)
        return prepared[id(model)]

    model_runtime, model_adcs = (
        prepare(model_satellite) if model_satellite is not None else (None, None)
    )
    triples = [(e, *prepare(model)) for e, model in entries if model is not None]
    return dict(model_runtime=model_runtime, model_adcs=model_adcs, estimator_models=triples)


@records_configuration()
def simulate(satellite, environment, dynamics, state, solver, backend="Rust", resultsformat=None, seed=0,
             model_satellite=None, estimator_models=None):
    """Validate configuration and run the Rust simulation entrypoint.

    ``model_satellite`` is the hardware the controllers and estimators assume
    and ``estimator_models`` gives single estimators their own model; see the
    Python backend's ``simulate``.
    """
    backend = normalize_backend(backend)
    validate_simulation_config(satellite, backend, solver, dynamics)
    entry_models = resolve_estimator_models(satellite, model_satellite, estimator_models, backend)
    return _simulate_validated(
        satellite, environment, dynamics, state, solver, backend, resultsformat, seed,
        model_satellite, entry_models,
    )


def _simulate_validated(
    satellite: Any,
    environment: Any,
    dynamics: Any,
    state: Any,
    solver: Any,
    backend: str,
    resultsformat: ResultsFormat | None,
    seed: SupportsIndex,
    model_satellite: Any,
    entry_models: list[tuple[Any, Any]],
    *,
    fleet_member: bool = False,
) -> SimulationResult:
    """Run with the configuration and model overrides checked at the public entry point."""
    model_kwargs = _model_kwargs(satellite, model_satellite, entry_models, environment)
    split = type(solver).__name__ == "Solver" and getattr(solver, "coupled", None) is None
    if split and ignore_thruster_force(solver):
        warn_thruster_force_ignored(satellite)
    if not fleet_member:
        warn_if_simulation_leaves_space_weather(environment, dynamics, state, solver)
        warn_if_j_gravity_unused(environment, dynamics, solver)
    if resultsformat is None:
        resultsformat = ResultsFormat()
    # The fleet already validated the shared fields, including zero-width members.
    if not fleet_member:
        resultsformat = with_estimator_records(resultsformat, (satellite,))
        check_requested_fields(resultsformat, satellite, environment, dynamics, entry_models=entry_models)
    # The AOCS force and torque fields are rebuilt from the actuator logs.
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
        **model_kwargs,
    )
    return drop_unrequested_fields(result, resultsformat, logged_format)
