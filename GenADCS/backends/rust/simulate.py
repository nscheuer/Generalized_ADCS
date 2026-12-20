"""Rust coupled simulation orchestration exposed through PyO3."""
from types import SimpleNamespace

from GenADCS.backends.shared.onboard_inputs import SingleInputs, flight_view
from GenADCS.backends.shared.preparation import prepare_run, run_options
from GenADCS.backends.shared.simulationresult.configuration import records_configuration
from GenADCS.backends.shared.simulationresult.resultsformat import (
    ResultsFormat,
    single_results_format,
)
from GenADCS.backends.shared.simulationresult import (
    MonteCarloResult,
    SatelliteResult,
    SimulationResult,
)
from GenADCS.backends.shared.simulationresult.record import (
    check_single_biases,
    drop_unrequested_fields,
    with_actuator_logs,
)
from GenADCS.backends.shared.split_solver import ignore_thruster_force, warn_thruster_force_ignored
from GenADCS.backends.shared.validation import (
    warn_if_j_gravity_unused,
    warn_if_initial_wheel_momentum_clipped,
    warn_if_mekf_step_unreliable,
    warn_if_thruster_wildcard,
    warn_if_tf_off_record_grid,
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

    hardware = _prepare(
        model_satellite, environment, SimpleNamespace(forces=(), torques=()), is_model=True
    )
    hardware.model_residual_dipole = getattr(model_satellite, "model_residual_dipole", None)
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
def simulate(
    satellite,
    environment,
    dynamics,
    state,
    solver,
    backend="Rust",
    resultsformat=None,
    seed=0,
    model_satellite=None,
    estimator_models=None,
    *,
    onboard_inputs: SingleInputs = None,
):
    """Validate configuration and run the Rust simulation entrypoint.

    ``model_satellite`` is the hardware the controllers and estimators assume
    and ``estimator_models`` gives single estimators their own model; see the
    Python backend's ``simulate``.
    """
    # Keep the optional PyO3 extension out of package initialization.
    try:
        from ._simulate import simulate as _rust_simulate
    except ModuleNotFoundError as exc:
        if exc.name != "GenADCS.backends.rust._simulate":
            raise
        hint = (
            "From the GenADCS source root, run 'just -f build.rust.just build' in this environment."
        )
        raise ModuleNotFoundError(f"{exc}. {hint}", name=exc.name, path=exc.path) from exc

    backend, seed = run_options(backend, seed, "Rust")
    entry_models = prepare_run(
        satellite,
        environment,
        dynamics,
        solver,
        resultsformat,
        backend,
        model_satellite,
        estimator_models,
    )
    model_kwargs = _model_kwargs(satellite, model_satellite, entry_models, environment)
    split = type(solver).__name__ == "Solver" and getattr(solver, "coupled", None) is None
    if split and ignore_thruster_force(solver):
        warn_thruster_force_ignored(satellite)
    warn_if_simulation_leaves_space_weather(
        environment, dynamics, state, solver, satellite=satellite
    )
    warn_if_j_gravity_unused(environment, dynamics, solver)
    warn_if_mekf_step_unreliable(satellite, solver)
    warn_if_initial_wheel_momentum_clipped(satellite, state)
    warn_if_thruster_wildcard(satellite)
    warn_if_tf_off_record_grid(solver, resultsformat)
    # The AOCS force and torque fields are rebuilt from the actuator logs.
    check_single_biases(resultsformat, satellite, entry_models)
    resultsformat = single_results_format(resultsformat, satellite)
    logged_format = with_actuator_logs(resultsformat, satellite, environment, backend)
    result = _rust_simulate(
        flight_view(satellite, onboard_inputs),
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
