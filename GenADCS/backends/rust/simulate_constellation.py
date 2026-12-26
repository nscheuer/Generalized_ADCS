"""Constellation simulation entry point for the Rust backend."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from GenADCS.backends.shared.onboard_inputs import FleetInputs
from GenADCS.backends.shared.constellation import member_threads
from GenADCS.backends.shared.native_constellation import Members, simulate_native_constellation
from GenADCS.backends.shared.simulationresult import SimulationResult
from GenADCS.backends.shared.simulationresult.configuration import records_configuration
from GenADCS.backends.shared.simulationresult.field_specs import rust_control_flags
from GenADCS.backends.shared.simulationresult.resultsformat import ResultsFormat

from .simulate import _prepare_model, simulate

__all__ = ["simulate_constellation"]


def _sensor_every(sat) -> int:
    """Steps between sensor ticks, or zero without anything that runs on them."""
    adcs, obc = sat.adcs, getattr(sat, "obc", None)
    active = (
        bool(getattr(adcs, "sensors", None))
        # The flight view carries _wheel_speed_config when wheel momentum is
        # measured; sampling must run even with no sensors/estimator/controller.
        or getattr(sat, "_wheel_speed_config", None) is not None
        or getattr(adcs, "estimator", None) is not None
        or getattr(adcs, "controller", None) is not None
        or getattr(adcs, "state_machine", None) is not None
        # An OBC without a state machine has no modes and takes no part in the loop.
        or (obc is not None and getattr(obc, "state_machine", None) is not None)
    )
    return int(adcs.N) if active else 0


def _integrate_rk4(members: Members, environment, epoch_jd, solver, resultsformat):
    from ._simulate import recorded_rows
    from .propagation.coupled_propagators._coupled import simulate_constellation_coupled
    from .propagation.coupled_propagators._coupled_dynamics import _prepare
    from .propagation.coupled_propagators._state_layout import pack_state
    from .state import State as RustState

    initials, runtimes, model_runtimes, model_adcss = [], [], [], []
    for sat, dyn, st, model_sat in zip(
        members.satellites, members.dynamics, members.states, members.models, strict=True
    ):
        rust_st = st if isinstance(st, RustState) else RustState.from_python(st)
        rt = _prepare(sat, environment, dyn)
        initials.append(pack_state(rust_st, len(rt.wheel_commands)))
        runtimes.append(rt)
        model_rt, model_adcs = _prepare_model(sat, model_sat, environment)
        model_runtimes.append(model_rt)
        model_adcss.append(model_adcs)

    adcss = [sat.adcs for sat in members.satellites]
    raw_results = simulate_constellation_coupled(
        initials,
        epoch_jd,
        float(solver.propagator.dt),
        float(solver.tf),
        resultsformat.N,
        [_sensor_every(sat) for sat in members.satellites],
        runtimes,
        [adcs.sensors for adcs in adcss],
        environment,
        members.seeds,
        [getattr(adcs, "estimator", None) for adcs in adcss],
        nees=resultsformat.normalized_estimation_error_squared,
        progress=bool(solver.progress),
        progress_chunk_steps=int(solver.progress_chunk_steps),
        adcss=adcss,
        obcs=[getattr(sat, "obc", None) for sat in members.satellites],
        ctrl_log_flags=rust_control_flags(resultsformat),
        mu=float(environment.planetary_body.gravitational_parameter),
        **(
            {"model_runtimes": model_runtimes, "model_adcss": model_adcss}
            if any(m is not None for m in model_runtimes)
            else {}
        ),
        threads=member_threads(len(initials)),
    )
    return raw_results, recorded_rows


@records_configuration(constellation=True)
def simulate_constellation(
    satellites,
    environment,
    dynamics,
    states: Sequence,
    solver,
    backend: str = "Rust",
    resultsformat: ResultsFormat | None = None,
    seed: int | np.integer = 0,
    model_satellites=None,
    estimator_models=None,
    *,
    onboard_inputs: FleetInputs = None,
) -> SimulationResult:
    """Simulate a constellation of satellites synchronously in Rust.

    ``model_satellites`` is broadcast like ``satellites``; see the Python
    backend's ``simulate_constellation``. ``estimator_models`` takes one mapping
    or iterable of pairs per spacecraft, in state order.
    """
    return simulate_native_constellation(
        satellites,
        environment,
        dynamics,
        states,
        solver,
        backend,
        resultsformat,
        seed,
        model_satellites,
        estimator_models=estimator_models,
        onboard_inputs=onboard_inputs,
        expected="Rust",
        integrate_rk4=_integrate_rk4,
        simulate=simulate,
    )
