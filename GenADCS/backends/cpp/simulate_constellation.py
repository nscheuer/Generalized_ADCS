"""Constellation simulation entry point for the C++ backend."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from GenADCS.backends.shared.constellation import member_threads
from GenADCS.backends.shared.native_constellation import Members, simulate_native_constellation
from GenADCS.backends.shared.simulationresult import SimulationResult
from GenADCS.backends.shared.simulationresult.configuration import records_configuration
from GenADCS.backends.shared.simulationresult.resultsformat import ResultsFormat
from GenADCS.backends.shared.validation import run_estimators

from .simulate import _as_cpp_adcs, _check_adcs_estimators, _prepare_model, simulate

__all__ = ["simulate_constellation"]

_DIAGNOSTIC_FIELDS = (
    "estimated_attitude", "estimated_rate", "estimated_covariance",
    "estimated_attitude_covariance", "estimated_rate_covariance",
    "estimated_sensor_biases", "estimated_inertia",
    "estimated_residual_dipole", "estimated_external_torque",
    "estimated_position", "estimated_velocity", "estimated_orbit_covariance",
    "measurement_innovation", "measurement_innovation_covariance",
    "normalized_innovation_squared", "normalized_estimation_error_squared",
    "measurement_residual", "kalman_gain", "expected_reading_missing",
    "obc_mode", "adcs_mode", "adcs_goal",
    "goal_attitude", "goal_rate",
    "feedforward_torque", "feedforward_attitude", "feedforward_rate",
    "reference_torque", "commanded_wheel_torque", "commanded_magnetic_dipole",
    "thruster_enabled",
)


def _integrate_rk4(members: Members, environment, epoch_jd, solver, resultsformat):
    from .propagation._separate import recorded_rows, simulate_constellation_coupled
    from .propagation.coupled_propagators._coupled_dynamics import _prepare
    from .propagation.coupled_propagators._state_layout import pack_state

    initials, runtimes, adcss, obcs, model_runtimes, model_adcss = [], [], [], [], [], []
    for sat, dyn, st, model_sat in zip(
        members.satellites, members.dynamics, members.states, members.models, strict=True
    ):
        rt = _prepare(sat, environment, dyn)
        initials.append(pack_state(st, rt.wheel_commands.size))
        runtimes.append(rt)
        _check_adcs_estimators(sat.adcs, environment)
        # The member's estimator takes its default control noise from
        # the actuators of its own model.
        adcss.append(
            _as_cpp_adcs(sat.adcs)
            if model_sat is None or model_sat is sat
            else _as_cpp_adcs(
                sat.adcs, {id(est): model_sat.adcs for est in run_estimators(sat.adcs)}
            )
        )
        obcs.append(getattr(sat, "obc", None))
        model_rt, model_adcs = _prepare_model(sat, model_sat, environment)
        model_runtimes.append(model_rt)
        model_adcss.append(model_adcs)

    raw_results = simulate_constellation_coupled(
        initials,
        epoch_jd,
        float(solver.propagator.dt),
        float(solver.tf),
        resultsformat.N,
        runtimes,
        adcss,
        members.seeds,
        {name for name in _DIAGNOSTIC_FIELDS if getattr(resultsformat, name)},
        bool(solver.progress),
        int(solver.progress_chunk_steps),
        obcs,
        *((model_runtimes, model_adcss) if any(m is not None for m in model_runtimes) else ()),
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
    backend: str = "C",
    resultsformat: ResultsFormat | None = None,
    seed: int | np.integer = 0,
    model_satellites=None,
) -> SimulationResult:
    """Simulate a constellation of satellites synchronously in C++.

    ``model_satellites`` is broadcast like ``satellites``; see the Python
    backend's ``simulate_constellation``.
    """
    return simulate_native_constellation(
        satellites, environment, dynamics, states, solver, backend, resultsformat, seed,
        model_satellites, expected="C", label="C", integrate_rk4=_integrate_rk4, simulate=simulate,
    )
