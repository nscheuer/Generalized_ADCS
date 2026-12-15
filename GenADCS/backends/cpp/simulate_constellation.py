"""Constellation simulation entry point for the C++ backend."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

import numpy as np

from GenADCS.backends.shared.backend_names import normalize_backend
from GenADCS.backends.shared.simulationresult.configuration import records_configuration
from GenADCS.backends.shared.simulationresult import SatelliteResult, SimulationResult
from GenADCS.backends.shared.simulationresult.record import (
    check_requested_fields,
    drop_unrequested_fields,
    record_samples,
    with_actuator_logs,
)
from GenADCS.backends.shared.simulationresult.resultsformat import ResultsFormat, with_orbit_record
from GenADCS.backends.shared.space_weather import warn_if_constellation_leaves_space_weather
from GenADCS.backends.shared.validation import (
    normalize_model_satellites,
    run_estimators,
    validate_model_satellite,
    validate_simulation_config,
    warn_if_j_gravity_unused,
    warn_if_mekf_step_unreliable,
)

from .simulate import _as_cpp_adcs, _check_adcs_estimators, _prepare_model, simulate as _cpp_simulate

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


def _normalize_inputs(
    satellites,
    dynamics,
    states: Sequence,
) -> tuple[list, list, list]:
    state_list = list(states)
    if not state_list:
        raise ValueError("states must be a nonempty sequence of State instances")
    n_sats = len(state_list)

    if isinstance(satellites, Sequence) and not isinstance(satellites, (str, bytes)):
        sat_list = list(satellites)
        if len(sat_list) != n_sats:
            raise ValueError(f"expected {n_sats} satellites to match states, got {len(sat_list)}")
    else:
        sat_list = [satellites] * n_sats

    if isinstance(dynamics, Sequence) and not isinstance(dynamics, (str, bytes)):
        dyn_list = list(dynamics)
        if len(dyn_list) != n_sats:
            raise ValueError(f"expected {n_sats} dynamics configs to match states, got {len(dyn_list)}")
    else:
        dyn_list = [dynamics] * n_sats

    return sat_list, dyn_list, state_list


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
    backend = normalize_backend(backend)
    if backend != "C":
        raise ValueError(f"expected C backend, got {backend!r}")

    sat_list, dyn_list, state_list = _normalize_inputs(satellites, dynamics, states)
    epoch_jd = float(state_list[0].orbit.julian_date)
    for idx, st in enumerate(state_list):
        if abs(float(st.orbit.julian_date) - epoch_jd) > 1e-12:
            raise ValueError(f"all states must share the same julian_date (sat {idx} differs)")
    warn_if_constellation_leaves_space_weather(environment, dyn_list, epoch_jd, solver)
    warn_if_j_gravity_unused(environment, dyn_list, solver)

    model_list = normalize_model_satellites(model_satellites, sat_list)
    for sat, dyn, model_sat in zip(sat_list, dyn_list, model_list, strict=True):
        validate_simulation_config(sat, "C", solver, dyn)
        warn_if_mekf_step_unreliable(sat, solver)
        validate_model_satellite(sat, model_sat, "C")

    if resultsformat is None:
        resultsformat = ResultsFormat()
    for sat in sat_list:
        est = getattr(getattr(sat, "adcs", None), "estimator", None)
        if est is not None and est.record:
            resultsformat = replace(resultsformat, **{name: True for name in est.record})

    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or not 0 <= int(seed) < 2**64:
        raise ValueError("seed must be an unsigned 64-bit integer")
    # Before integrating: a field that cannot be recorded must not cost a run.
    # The format is shared, so only the environment and model checks apply.
    for sat, dyn in zip(sat_list, dyn_list):
        check_requested_fields(resultsformat, sat, environment, dyn, hardware=False)
    base_seed = int(seed)
    is_solver = type(solver).__name__ == "Solver"
    coupled_solver = solver.coupled if is_solver else solver
    separate = is_solver and getattr(solver, "coupled", None) is None

    if not separate and coupled_solver is not None and type(coupled_solver.propagator).__name__ == "CoupledRK4Propagator":
        from .propagation._separate import simulate_constellation_coupled
        from .propagation.coupled_propagators._coupled_dynamics import _prepare
        from .propagation.coupled_propagators._state_layout import pack_state

        dt = float(coupled_solver.propagator.dt)
        tf = float(coupled_solver.tf)
        # The AOCS force and torque fields are rebuilt from the actuator logs.
        requested_format = resultsformat
        for sat in sat_list:
            resultsformat = with_actuator_logs(resultsformat, sat, environment, "C")
        diagnostic_fields = {name for name in _DIAGNOSTIC_FIELDS if getattr(resultsformat, name)}

        initials, runtimes, adcss, seeds, obcs = [], [], [], [], []
        model_runtimes, model_adcss = [], []
        for i, (sat, dyn, st, model_sat) in enumerate(
            zip(sat_list, dyn_list, state_list, model_list)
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
            seeds.append((base_seed + i * 0x9E3779B97F4A7C15) & 0xFFFF_FFFF_FFFF_FFFF)
            obcs.append(getattr(sat, "obc", None))
            model_rt, model_adcs = _prepare_model(sat, model_sat, environment)
            model_runtimes.append(model_rt)
            model_adcss.append(model_adcs)

        raw_results = simulate_constellation_coupled(
            initials,
            epoch_jd,
            dt,
            tf,
            resultsformat.N,
            runtimes,
            adcss,
            seeds,
            diagnostic_fields,
            bool(coupled_solver.progress),
            int(coupled_solver.progress_chunk_steps),
            obcs,
            *(
                (model_runtimes, model_adcss)
                if any(m is not None for m in model_runtimes)
                else ()
            ),
        )

        from .propagation._separate import recorded_rows
        sat_results: dict[str, SatelliteResult] = {}
        for i, ((sat, dyn), (times, vectors, sensor_rows)) in enumerate(zip(zip(sat_list, dyn_list), raw_results)):
            # Integration collects the union of logs. Each member needs only its own.
            member_format = with_orbit_record(
                with_actuator_logs(requested_format, sat, environment, "C"), sat
            )
            times_arr = np.asarray(times, dtype=float)
            vectors_arr = np.asarray(vectors, dtype=float)
            on_grid = recorded_rows(times_arr, dt, resultsformat.N)
            s_rows = {name: values[on_grid] for name, values in sensor_rows.items()} if sensor_rows else None
            single = (
                record_samples(times_arr[on_grid], vectors_arr[on_grid], member_format, sat, environment, dyn, epoch_jd, "C",
                               seed=seeds[i], dt=dt)
                if s_rows is None
                else record_samples(times_arr[on_grid], vectors_arr[on_grid], member_format, sat, environment, dyn, epoch_jd, "C", s_rows,
                                    seed=seeds[i], dt=dt)
            )
            sat_results[f"sat_{i:03d}"] = single.satellites["sat_000"]

        return drop_unrequested_fields(
            SimulationResult(
                epoch_jd=epoch_jd,
                N=resultsformat.N,
                backend="C",
                satellites=sat_results,
            ),
            requested_format,
            resultsformat,
        )

    # Fallback for adaptive DOP853 or split Solver
    sat_results = {}
    for i, (sat, dyn, st, model_sat) in enumerate(
        zip(sat_list, dyn_list, state_list, model_list)
    ):
        sat_seed = (base_seed + i * 0x9E3779B97F4A7C15) & 0xFFFF_FFFF_FFFF_FFFF
        single = _cpp_simulate(
            sat, environment, dyn, st, solver, backend="C",
            resultsformat=with_orbit_record(resultsformat, sat), seed=sat_seed,
            **({} if model_sat is None else {"model_satellite": model_sat}),
        )
        sat_results[f"sat_{i:03d}"] = single.satellites["sat_000"]

    return SimulationResult(
        epoch_jd=epoch_jd,
        N=resultsformat.N,
        backend="C",
        satellites=sat_results,
    )
