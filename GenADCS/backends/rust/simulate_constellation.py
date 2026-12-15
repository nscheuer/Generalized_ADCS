"""Constellation simulation entry point for the Rust backend."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
import math

import numpy as np

from GenADCS.backends.shared.backend_names import normalize_backend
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
    validate_model_satellite,
    validate_simulation_config,
    warn_if_j_gravity_unused,
)

from .simulate import _prepare_model, simulate as _rust_simulate

__all__ = ["simulate_constellation"]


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
) -> SimulationResult:
    """Simulate a constellation of satellites synchronously in Rust.

    ``model_satellites`` is broadcast like ``satellites``; see the Python
    backend's ``simulate_constellation``.
    """
    backend = normalize_backend(backend)
    if backend != "Rust":
        raise ValueError(f"expected Rust backend, got {backend!r}")

    sat_list, dyn_list, state_list = _normalize_inputs(satellites, dynamics, states)
    epoch_jd = float(state_list[0].orbit.julian_date)
    for idx, st in enumerate(state_list):
        if abs(float(st.orbit.julian_date) - epoch_jd) > 1e-12:
            raise ValueError(f"all states must share the same julian_date (sat {idx} differs)")
    warn_if_constellation_leaves_space_weather(environment, dyn_list, epoch_jd, solver)
    warn_if_j_gravity_unused(environment, dyn_list, solver)

    model_list = normalize_model_satellites(model_satellites, sat_list)
    for sat, model_sat in zip(sat_list, model_list):
        validate_simulation_config(sat, "Rust")
        validate_model_satellite(sat, model_sat, "Rust")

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
        from .propagation.coupled_propagators._coupled import simulate_constellation_coupled
        from .propagation.coupled_propagators._coupled_dynamics import _prepare
        from .propagation.coupled_propagators._state_layout import pack_state
        from .state import State as RustState

        dt = float(coupled_solver.propagator.dt)
        tf = float(coupled_solver.tf)
        # The AOCS force and torque fields are rebuilt from the actuator logs.
        requested_format = resultsformat
        for sat in sat_list:
            resultsformat = with_actuator_logs(resultsformat, sat, environment, "Rust")
        ctrl_log_flags = 0
        for attr, bit in (
            ("goal_attitude", 1),
            ("goal_rate", 2),
            ("feedforward_torque", 4),
            ("feedforward_attitude", 8),
            ("feedforward_rate", 16),
            ("reference_torque", 32),
            ("commanded_wheel_torque", 64),
            ("commanded_magnetic_dipole", 128),
            ("mode_transitions", 256),
            ("thruster_enabled", 512),
        ):
            if getattr(resultsformat, attr, False):
                ctrl_log_flags |= bit

        mu = float(environment.planetary_body.gravitational_parameter)
        nees = bool(getattr(resultsformat, "normalized_estimation_error_squared", False))

        ys, sensor_everys, runtimes, sensorss, seeds, estimators, adcss, obcs = (
            [], [], [], [], [], [], [], []
        )
        model_runtimes, model_adcss = [], []
        stride = resultsformat.N
        for i, (sat, dyn, st, model_sat) in enumerate(
            zip(sat_list, dyn_list, state_list, model_list)
        ):
            rust_st = st if isinstance(st, RustState) else RustState.from_python(st)
            rt = _prepare(sat, environment, dyn)
            ys.append(pack_state(rust_st, len(rt.wheel_commands)))
            adcs = sat.adcs
            sensor_n = int(adcs.N)
            has_sensor = bool(getattr(adcs, "sensors", None))
            est = getattr(adcs, "estimator", None)
            has_ctrl = getattr(adcs, "controller", None) is not None
            has_adcs_sm = getattr(adcs, "state_machine", None) is not None
            obc = getattr(sat, "obc", None)
            # An OBC without a state machine has no modes and takes no part in the loop.
            has_obc = obc is not None and getattr(obc, "state_machine", None) is not None
            eff_sensor_every = sensor_n if (has_sensor or est is not None or has_ctrl or has_adcs_sm or has_obc) else 0
            if has_sensor or est is not None or has_ctrl or has_adcs_sm:
                stride = math.gcd(stride, sensor_n)
            if has_obc and getattr(obc, "N", 0) > 0:
                stride = math.gcd(stride, int(obc.N))
            sensor_everys.append(eff_sensor_every)
            runtimes.append(rt)
            sensorss.append(adcs.sensors)
            seeds.append((base_seed + i * 0x9E3779B97F4A7C15) & 0xFFFF_FFFF_FFFF_FFFF)
            estimators.append(est)
            adcss.append(adcs)
            obcs.append(obc)
            model_rt, model_adcs = _prepare_model(sat, model_sat, environment)
            model_runtimes.append(model_rt)
            model_adcss.append(model_adcs)

        raw_results = simulate_constellation_coupled(
            ys,
            epoch_jd,
            dt,
            tf,
            stride,
            sensor_everys,
            runtimes,
            sensorss,
            environment,
            seeds,
            estimators,
            nees=nees,
            progress=bool(coupled_solver.progress),
            progress_chunk_steps=int(coupled_solver.progress_chunk_steps),
            adcss=adcss,
            obcs=obcs,
            ctrl_log_flags=ctrl_log_flags,
            mu=mu,
            **(
                dict(model_runtimes=model_runtimes, model_adcss=model_adcss)
                if any(m is not None for m in model_runtimes)
                else {}
            ),
        )

        from ._simulate import recorded_rows
        sat_results: dict[str, SatelliteResult] = {}
        for i, ((sat, dyn), (times, vectors, sensor_rows)) in enumerate(zip(zip(sat_list, dyn_list), raw_results)):
            # Integration collects the union of logs. Each member needs only its own.
            member_format = with_orbit_record(
                with_actuator_logs(requested_format, sat, environment, "Rust"), sat
            )
            times_arr = np.asarray(times, dtype=float)
            vectors_arr = np.asarray(vectors, dtype=float)
            on_grid = recorded_rows(times_arr, dt, resultsformat.N)
            s_rows = {name: np.asarray(values)[on_grid] for name, values in sensor_rows.items()} if sensor_rows else None
            single = (
                record_samples(times_arr[on_grid], vectors_arr[on_grid], member_format, sat, environment, dyn, epoch_jd, "Rust",
                               seed=seeds[i], dt=dt)
                if s_rows is None
                else record_samples(times_arr[on_grid], vectors_arr[on_grid], member_format, sat, environment, dyn, epoch_jd, "Rust", s_rows,
                                    seed=seeds[i], dt=dt)
            )
            sat_results[f"sat_{i:03d}"] = single.satellites["sat_000"]

        return drop_unrequested_fields(
            SimulationResult(
                epoch_jd=epoch_jd,
                N=resultsformat.N,
                backend="Rust",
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
        single = _rust_simulate(
            sat, environment, dyn, st, solver, backend="Rust",
            resultsformat=with_orbit_record(resultsformat, sat), seed=sat_seed,
            **({} if model_sat is None else {"model_satellite": model_sat}),
        )
        sat_results[f"sat_{i:03d}"] = single.satellites["sat_000"]

    return SimulationResult(
        epoch_jd=epoch_jd,
        N=resultsformat.N,
        backend="Rust",
        satellites=sat_results,
    )
