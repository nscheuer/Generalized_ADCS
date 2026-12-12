"""Simulation entry point for the Numba backend."""

import math
from dataclasses import replace

import numpy as np

from GenADCS.backends.shared.backend_names import normalize_backend
from GenADCS.backends.shared.validation import validate_simulation_config
from GenADCS.backends.shared.simulationresult import SimulationResult
from GenADCS.backends.shared.simulationresult.record import (
    drop_unrequested_fields,
    record_samples,
    with_actuator_logs,
)
from GenADCS.backends.shared.space_weather import warn_if_simulation_leaves_space_weather
from GenADCS.backends.shared.validation import validate_simulation_config

from .config import DynamicsConfig
from .environment import Environment
from .hardware import Satellite
from .hardware.ADCS_subsystem.sensors.sensor_sampling import (
    SENSOR_NAMES,
    expected_reading_width,
    prepare_sensors,
    sensor_ticks,
)
from .helpers.input_output.resultsformat import ResultsFormat
from .helpers.random.philox import validate_seed
from .propagation.attitude_propagators.rk4_attitude_propagator import (
    RK4AttitudePropagator,
)
from .propagation.coupled_propagators.coupled_rk4_propagator import CoupledRK4Propagator
from .propagation.orbital_propagators.keplerian_orbital_propagator import (
    KeplerianOrbitalPropagator,
)
from .propagation.uncoupled import simulate_uncoupled
from GenADCS.backends.shared.split_solver import (
    ignore_thruster_force,
    warn_thruster_force_ignored,
)
from .propagation.attitude_propagators.reference_attitude_propagator import ReferenceAttitudePropagator
from .solver import CoupledSolver, Solver
from .state import State

__all__ = ["SimulationResult", "simulate"]


def recorded_rows(times_s: np.ndarray, dt: float, every: int) -> np.ndarray:
    """Indices of the rows that end a whole step ``k`` with ``k % every == 0``.

    ``k = round(t / dt)`` is an integer, so the selection keeps its resolution
    on long runs. A row ends step ``k`` when its time is ``k * dt`` within the
    relative ``1e-12`` that decides a ``tf`` remainder step, so only a final
    row off the step grid is left out.
    """
    if not math.isfinite(dt) or dt <= 0.0 or isinstance(every, bool) or every < 1:
        raise ValueError("dt must be positive and every a positive integer")
    times_s = np.asarray(times_s, dtype=np.float64)
    steps = np.rint(times_s / dt).astype(np.int64)
    whole = np.abs(times_s - steps * dt) <= 1e-12 * np.maximum(1.0, np.abs(times_s))
    return np.flatnonzero(whole & (steps % every == 0))


def thruster_enabled_rows(masks: np.ndarray, count: int) -> np.ndarray:
    """Unpack the state-machine trace's enable bitmask into one 0/1 column per thruster."""
    masks = np.asarray(masks, dtype=np.int64)
    return ((masks[:, None] >> np.arange(count, dtype=np.int64)) & 1).astype(np.float64)


def simulate(
    satellite: Satellite,
    environment: Environment,
    dynamics: DynamicsConfig,
    state: State,
    solver: CoupledSolver | Solver,
    backend: str = "Python",
    resultsformat: ResultsFormat | None = None,
    seed: int | np.integer = 0,
) -> SimulationResult:
    """Integrate orbit and attitude, sampling sensors in Numba.

    ``seed`` is a 64-bit Philox key.  A sensor's draw is identified by its
    subsystem tick and position in ``satellite.adcs.sensors``; adaptive solver
    substeps and result recording frequency do not advance its random stream.

    ``backend`` is ``"Python"``, ``"C"`` (or ``"cpp"``) or ``"Rust"`` (or
    ``"rust"``); names are case-sensitive.
    """
    backend = normalize_backend(backend)
    validate_simulation_config(satellite, backend)
    validate_simulation_config(satellite, backend)
    if backend == "C":
        from GenADCS.backends.cpp.simulate import simulate as cpp_simulate

        return cpp_simulate(
            satellite, environment, dynamics, state, solver,
            backend=backend, resultsformat=resultsformat, seed=seed,
        )
    if backend == "Rust":
        from GenADCS.backends.rust.simulate import simulate as rust_simulate

        return rust_simulate(
            satellite, environment, dynamics, state, solver,
            backend=backend, resultsformat=resultsformat, seed=seed,
        )
    separate = isinstance(solver, Solver) and solver.coupled is None
    if separate:
        assert isinstance(solver, Solver)
        if not (
            solver.orbital is not None
            and isinstance(solver.orbital.propagator, KeplerianOrbitalPropagator)
            and solver.attitude is not None
            and isinstance(solver.attitude.propagator, (RK4AttitudePropagator, ReferenceAttitudePropagator))
        ):
            raise TypeError(
                "separate simulation requires Keplerian and RK4 attitude propagators"
            )
        dt = solver.orbital.dt
        tf = solver.tf
        ignore_force = ignore_thruster_force(solver)
        if ignore_force:
            warn_thruster_force_ignored(satellite)
    else:
        if isinstance(solver, Solver):
            assert solver.coupled is not None
            solver = solver.coupled
        dt = solver.propagator.dt
        tf = solver.tf
    warn_if_simulation_leaves_space_weather(environment, dynamics, state, solver)
    if resultsformat is None:
        resultsformat = ResultsFormat()
    if satellite.adcs.estimator is not None and satellite.adcs.estimator.record:
        resultsformat = replace(
            resultsformat, **{name: True for name in satellite.adcs.estimator.record}
        )
    orbit_estimator = getattr(satellite.adcs, "orbit_estimator", None)
    if orbit_estimator is not None and orbit_estimator.record:
        resultsformat = replace(
            resultsformat, **{name: True for name in orbit_estimator.record}
        )
    if isinstance(satellite.adcs.N, bool) or satellite.adcs.N < 1:
        raise ValueError("ADCSSubsystem.N must be a positive integer")
    seed = int(validate_seed(seed))
    # The AOCS force and torque fields are rebuilt from the actuator logs.
    requested_format = resultsformat
    resultsformat = with_actuator_logs(resultsformat, satellite, environment, backend)

    sensor_every = (
        satellite.adcs.N
        if satellite.adcs.sensors
        or satellite.adcs.estimator is not None
        or satellite.adcs.controller is not None
        or satellite.adcs.state_machine is not None
        else 0
    )
    # RK4 samples sensors directly at completed steps, without storing those
    # states. DOP853 must stop at sensor boundaries, even between result rows.
    record_every = (
        math.gcd(resultsformat.N, sensor_every)
        if sensor_every
        and not separate
        and not isinstance(solver.propagator, CoupledRK4Propagator)
        else resultsformat.N
    )
    # The OBC state machine ticks every obc.N steps, which DOP853 only reaches
    # if they are stops too. The ADCS state machine ticks with the sensors.
    if (
        not separate
        and not isinstance(solver.propagator, CoupledRK4Propagator)
        and satellite.obc is not None
        and satellite.obc.state_machine is not None
    ):
        record_every = math.gcd(record_every, satellite.obc.N)
    diagnostic_names = (
        "estimated_attitude",
        "estimated_rate",
        "estimated_attitude_covariance",
        "estimated_rate_covariance",
        "measurement_innovation",
        "measurement_innovation_covariance",
        "normalized_innovation_squared",
        "normalized_estimation_error_squared",
        "measurement_residual",
        "kalman_gain",
        "estimated_covariance",
        "expected_reading_missing",
    )
    estimator_flags = sum(
        1 << i
        for i, name in enumerate(diagnostic_names)
        if getattr(resultsformat, name)
    )
    ctrl_log_flags = (
        (1 if (resultsformat.goal_attitude or resultsformat.goal_rate) else 0)
        | (2 if resultsformat.feedforward_torque else 0)
        | (4 if resultsformat.feedforward_attitude else 0)
        | (8 if resultsformat.feedforward_rate else 0)
        | (16 if resultsformat.reference_torque else 0)
        | (32 if resultsformat.commanded_wheel_torque else 0)
        | (64 if resultsformat.commanded_magnetic_dipole else 0)
    )
    if separate:
        assert tf is not None
        integration = simulate_uncoupled(
            state,
            satellite,
            environment,
            dynamics,
            dt,
            tf,
            record_every,
            sensor_every,
            int(seed),
            estimator_flags,
            progress=solver.progress,
            progress_chunk_steps=solver.progress_chunk_steps,
            reference_mode=solver.attitude.propagator.mode if isinstance(solver.attitude.propagator, ReferenceAttitudePropagator) else -1,
            ctrl_log_flags=ctrl_log_flags,
            ignore_thruster_force=ignore_force,
        )
    else:
        integration = solver.propagator.integrate(
            state,
            satellite,
            environment,
            dynamics,
            tf,
            progress=solver.progress,
            progress_chunk_steps=solver.progress_chunk_steps,
            record_every=record_every,
            sensor_every=sensor_every,
            seed=int(seed),
            estimator_flags=estimator_flags,
            ctrl_log_flags=ctrl_log_flags,
        )
    times_s, state_vectors = integration[:2]
    on_grid = recorded_rows(times_s, dt, resultsformat.N)
    times_s = times_s[on_grid]
    state_vectors = state_vectors[on_grid]

    config = prepare_sensors(satellite.adcs.sensors, environment)
    counts, starts = config[-2:]
    sensor_rows: dict[str, np.ndarray] = {}
    ticks = sensor_ticks(times_s, dt, sensor_every)
    for kind, name in enumerate(SENSOR_NAMES):
        width = counts[kind]
        for suffix, source in (
            ("_clean", integration[2] if sensor_every else None),
            ("_reading", integration[3] if sensor_every else None),
        ):
            values = np.full((len(times_s), width), np.nan)
            if source is not None:
                for row, tick in enumerate(ticks):
                    if 0 <= tick < source.shape[0]:
                        values[row] = source[tick, starts[kind] : starts[kind] + width]
            sensor_rows[name + suffix] = values
    if satellite.adcs.estimator is not None:
        from .hardware.ADCS_subsystem.estimator.attitude_estimator import (
            AugmentedAttitudeMEKF,
            AugmentedAttitudeSRUKF,
            AugmentedAttitudeUKF,
        )

        augmented_types = (
            AugmentedAttitudeMEKF,
            AugmentedAttitudeUKF,
            AugmentedAttitudeSRUKF,
        )
        estimates = integration[4]
        is_augmented = isinstance(satellite.adcs.estimator, augmented_types)
        if is_augmented:
            _aug_s, _aug_p, aug_meta, _sbm, _ni = satellite.adcs.estimator.build_augmented_config(
                satellite.adcs.sensors, satellite.geometry.inertia
            )
            n_aug = int(aug_meta[7])
            cov_start = 96 + n_aug
            cov_stop = cov_start + satellite.adcs.estimator.covariance.size
        else:
            # The 7x7 EKF covariance does not fit before the diagnostics at
            # column 43, so the propagators store it after them.
            cov_start = 96 if satellite.adcs.estimator.covariance.size > 36 else 7
            cov_stop = cov_start + satellite.adcs.estimator.covariance.size
        expected_stop = estimates.shape[1] - (42 if orbit_estimator is not None else 0)
        slices_est = [
            ("estimated_attitude", 0, 4),
            ("estimated_rate", 4, 7),
            ("estimated_covariance", cov_start, cov_stop),
            ("estimated_attitude_covariance", 78, 87),
            ("estimated_rate_covariance", 87, 96),
            ("measurement_innovation", 43, 46),
            ("measurement_innovation_covariance", 46, 55),
            ("normalized_innovation_squared", 55, 56),
            ("normalized_estimation_error_squared", 56, 57),
            ("measurement_residual", 57, 60),
            ("kalman_gain", 60, 78),
            # One column per fine Sun or Earth sensor, after everything else
            # except the orbit estimate, which keeps the last 42 columns.
            (
                "expected_reading_missing",
                expected_stop - expected_reading_width(config),
                expected_stop,
            ),
        ]
        if is_augmented:
            n_bias = int(aug_meta[0])
            slices_est.append(("estimated_sensor_biases", 96, 96 + n_bias))
            if aug_meta[1] == 1:
                idx_j = int(aug_meta[2])
                slices_est.append(("estimated_inertia", 96 + idx_j, 96 + idx_j + 6))
            if aug_meta[3] == 1:
                idx_d = int(aug_meta[4])
                slices_est.append(("estimated_residual_dipole", 96 + idx_d, 96 + idx_d + 3))
            if aug_meta[5] == 1:
                idx_t = int(aug_meta[6])
                slices_est.append(("estimated_external_torque", 96 + idx_t, 96 + idx_t + 3))
        for name, start, stop in slices_est:
            if not getattr(resultsformat, name, False):
                continue
            values = np.full((len(times_s), stop - start), np.nan)
            for row, tick in enumerate(ticks):
                if 0 <= tick < estimates.shape[0]:
                    values[row] = estimates[tick, start:stop]
            sensor_rows[name] = values
    if orbit_estimator is not None:
        estimates = integration[4]
        orbit_start = estimates.shape[1] - 42
        for name, start, stop in (
            ("estimated_position", orbit_start, orbit_start + 3),
            ("estimated_velocity", orbit_start + 3, orbit_start + 6),
            ("estimated_orbit_covariance", orbit_start + 6, orbit_start + 42),
        ):
            if not getattr(resultsformat, name, False):
                continue
            values = np.full((len(times_s), stop - start), np.nan)
            for row, time in enumerate(times_s):
                tick = round(time / (dt * sensor_every))
                if (
                    tick < estimates.shape[0]
                    and abs(time - tick * dt * sensor_every) < 1e-9
                ):
                    values[row] = estimates[tick, start:stop]
            sensor_rows[name] = values
    sm_idx = -4 if ctrl_log_flags else -1
    if getattr(resultsformat, "obc_mode", False):
        if satellite.obc is None or satellite.obc.state_machine is None:
            raise ValueError("obc_mode requires an OBCSubsystem with a state_machine")
        sensor_rows["obc_mode"] = integration[sm_idx][on_grid, 0:1].astype(np.float64)
    if getattr(resultsformat, "adcs_mode", False):
        if satellite.adcs.state_machine is None and (satellite.obc is None or satellite.obc.state_machine is None):
            raise ValueError("adcs_mode requires an ADCS or OBC state_machine")
        sensor_rows["adcs_mode"] = integration[sm_idx][on_grid, 1:2].astype(np.float64)
    if getattr(resultsformat, "adcs_goal", False):
        if satellite.adcs.state_machine is None and (satellite.obc is None or satellite.obc.state_machine is None):
            raise ValueError("adcs_goal requires an ADCS or OBC state_machine")
        sensor_rows["adcs_goal"] = integration[sm_idx][on_grid, 2:3].astype(np.float64)
    if ctrl_log_flags:
        ctrl_log, cmd_wheel_log, cmd_dipole_log = integration[-3:]
        for name, start, stop in (
            ("goal_attitude", 0, 4),
            ("goal_rate", 4, 7),
            ("feedforward_torque", 7, 10),
            ("feedforward_attitude", 10, 14),
            ("feedforward_rate", 14, 17),
            ("reference_torque", 17, 20),
        ):
            if getattr(resultsformat, name):
                sensor_rows[name] = ctrl_log[on_grid, start:stop]
        if resultsformat.commanded_wheel_torque:
            sensor_rows["commanded_wheel_torque"] = cmd_wheel_log[on_grid]
        if resultsformat.commanded_magnetic_dipole:
            sensor_rows["commanded_magnetic_dipole"] = cmd_dipole_log[on_grid]
    if resultsformat.thruster_enabled and (
        satellite.adcs.state_machine is not None
        or (satellite.obc is not None and satellite.obc.state_machine is not None)
    ):
        sensor_rows["thruster_enabled"] = thruster_enabled_rows(
            integration[sm_idx][on_grid, 3], len(satellite.adcs.thrusters)
        )
    result = record_samples(
        times_s,
        state_vectors,
        resultsformat,
        satellite,
        environment,
        dynamics,
        state.orbit.julian_date,
        backend,
        sensor_rows,
        seed=int(seed),
        dt=float(dt),
        thruster_force_applied=not (separate and ignore_force),
    )
    return drop_unrequested_fields(result, requested_format, resultsformat)
