"""Simulation entry point for the Numba backend."""

import math
from dataclasses import replace

import numpy as np

from GenADCS.backends.shared.backend_names import normalize_backend
from GenADCS.backends.shared.simulationresult.configuration import records_configuration
from GenADCS.backends.shared.simulationresult import MonteCarloResult, SimulationResult
from GenADCS.backends.shared.simulationresult.record import (
    check_requested_fields,
    drop_unrequested_fields,
    record_samples,
    with_actuator_logs,
)
from GenADCS.backends.shared.space_weather import warn_if_simulation_leaves_space_weather
from GenADCS.backends.shared.validation import (
    resolve_estimator_models,
    validate_simulation_config,
    warn_if_j_gravity_unused,
)

from .config import DynamicsConfig
from .environment import Environment
from .hardware import CustomEstimator, Satellite
from .hardware.ADCS_subsystem.estimator.orbit_estimator.base import ORBIT_RECORD_WIDTH
from .hardware.ADCS_subsystem.sensors.sensor_sampling import (
    SENSOR_NAMES,
    SensorConfig,
    expected_reading_width,
    prepare_sensors,
    sensor_ticks,
)
from .helpers.input_output.resultsformat import ResultsFormat
from .helpers.math.time._time_grid import GRID_RTOL
from .helpers.random.philox import validate_seed
from .propagation.attitude_propagators.rk4_attitude_propagator import (
    RK4AttitudePropagator,
)
from .propagation.coupled_propagators.coupled_rk4_propagator import CoupledRK4Propagator
from .propagation.orbital_propagators.keplerian_orbital_propagator import (
    KeplerianOrbitalPropagator,
)
from .propagation.orbital_propagators.sgp4_orbital_propagator import (
    SGP4OrbitalPropagator,
    bstar_from_dynamics,
)
from .propagation._sensor_history import history_stride
from .propagation.uncoupled import simulate_uncoupled
from GenADCS.backends.shared.split_solver import (
    ignore_thruster_force,
    warn_thruster_force_ignored,
)
from .propagation.attitude_propagators.reference_attitude_propagator import ReferenceAttitudePropagator
from .solver import CoupledSolver, Solver
from .state import State

__all__ = ["MonteCarloResult", "SimulationResult", "simulate"]


def _record_sensors(
    resultsformat: ResultsFormat,
    config: SensorConfig,
    ticks: np.ndarray,
    clean: np.ndarray | None,
    reading: np.ndarray | None,
) -> dict[str, np.ndarray]:
    """Gather only requested sensor fields, leaving rows between ticks as NaN."""
    counts, starts = config[-2:]
    sensor_rows: dict[str, np.ndarray] = {}
    for kind, name in enumerate(SENSOR_NAMES):
        start, width = starts[kind], counts[kind]
        for suffix, source in (("_clean", clean), ("_reading", reading)):
            field = name + suffix
            if not getattr(resultsformat, field):
                continue
            values = np.full((len(ticks), width), np.nan)
            sensor_rows[field] = values
            if source is None or width == 0:
                continue
            # Bound the temporary float64 gather to 1 MiB (or one wide row).
            block_size = max(1, (1 << 20) // (width * values.itemsize))
            for first in range(0, len(ticks), block_size):
                block = ticks[first : first + block_size]
                valid = (block >= 0) & (block < source.shape[0])
                target = values[first : first + block_size]
                target[valid] = source[block[valid], start : start + width]
    return sensor_rows


def _record_orbit_estimates(
    sensor_rows: dict[str, np.ndarray],
    resultsformat: ResultsFormat,
    estimates: np.ndarray,
    ticks: np.ndarray,
) -> None:
    """Sample the trailing orbit-estimate columns on this member's sensor ticks."""
    start = estimates.shape[1] - ORBIT_RECORD_WIDTH
    valid = (ticks >= 0) & (ticks < estimates.shape[0])
    for name, first, last in (
        ("estimated_position", 0, 3),
        ("estimated_velocity", 3, 6),
        ("estimated_orbit_covariance", 6, ORBIT_RECORD_WIDTH),
    ):
        if getattr(resultsformat, name):
            values = np.full((len(ticks), last - first), np.nan)
            values[valid] = estimates[ticks[valid], start + first : start + last]
            sensor_rows[name] = values


def recorded_rows(times_s: np.ndarray, dt: float, every: int) -> np.ndarray:
    """Indices of the rows that end a whole step ``k`` with ``k % every == 0``.

    ``k = round(t / dt)`` is an integer, so the selection keeps its resolution
    on long runs. A row ends step ``k`` when its time is ``k * dt`` within the
    same rounding tolerance used to split ``tf`` into steps, so only a final
    row off the step grid is left out.
    """
    if not math.isfinite(dt) or dt <= 0.0 or isinstance(every, bool) or every < 1:
        raise ValueError("dt must be positive and every a positive integer")
    times_s = np.asarray(times_s, dtype=np.float64)
    steps = np.rint(times_s / dt).astype(np.int64)
    whole = np.abs(times_s - steps * dt) <= GRID_RTOL * np.abs(times_s)
    return np.flatnonzero(whole & (steps % every == 0))


def thruster_enabled_rows(masks: np.ndarray, count: int) -> np.ndarray:
    """Unpack the state-machine trace's enable bitmask into one 0/1 column per thruster."""
    masks = np.asarray(masks, dtype=np.int64)
    return ((masks[:, None] >> np.arange(count, dtype=np.int64)) & 1).astype(np.float64)


@records_configuration()
def simulate(
    satellite: Satellite,
    environment: Environment,
    dynamics: DynamicsConfig,
    state: State,
    solver: CoupledSolver | Solver,
    backend: str = "Python",
    resultsformat: ResultsFormat | None = None,
    seed: int | np.integer = 0,
    model_satellite: Satellite | None = None,
    estimator_models=None,
) -> SimulationResult:
    """Integrate orbit and attitude on the selected backend.

    Set ``state.orbit.julian_date`` to the initial Julian date in UTC.
    The solver uses seconds from that epoch. The returned ``SimulationResult``
    stores it as ``epoch_jd`` and gives each satellite's elapsed times in
    ``times_s``. Use ``resultsformat`` to select fields and a recording interval.

    ``seed`` is a 64-bit Philox key.  A sensor's draw is identified by its
    subsystem tick and position in ``satellite.adcs.sensors``; adaptive solver
    substeps and result recording frequency do not advance its random stream.

    ``backend`` is ``"Python"``, ``"C"`` (or ``"cpp"``) or ``"Rust"`` (or
    ``"rust"``); names are case-sensitive.

    ``model_satellite`` is the hardware the flight software assumes (0.2.2's
    estimated satellite). The plant always integrates ``satellite`` and its
    sensors sample the truth. From the model come the inertia, the wheel and
    magnetorquer axes, rotor inertias and limits, and every sensor's
    mounting, misalignment, bias, noise and limits. The flight software
    (``adcs.controller``, ``estimator``, ``state_machine``, ``N`` and
    ``obc``) always comes from ``satellite``; the model's are ignored. The
    model must list the same devices (count, class and name, in order).

    Each estimator owns its model. ``estimator_models`` is a mapping or an
    iterable of ``(estimator, model satellite)`` pairs naming
    ``adcs.estimator`` or a mode's ``estimator`` by the object itself; an
    estimator it does not name assumes ``model_satellite``. A ``None`` model
    is the truth satellite. The controllers always assume
    ``model_satellite``. With neither argument the result is unchanged.
    """
    backend = normalize_backend(backend)
    validate_simulation_config(satellite, backend, solver, dynamics)
    entry_models = resolve_estimator_models(
        satellite, model_satellite, estimator_models, backend
    )
    if model_satellite is satellite:
        model_satellite = None
    # Forward the resolved pairs. A generator has already been exhausted
    # by validation, and a None entry must still override the default.
    has_model = model_satellite is not None or any(m is not None for _, m in entry_models)
    model_kwargs = (
        {"model_satellite": model_satellite, "estimator_models": entry_models}
        if has_model
        else {}
    )
    if backend == "C":
        from GenADCS.backends.cpp.simulate import simulate as cpp_simulate

        return cpp_simulate(
            satellite, environment, dynamics, state, solver,
            backend=backend, resultsformat=resultsformat, seed=seed,
            **model_kwargs,
        )
    if backend == "Rust":
        from GenADCS.backends.rust.simulate import simulate as rust_simulate

        return rust_simulate(
            satellite, environment, dynamics, state, solver,
            backend=backend, resultsformat=resultsformat, seed=seed,
            **model_kwargs,
        )
    separate = isinstance(solver, Solver) and solver.coupled is None
    if separate:
        assert isinstance(solver, Solver)
        if not (
            solver.orbital is not None
            and isinstance(
                solver.orbital.propagator,
                (KeplerianOrbitalPropagator, SGP4OrbitalPropagator),
            )
            and solver.attitude is not None
            and isinstance(solver.attitude.propagator, (RK4AttitudePropagator, ReferenceAttitudePropagator))
        ):
            raise TypeError(
                "separate simulation requires a Keplerian or SGP4 orbit propagator "
                "and an RK4 or reference attitude propagator"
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
    warn_if_j_gravity_unused(environment, dynamics, solver)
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
    # Keep the np.uint64 form: plain Python ints >= 2**63 overflow numba's
    # int64 specialization, while np.uint64 compiles a uint64 kernel.
    seed = validate_seed(seed)
    # Before integrating: a field that cannot be recorded must not cost a run.
    check_requested_fields(resultsformat, satellite, environment, dynamics)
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
    estimator_flags, ctrl_log_flags = _log_flags(resultsformat, (satellite,))
    if separate:
        assert tf is not None
        sgp4_record = None
        if isinstance(solver.orbital.propagator, SGP4OrbitalPropagator):
            sgp4_record = solver.orbital.propagator.bind(
                state.orbit, bstar_from_dynamics(satellite, dynamics)
            )
        integration = simulate_uncoupled(
            state,
            satellite,
            environment,
            dynamics,
            dt,
            tf,
            record_every,
            sensor_every,
            seed,
            estimator_flags,
            progress=solver.progress,
            progress_chunk_steps=solver.progress_chunk_steps,
            reference_mode=solver.attitude.propagator.mode if isinstance(solver.attitude.propagator, ReferenceAttitudePropagator) else -1,
            ctrl_log_flags=ctrl_log_flags,
            output_every=resultsformat.N,
            ignore_thruster_force=ignore_force,
            sgp4_record=sgp4_record,
            **model_kwargs,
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
            seed=seed,
            estimator_flags=estimator_flags,
            ctrl_log_flags=ctrl_log_flags,
            output_every=resultsformat.N,
            **model_kwargs,
        )
    times_s, state_vectors = integration[:2]
    on_grid = recorded_rows(times_s, dt, resultsformat.N)
    times_s = times_s[on_grid]
    state_vectors = state_vectors[on_grid]

    config = prepare_sensors(satellite.adcs.sensors, environment)
    ticks = sensor_ticks(times_s, dt, sensor_every)
    ticks //= history_stride(sensor_every, resultsformat.N)
    sensor_rows = _record_sensors(
        resultsformat,
        config,
        ticks,
        integration[2] if sensor_every else None,
        integration[3] if sensor_every else None,
    )
    _adcs_sm = satellite.adcs.state_machine
    _mode_estimators = (
        [m.estimator for m in _adcs_sm.modes if m.estimator is not None]
        if _adcs_sm is not None
        else []
    )
    if satellite.adcs.estimator is not None or _mode_estimators:
        from .hardware.ADCS_subsystem.estimator.runtime import build_estimator_table

        estimates = integration[4]
        # One layout for every estimator of the run (subsystem and modes):
        # the covariance columns fit the largest one, the augmented columns
        # the shared augmented layout.
        est_table, _ = build_estimator_table(
            satellite.adcs, satellite.geometry.inertia, entry_models
        )
        cov_start, cov_width = est_table.record_layout()
        cov_stop = cov_start + cov_width
        aug_meta = est_table.augmented_meta()
        is_augmented = aug_meta is not None
        skipped_stop = estimates.shape[1] - (
            ORBIT_RECORD_WIDTH if orbit_estimator is not None else 0
        )
        expected_stop = skipped_stop - (
            config[0].size if resultsformat.skipped_measurements else 0
        )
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
            # One column per fine Sun or Earth sensor, then one per sensor.
            # The orbit estimate keeps the last 42 columns.
            (
                "expected_reading_missing",
                expected_stop - expected_reading_width(config),
                expected_stop,
            ),
            ("skipped_measurements", expected_stop, skipped_stop),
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
        _record_orbit_estimates(sensor_rows, resultsformat, integration[4], ticks)
    elif satellite.adcs.estimator is None and not _mode_estimators:
        # No estimator at all: record the requested estimate diagnostics as
        # NaN at the standard (MEKF) widths, but only when a core estimate
        # field is requested. This mirrors the C++ backend, whose sampler
        # allocates the estimate columns only when one of the five core
        # fields is present (otherwise the keys stay out of sensor_samples
        # and record() raises "requires an estimator").
        core_estimate_fields = (
            "estimated_attitude",
            "estimated_rate",
            "estimated_covariance",
            "estimated_attitude_covariance",
            "estimated_rate_covariance",
        )
        if any(getattr(resultsformat, name, False) for name in core_estimate_fields):
            for name, width in (
                ("estimated_attitude", 4),
                ("estimated_rate", 3),
                ("estimated_covariance", 36),
                ("estimated_attitude_covariance", 9),
                ("estimated_rate_covariance", 9),
                ("measurement_innovation", 3),
                ("measurement_innovation_covariance", 9),
                ("normalized_innovation_squared", 1),
                ("normalized_estimation_error_squared", 1),
                ("measurement_residual", 3),
                ("kalman_gain", 18),
            ):
                if getattr(resultsformat, name, False):
                    sensor_rows[name] = np.full((len(times_s), width), np.nan)
            if getattr(resultsformat, "expected_reading_missing", False):
                sensor_rows["expected_reading_missing"] = np.full(
                    (len(times_s), expected_reading_width(config)), np.nan
                )
            if resultsformat.skipped_measurements:
                sensor_rows["skipped_measurements"] = np.full(
                    (len(times_s), config[0].size), np.nan
                )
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
        _record_controls(sensor_rows, resultsformat, on_grid, *integration[-3:])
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


def _log_flags(resultsformat: ResultsFormat, satellites) -> tuple[int, int]:
    """Select the same estimator diagnostics and control logs for both entry points."""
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
        "skipped_measurements",
    )
    estimator_flags = sum(
        1 << i
        for i, name in enumerate(diagnostic_names)
        if getattr(resultsformat, name)
    )
    # Validate the full set before any member of a constellation gets its first tick.
    if estimator_flags & 0x13F0 and any(
        isinstance(satellite.adcs.estimator, CustomEstimator) for satellite in satellites
    ):
        raise ValueError("CustomEstimator does not supply Kalman filter diagnostics")
    ctrl_log_flags = (
        (1 if (resultsformat.goal_attitude or resultsformat.goal_rate) else 0)
        | (2 if resultsformat.feedforward_torque else 0)
        | (4 if resultsformat.feedforward_attitude else 0)
        | (8 if resultsformat.feedforward_rate else 0)
        | (16 if resultsformat.reference_torque else 0)
        | (32 if resultsformat.commanded_wheel_torque else 0)
        | (64 if resultsformat.commanded_magnetic_dipole else 0)
    )
    return estimator_flags, ctrl_log_flags


def _record_controls(sensor_rows, resultsformat, on_grid, ctrl_log, cmd_wheel_log, cmd_dipole_log):
    """Read held control outputs on the requested output grid."""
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
