"""One estimator tick of the coupled loops: switch, update and record.

The RK4 and DOP853 loops call :func:`estimator_tick` at every sensor tick,
after the OBC and ADCS state machines have stepped, so a mode change switches
the estimator on the tick it happens (as in the C++ and Rust backends).
"""

from typing import cast

import numpy as np
from numba import njit, objmode

from GenADCS.backends.python.hardware.ADCS_subsystem.estimator.attitude_estimator.attitude_determination import (
    determination_gyro,
    determination_rate,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.estimator.attitude_estimator.custom import (
    CUSTOM_ESTIMATOR,
    step_custom_estimator,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.estimator.attitude_estimator.innovation import (
    attitude_nees,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.estimator.attitude_estimator.process_model import (
    THRUSTER,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.estimator.orbit_estimator.base import (
    ORBIT_NONE,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.estimator.orbit_estimator.runtime import (
    OrbitRuntime,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.estimator.runtime import (
    ACQUIRED,
    ATTITUDE_STARTED,
    EST_AUGMENTED_MEKF,
    EST_AUGMENTED_SRUKF,
    EST_AUGMENTED_UKF,
    EST_NONE,
    EST_QUEST,
    EST_REQUEST,
    EST_TRIAD,
    FAULT_AGE,
    GYRO_VALID,
    HOLD_COMMAND,
    HOLD_TICKS,
    NUMERICAL_FAILURE,
    PREDICTION_GAP,
    TERMINAL,
    UNAVAILABLE,
    ZERO_COMMAND,
    EstimatorLive,
    EstimatorRuntime,
    EstimatorTable,
    held_gap_inputs,
    live_augmented,
    live_covariance,
    prediction_interval,
    prediction_interval_py,
    select_actuator_changes,
    switch_estimator,
    update_augmented_estimator,
    update_augmented_estimator_py,
    update_estimator,
    update_estimator_py,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors.sensor_sampling import (
    EXPECTED_READING_FLAG,
    SKIPPED_MEASUREMENTS_FLAG,
    SensorConfig,
    attitude_references,
    attitude_references_py,
    count_missing_expected_readings,
    expected_reading_width,
)
from GenADCS.backends.python.helpers.math.rotations.quaternion.algebra import (
    conjugate,
    multiply,
)
from GenADCS.backends.python.helpers.math.rotations.quaternion.interpolation import (
    quaternion_to_rotation_vector,
)
from GenADCS.backends.python.helpers.math.time._time_grid import time_reached
from GenADCS.backends.python.propagation._sensor_history import history_index
from GenADCS.backends.shared import _runtime_spec as layout
from GenADCS.backends.shared._runtime_spec import (
    SENSOR_COARSE_SUN_SENSOR,
    SENSOR_FINE_EARTH_SENSOR,
    SENSOR_FINE_SUN_SENSOR,
    SENSOR_MAGNETOMETER,
)
from GenADCS.backends.shared.simulationresult import estimator_log as log_fields
from GenADCS.backends.shared.skipped_updates import warn_first_skip

from ._coupled_dynamics import RuntimeParameters as _Runtime


def allocate_estimates(
    rows: int,
    table: EstimatorTable,
    config: SensorConfig,
    estimator_flags: int,
    orbit_width: int,
) -> tuple[int, np.ndarray]:
    """Return the covariance offset and the final estimate history in one allocation."""
    cov_start, cov_width = table.record_layout()
    # Include inactive modes. Both tick functions return before writing when
    # there is no estimator, but orbit_tick still receives a row at every tick.
    width = 0
    if any(table.kinds) or orbit_width:
        width = log_fields.AUGMENTED_START + table.max_augmented_size
        if cov_start != log_fields.SMALL_COV_START:
            width += cov_width
        if estimator_flags & EXPECTED_READING_FLAG:
            width += expected_reading_width(config)
        if estimator_flags & SKIPPED_MEASUREMENTS_FLAG:
            width += config.code.size
        width += orbit_width  # Orbit data always occupies the last columns.
    return cov_start, np.full((rows, width), np.nan)


@njit(cache=True, nogil=True)
def _augmented_nees(
    q: np.ndarray, w: np.ndarray, covariance: np.ndarray, truth: np.ndarray
) -> float:
    """NEES of the attitude and rate block: ``e' P6^-1 e``, NaN if ``P6`` is singular.

    ``e`` is the rotation vector of ``q_true q_est^-1`` followed by
    ``w_true - w_est``, as for the plain filters and the C++ augmented filters.
    """
    error = np.empty(6)
    error[:3] = quaternion_to_rotation_vector(multiply(truth[:4], conjugate(q)))
    error[3:] = truth[4:7] - w
    return attitude_nees(covariance, error)


@njit(cache=True, nogil=True)
def _solution_status(
    q: np.ndarray, w: np.ndarray, covariance: np.ndarray, augmented: np.ndarray, determination: bool
) -> int:
    """1 for a fix, 0 for missing determination geometry, -1 for numerical failure."""
    if not np.all(np.isfinite(q)) or not np.any(q != 0.0):
        return -1
    if not np.all(np.isfinite(w)) or not np.all(np.isfinite(augmented)):
        return -1
    size = 3 if determination else covariance.shape[0]
    if determination and np.all(np.isnan(covariance[:3, :3])):
        return 0
    for i in range(size):
        if covariance[i, i] < -1e-12:
            return -1
        for j in range(size):
            if not np.isfinite(covariance[i, j]):
                return -1
    return 1


@njit(cache=True, nogil=True)
def _unavailable(work: np.ndarray, changes: np.ndarray) -> int:
    """Keep the fault visible to slower OBC ticks, independent of the hold timeout."""
    if changes.size:
        changes[0, 0] = 0
    work[UNAVAILABLE] = 1
    if work[TERMINAL] or work[ACQUIRED] or work[FAULT_AGE]:
        work[FAULT_AGE] += 1
        if work[FAULT_AGE] <= work[HOLD_TICKS]:
            return HOLD_COMMAND
    return ZERO_COMMAND


# Not nogil: the warning needs the GIL. It runs at most once per run.
@njit(cache=True)
def _report_first_skip(skipped: np.ndarray, time: float) -> None:
    """Warn once per run that an update was skipped; the counts hold the rest."""
    for i in range(skipped.size):
        if skipped[i] > 0.0:
            with objmode():
                warn_first_skip(i, time)
            return


@njit(cache=True, nogil=True)
def estimator_tick(
    est_idx: int,
    mode: int,
    reset: bool,
    est_work: np.ndarray,
    est_rt: EstimatorRuntime,
    live: EstimatorLive,
    y: np.ndarray,
    jd: float,
    dt: float,
    p: _Runtime,
    sensor_config: SensorConfig,
    reading_row: np.ndarray,
    estimator_flags: int,
    estimates: np.ndarray,
    index: int,
    cov_start: int,
    orbit_pos: np.ndarray,
    orbit_width: int,
    history_every: int = 1,
    orbit_state: np.ndarray | None = None,
    orbit_rt: OrbitRuntime | None = None,
) -> int:
    """Switch to table row ``est_idx``, update it with ``reading_row`` and record.

    Returns a positive estimator kind for valid estimates, zero for no
    estimator or a negative command disposition for unavailable estimates. The
    covariance is recorded row-major from column ``cov_start``: its first
    ``n**2`` columns, the rest of a wider layout staying NaN. Augmented
    states go to columns ``96:96 + aug_len`` and stay NaN while a plain
    filter runs. Measurement references and missing-reading counters use
    ``orbit_pos``, the estimated position when available and selected, or
    the true ``y[layout.POSITION]`` otherwise. Pass the full selected ``orbit_state``
    for position and velocity in dynamics prediction. The physical state
    remains the reference for NEES. ``live.skipped`` counts, per sensor, the
    readings whose update was not possible. The last ``orbit_width`` columns hold
    the orbit estimate and stay untouched. Each filter predicts with the
    process model of its own row, ``est_rt.models[est_idx]``.

    ``sensor_config`` is the truth configuration that sampled
    ``reading_row``. The estimator predicts its readings with its own row's
    ``est_rt.sensor_models[est_idx]`` (mounting, misalignment, known bias,
    noise and limits of its model satellite). The selected row supplies
    actuator axes for both wheel momenta and command inputs.
    """
    # Keep index on the physical sensor clock for callback timestamps.
    row = history_index(index, history_every, estimates.shape[0])
    kind = switch_estimator(est_idx, mode, reset, est_work, est_rt, live)
    changes = est_rt.thruster_changes
    select_actuator_changes(changes, est_rt.models[est_idx])
    measured_wheels = False
    if orbit_rt is not None and orbit_rt.wheels.speed.size:
        measured_wheels = True
        # A filter can use its own rotor calibration, distinct from the
        # controller's. Keep truth q and w only for error diagnostics.
        process = est_rt.models[est_idx]
        if process[0][0]:
            y = y.copy()
            y[13:] = process[4] * orbit_rt.wheels.speed
            if changes.size:
                start = (
                    2 + p.thruster_enabled.size + p.requested_wheel.size + p.requested_dipole.size
                )
                # A change at this tick can use the new sample. Boundaries
                # strictly inside the interval keep the previous reading, which
                # the prediction replaces with the momentum it carries there.
                for j in range(1, int(changes[0, 0]) + 1):
                    if time_reached(changes[j, 0], index * dt):
                        changes[j, start + 13 :] = y[13:]
                    else:
                        changes[j, start + 13 :] *= process[4]
    augmented = kind in (EST_AUGMENTED_MEKF, EST_AUGMENTED_UKF, EST_AUGMENTED_SRUKF)
    if (kind == EST_NONE or est_work[TERMINAL]) and live.previous_wheel_momenta.size:
        # A later switch to an augmented filter predicts over just one tick.
        live.previous_wheel_momenta[:] = y[
            layout.BASE_SIZE : layout.BASE_SIZE + p.wheel_commands.size
        ]
    if kind == EST_NONE:
        if changes.size:
            changes[0, 0] = 0
        if est_work[FAULT_AGE]:
            return _unavailable(est_work, changes)
        est_work[UNAVAILABLE] = 0
        return kind
    if est_work[TERMINAL]:
        estimates[row, : estimates.shape[1] - orbit_width] = np.nan
        return _unavailable(est_work, changes)
    # From here on the row's own measurement models; the model lists the
    # same sensor kinds, offsets and enable flags as the truth configuration.
    # Numba cannot compile typing.cast, so the type is not narrowed here.
    sensor_config = est_rt.sensor_models[est_idx]  # pyright: ignore[reportAssignmentType]
    covariance = live_covariance(est_rt, live, est_idx)
    time = index * dt
    missing_orbit = orbit_rt is not None and orbit_rt.sources.selected and np.isnan(orbit_pos[0])
    if orbit_rt is not None and orbit_rt.sources.selected:
        process = est_rt.models[est_idx]
        flags = process[0][1]
        needs_orbit = process[0][0] != 0 and ((flags & ~THRUSTER) != 0 or p.mtq_axes.shape[0] > 0)
        # Navigation can become available at this tick, after the start of
        # an interval that still needs to be replayed by the process model.
        gap = est_work[PREDICTION_GAP]
        missing_boundary = False
        if needs_orbit and changes.size:
            start = 2 + p.thruster_enabled.size + p.requested_wheel.size + p.requested_dipole.size
            for j in range(1, int(changes[0, 0]) + 1):
                if not time_reached(changes[j, 0], time) and not np.isfinite(changes[j, start + 7]):
                    missing_boundary = True
                    break
        for i in range(sensor_config.code.size):
            if sensor_config.enabled[i] and sensor_config.code[i] in (
                SENSOR_MAGNETOMETER,
                SENSOR_COARSE_SUN_SENSOR,
                SENSOR_FINE_SUN_SENSOR,
                SENSOR_FINE_EARTH_SENSOR,
            ):
                needs_orbit = True
        blocked = missing_orbit and needs_orbit
        if process[0][0] and dt > 0.0 and (blocked or gap > 0):
            # Without an intermediate fix, only uninterrupted commands
            # can be propagated over more than one sensor period.
            if not held_gap_inputs(changes, p, flags, gap == 0):
                missing_boundary = True
            if blocked and changes.size and changes[0, 0] and not time_reached(changes[1, 0], time):
                missing_boundary = True
        if missing_boundary:
            gap = -1
        determination = kind in (EST_QUEST, EST_TRIAD, EST_REQUEST)
        if (
            gap < 0
            and not determination
            and not est_work[ATTITUDE_STARTED]
            and not est_work[FAULT_AGE]
            and not missing_orbit
        ):
            # First fix after changing commands. The filter still holds its prior.
            # Apply this tick's measurements at dt=0 without replaying earlier inputs.
            if changes.size:
                changes[0, 0] = 0
            gap = 0
            est_work[PREDICTION_GAP] = 0
            dt = 0.0
        # A fresh absolute solution can replace an unrecoverable prior.
        if blocked or (gap < 0 and not determination):
            # A configured receiver can still supply the first fix.
            waiting = (
                orbit_rt.kind != ORBIT_NONE and missing_orbit and not est_work[ATTITUDE_STARTED]
            )
            if orbit_rt.sources.strict and not waiting:
                raise ValueError(
                    "Attitude estimator needs orbit. satellite, ADCS mode, t=",
                    orbit_rt.sources.member,
                    mode,
                    time,
                )
            estimates[row, : estimates.shape[1] - orbit_width] = np.nan
            est_work[GYRO_VALID] = 0
            # Determinations can still supply a fresh body rate. Leave the
            # attitude unavailable and preserve the interrupted prediction.
            if kind in (EST_QUEST, EST_TRIAD, EST_REQUEST) and not est_work[FAULT_AGE]:
                has_rate, rate = determination_rate(reading_row, sensor_config)
                if has_rate:
                    est_work[GYRO_VALID] = 1
                    live.w[:] = rate
                    if estimator_flags & 2:
                        estimates[row, 4:7] = rate
            est_work[UNAVAILABLE] = 1
            if changes.size:
                changes[0, 0] = 0
            n = live.previous_wheel_momenta.size
            if dt > 0.0:
                if gap == 0 and n and changes.size:
                    # Leave the latest sample live in case another filter
                    # resets to its own prior before navigation returns.
                    changes[0, -n:] = live.previous_wheel_momenta
                est_work[PREDICTION_GAP] = gap + 1 if gap >= 0 else -1
            if n:
                live.previous_wheel_momenta[:] = y[
                    layout.BASE_SIZE : layout.BASE_SIZE + p.wheel_commands.size
                ]
            return ZERO_COMMAND
        # Keep time and the recording index on the physical sensor clock.
        # Only the prediction interval starts at the last usable estimate.
        if gap > 0:
            dt *= gap + 1
            n = live.previous_wheel_momenta.size
            if augmented and n and changes.size:
                live.previous_wheel_momenta[:] = changes[0, -n:]
            est_work[PREDICTION_GAP] = 0
    if not augmented and live.previous_wheel_momenta.size:
        live.previous_wheel_momenta[:] = y[13 : 13 + p.wheel_commands.size]
    est_work[ATTITUDE_STARTED] = 1
    skipped_before = np.any(live.skipped > 0.0)
    # Numba only supports catching Exception. Limit the boundary to the
    # built-in numerical kernels, after collecting references, preparing the
    # environment and validating the filter. Never intercept a user callback.
    if augmented:
        aug_state = live_augmented(est_rt, live, est_idx)
        aug_len = est_rt.aug_lens[est_idx]
        aug_meta = est_rt.aug_metas[est_idx]
        refs = (
            np.full((4, 3), np.nan)
            if missing_orbit
            else attitude_references(orbit_pos, jd, p, sensor_config)
        )
        aug_psd = est_rt.aug_psds[est_idx, :aug_len]
        dt, _, ok = prediction_interval(
            changes,
            kind,
            live.q,
            live.w,
            covariance,
            live.psd,
            est_rt.ukf_params[est_idx],
            est_rt.models[est_idx],
            y,
            time,
            jd,
            dt,
            p,
            (aug_state, aug_psd, aug_meta, live.previous_wheel_momenta, live.srukf_factor),
            orbit_state,
            measured_wheels,
        )
        if ok:
            unused = np.zeros(3)  # Dynamics have already consumed the actuator inputs.
            try:
                update_augmented_estimator(
                    live.q,
                    live.w,
                    aug_state,
                    covariance,
                    live.psd,
                    aug_psd,
                    aug_meta,
                    est_rt.bias_maps[est_idx],
                    est_rt.nom_inertias[est_idx],
                    unused,
                    unused,
                    dt,
                    reading_row,
                    sensor_config,
                    references=refs,
                    estimator_kind=kind,
                    ukf_params=est_rt.ukf_params[est_idx],
                    flags=estimator_flags,
                    diagnostics=estimates[row, log_fields.MEASUREMENT_COLUMNS],
                    skipped=live.skipped,
                    srukf_factor=live.srukf_factor,
                )
            except NUMERICAL_FAILURE:
                ok = False
        if ok and estimator_flags & log_fields.LOG_NEES:
            estimates[row, log_fields.NEES_COLUMN] = _augmented_nees(live.q, live.w, covariance, y)
        if estimator_flags & log_fields.LOG_ATTITUDE_COV:
            estimates[row, log_fields.ATTITUDE_COV] = covariance[:3, :3].ravel()
        if estimator_flags & log_fields.LOG_RATE_COV:
            estimates[row, log_fields.RATE_COV] = np.ascontiguousarray(covariance[3:6, 3:6]).ravel()
        if aug_len > 0:
            estimates[row, log_fields.AUGMENTED_START : log_fields.AUGMENTED_START + aug_len] = (
                aug_state
            )
        live.aug[:aug_len] = aug_state
    else:
        # The row's own process model: its propagation mode, inertia,
        # disturbance torques and control noise.
        model = est_rt.models[est_idx]
        dt, inputs, ok = prediction_interval(
            changes,
            kind,
            live.q,
            live.w,
            covariance,
            live.psd,
            est_rt.ukf_params[est_idx],
            model,
            y,
            time,
            jd,
            dt,
            p,
            None,
            orbit_state,
            measured_wheels,
        )
        refs = (
            np.full((4, 3), np.nan)
            if missing_orbit
            else attitude_references(orbit_pos, jd, p, sensor_config)
        )
        if kind == CUSTOM_ESTIMATOR:
            step_custom_estimator(
                live.custom,
                time,
                dt,
                reading_row,
                sensor_config,
                refs,
                live.q,
                live.w,
                covariance,
                estimator_flags,
                estimates[row, log_fields.DIAGNOSTIC_START :],
                est_work[HOLD_TICKS] >= 0,
            )
        elif ok:
            try:
                update_estimator(
                    kind,
                    live.q,
                    live.w,
                    covariance,
                    live.psd,
                    dt,
                    reading_row,
                    sensor_config,
                    estimator_flags,
                    y[layout.QUATERNION],
                    y[layout.RATES],
                    estimates[row, log_fields.DIAGNOSTIC_START :],
                    refs,
                    est_rt.ukf_params[est_idx],
                    None,
                    time,
                    est_rt.weights[est_idx],
                    live.mem,
                    model,
                    inputs,
                    live.skipped,
                )
            except NUMERICAL_FAILURE:
                ok = False
    if not skipped_before:
        _report_first_skip(live.skipped, time)
    determination = kind in (EST_QUEST, EST_TRIAD, EST_REQUEST)
    if determination:
        # Determination updates w from a calibrated gyro even before the
        # two directions needed for an attitude solution become available.
        est_work[GYRO_VALID] = determination_gyro(reading_row, sensor_config) >= 0
    status = (
        -1
        if not ok
        else _solution_status(
            live.q, live.w, covariance, live.aug[: est_rt.aug_lens[est_idx]], determination
        )
    )
    if status < 0:
        if est_work[HOLD_TICKS] < 0:
            names = (
                "none",
                "MEKF",
                "EKF",
                "UKF",
                "SRUKF",
                "batched UKF",
                "augmented MEKF",
                "augmented UKF",
                "augmented SRUKF",
                "QUEST",
                "TRIAD",
                "REQUEST",
            )
            name = names[kind] if 0 <= kind < len(names) else "custom"
            problem = (
                "numerical prediction or measurement update failed"
                if not ok
                else "invalid quaternion, rate, augmented state or covariance"
            )
            raise ValueError(
                "Python " + name + " estimator failure at tick " + str(index) + ": " + problem
            )
        estimates[row, : estimates.shape[1] - orbit_width] = np.nan
        if live.previous_wheel_momenta.size:
            live.previous_wheel_momenta[:] = y[
                layout.BASE_SIZE : layout.BASE_SIZE + p.wheel_commands.size
            ]
        est_work[TERMINAL] = est_idx
        return _unavailable(est_work, changes)
    if status > 0:
        est_work[PREDICTION_GAP] = 0
        est_work[ACQUIRED] = 1
        est_work[FAULT_AGE] = 0
        est_work[UNAVAILABLE] = 0
    if changes.size:
        changes[0, 0] = 0
    # The update worked on contiguous copies; store the covariance back.
    n = covariance.shape[0]
    live.p[: n * n] = covariance.ravel()
    if estimator_flags & log_fields.LOG_ATTITUDE:
        estimates[row, log_fields.ATTITUDE] = live.q
    if estimator_flags & log_fields.LOG_RATE:
        if determination and not est_work[GYRO_VALID]:
            estimates[row, log_fields.RATE] = np.nan
        else:
            estimates[row, log_fields.RATE] = live.w
    if estimator_flags & log_fields.LOG_COVARIANCE:
        estimates[row, cov_start : cov_start + n * n] = covariance.ravel()
    # The skip counters follow the missing-reading counters; the orbit
    # estimate keeps the last columns.
    expected_stop = estimates.shape[1] - orbit_width
    if estimator_flags & SKIPPED_MEASUREMENTS_FLAG:
        expected_stop -= live.skipped.size
        estimates[row, expected_stop : expected_stop + live.skipped.size] = live.skipped
    if estimator_flags & EXPECTED_READING_FLAG:
        count_missing_expected_readings(
            kind,
            live.q,
            covariance,
            reading_row,
            orbit_pos,
            jd,
            p,
            sensor_config,
            estimates[:, :expected_stop],
            row,
            history_index(index - 1, history_every, estimates.shape[0]) if index else -1,
        )
    if status == 0:
        # Preserve the determination's held attitude and missing covariance
        # for analysis, but never treat that attitude as a fresh solution.
        return _unavailable(est_work, changes)
    return kind


def estimator_tick_py(
    est_idx: int,
    mode: int,
    reset: bool,
    est_work: np.ndarray,
    est_rt: EstimatorRuntime,
    live: EstimatorLive,
    y: np.ndarray,
    jd: float,
    dt: float,
    p: _Runtime,
    sensor_config: SensorConfig,
    reading_row: np.ndarray,
    estimator_flags: int,
    estimates: np.ndarray,
    index: int,
    cov_start: int,
    orbit_pos: np.ndarray,
    orbit_width: int,
    history_every: int = 1,
    orbit_state: np.ndarray | None = None,
    orbit_rt: OrbitRuntime | None = None,
) -> int:
    """Python counterpart of ``estimator_tick`` compiling only active kernels."""
    row = int(history_index(index, history_every, estimates.shape[0]))
    kind = int(switch_estimator(est_idx, mode, reset, est_work, est_rt, live))
    changes = est_rt.thruster_changes
    select_actuator_changes(changes, est_rt.models[est_idx])
    measured_wheels = False
    if orbit_rt is not None and orbit_rt.wheels.speed.size:
        measured_wheels = True
        process = est_rt.models[est_idx]
        if process[0][0]:
            y = y.copy()
            y[13:] = process[4] * orbit_rt.wheels.speed
            if changes.size:
                start = (
                    2 + p.thruster_enabled.size + p.requested_wheel.size + p.requested_dipole.size
                )
                for j in range(1, int(changes[0, 0]) + 1):
                    if time_reached(changes[j, 0], index * dt):
                        changes[j, start + 13 :] = y[13:]
                    else:
                        changes[j, start + 13 :] *= process[4]
    augmented = kind in (EST_AUGMENTED_MEKF, EST_AUGMENTED_UKF, EST_AUGMENTED_SRUKF)
    if (kind == EST_NONE or est_work[TERMINAL]) and live.previous_wheel_momenta.size:
        live.previous_wheel_momenta[:] = y[
            layout.BASE_SIZE : layout.BASE_SIZE + p.wheel_commands.size
        ]
    if kind == EST_NONE:
        if changes.size:
            changes[0, 0] = 0
        if est_work[FAULT_AGE]:
            return int(_unavailable(est_work, changes))
        est_work[UNAVAILABLE] = 0
        return kind
    if est_work[TERMINAL]:
        estimates[row, : estimates.shape[1] - orbit_width] = np.nan
        return int(_unavailable(est_work, changes))
    sensor_config = cast(SensorConfig, est_rt.sensor_models[est_idx])
    covariance = live_covariance(est_rt, live, est_idx)
    time = index * dt
    missing_orbit = (
        orbit_rt is not None and orbit_rt.sources.selected and bool(np.isnan(orbit_pos[0]))
    )
    if orbit_rt is not None and orbit_rt.sources.selected:
        process = est_rt.models[est_idx]
        flags = process[0][1]
        needs_orbit = process[0][0] != 0 and ((flags & ~THRUSTER) != 0 or p.mtq_axes.shape[0] > 0)
        gap = est_work[PREDICTION_GAP]
        missing_boundary = False
        if needs_orbit and changes.size:
            start = 2 + p.thruster_enabled.size + p.requested_wheel.size + p.requested_dipole.size
            for j in range(1, int(changes[0, 0]) + 1):
                if not time_reached(changes[j, 0], time) and not np.isfinite(changes[j, start + 7]):
                    missing_boundary = True
                    break
        for i in range(sensor_config.code.size):
            if sensor_config.enabled[i] and sensor_config.code[i] in (
                SENSOR_MAGNETOMETER,
                SENSOR_COARSE_SUN_SENSOR,
                SENSOR_FINE_SUN_SENSOR,
                SENSOR_FINE_EARTH_SENSOR,
            ):
                needs_orbit = True
        blocked = missing_orbit and needs_orbit
        if process[0][0] and dt > 0.0 and (blocked or gap > 0):
            if not held_gap_inputs(changes, p, flags, gap == 0):
                missing_boundary = True
            if blocked and changes.size and changes[0, 0] and not time_reached(changes[1, 0], time):
                missing_boundary = True
        if missing_boundary:
            gap = -1
        determination = kind in (EST_QUEST, EST_TRIAD, EST_REQUEST)
        if (
            gap < 0
            and not determination
            and not est_work[ATTITUDE_STARTED]
            and not est_work[FAULT_AGE]
            and not missing_orbit
        ):
            if changes.size:
                changes[0, 0] = 0
            gap = 0
            est_work[PREDICTION_GAP] = 0
            dt = 0.0
        if blocked or (gap < 0 and not determination):
            waiting = (
                orbit_rt.kind != ORBIT_NONE and missing_orbit and not est_work[ATTITUDE_STARTED]
            )
            if orbit_rt.sources.strict and not waiting:
                raise ValueError(
                    "Attitude estimator needs orbit. satellite, ADCS mode, t=",
                    orbit_rt.sources.member,
                    mode,
                    time,
                )
            estimates[row, : estimates.shape[1] - orbit_width] = np.nan
            est_work[GYRO_VALID] = 0
            if kind in (EST_QUEST, EST_TRIAD, EST_REQUEST) and not est_work[FAULT_AGE]:
                has_rate, rate = determination_rate(reading_row, sensor_config)
                if has_rate:
                    est_work[GYRO_VALID] = 1
                    live.w[:] = rate
                    if estimator_flags & 2:
                        estimates[row, 4:7] = rate
            est_work[UNAVAILABLE] = 1
            if changes.size:
                changes[0, 0] = 0
            n = live.previous_wheel_momenta.size
            if dt > 0.0:
                if gap == 0 and n and changes.size:
                    changes[0, -n:] = live.previous_wheel_momenta
                est_work[PREDICTION_GAP] = gap + 1 if gap >= 0 else -1
            if n:
                live.previous_wheel_momenta[:] = y[
                    layout.BASE_SIZE : layout.BASE_SIZE + p.wheel_commands.size
                ]
            return ZERO_COMMAND
        if gap > 0:
            dt *= gap + 1
            n = live.previous_wheel_momenta.size
            if augmented and n and changes.size:
                live.previous_wheel_momenta[:] = changes[0, -n:]
            est_work[PREDICTION_GAP] = 0
    if not augmented and live.previous_wheel_momenta.size:
        live.previous_wheel_momenta[:] = y[13 : 13 + p.wheel_commands.size]
    est_work[ATTITUDE_STARTED] = 1
    skipped_before = bool(np.any(live.skipped > 0.0))
    if augmented:
        aug_state = live_augmented(est_rt, live, est_idx)
        aug_len = est_rt.aug_lens[est_idx]
        aug_meta = est_rt.aug_metas[est_idx]
        refs = (
            np.full((4, 3), np.nan)
            if missing_orbit
            else attitude_references_py(orbit_pos, jd, p, sensor_config)
        )
        aug_psd = est_rt.aug_psds[est_idx, :aug_len]
        dt, _, ok = prediction_interval_py(
            changes,
            kind,
            live.q,
            live.w,
            covariance,
            live.psd,
            est_rt.ukf_params[est_idx],
            est_rt.models[est_idx],
            y,
            time,
            jd,
            dt,
            p,
            (aug_state, aug_psd, aug_meta, live.previous_wheel_momenta, live.srukf_factor),
            orbit_state,
            measured_wheels,
        )
        if ok:
            unused = np.zeros(3)
            ok = update_augmented_estimator_py(
                live.q,
                live.w,
                aug_state,
                covariance,
                live.psd,
                aug_psd,
                aug_meta,
                est_rt.bias_maps[est_idx],
                est_rt.nom_inertias[est_idx],
                unused,
                unused,
                dt,
                reading_row,
                sensor_config,
                references=refs,
                estimator_kind=kind,
                ukf_params=est_rt.ukf_params[est_idx],
                flags=estimator_flags,
                diagnostics=estimates[row, log_fields.MEASUREMENT_COLUMNS],
                skipped=live.skipped,
                srukf_factor=live.srukf_factor,
            )
        if ok and estimator_flags & log_fields.LOG_NEES:
            estimates[row, log_fields.NEES_COLUMN] = _augmented_nees(live.q, live.w, covariance, y)
        if estimator_flags & log_fields.LOG_ATTITUDE_COV:
            estimates[row, log_fields.ATTITUDE_COV] = covariance[:3, :3].ravel()
        if estimator_flags & log_fields.LOG_RATE_COV:
            estimates[row, log_fields.RATE_COV] = np.ascontiguousarray(covariance[3:6, 3:6]).ravel()
        if aug_len > 0:
            estimates[row, log_fields.AUGMENTED_START : log_fields.AUGMENTED_START + aug_len] = (
                aug_state
            )
        live.aug[:aug_len] = aug_state
    else:
        model = est_rt.models[est_idx]
        dt, inputs, ok = prediction_interval_py(
            changes,
            kind,
            live.q,
            live.w,
            covariance,
            live.psd,
            est_rt.ukf_params[est_idx],
            model,
            y,
            time,
            jd,
            dt,
            p,
            None,
            orbit_state,
            measured_wheels,
        )
        refs = (
            np.full((4, 3), np.nan)
            if missing_orbit
            else attitude_references_py(orbit_pos, jd, p, sensor_config)
        )
        if kind == CUSTOM_ESTIMATOR:
            step_custom_estimator(
                live.custom,
                time,
                dt,
                reading_row,
                sensor_config,
                refs,
                live.q,
                live.w,
                covariance,
                estimator_flags,
                estimates[row, log_fields.DIAGNOSTIC_START :],
                bool(est_work[HOLD_TICKS] >= 0),
            )
        elif ok:
            ok = update_estimator_py(
                kind,
                live.q,
                live.w,
                covariance,
                live.psd,
                dt,
                reading_row,
                sensor_config,
                estimator_flags,
                y[layout.QUATERNION],
                y[layout.RATES],
                estimates[row, log_fields.DIAGNOSTIC_START :],
                refs,
                est_rt.ukf_params[est_idx],
                None,
                time,
                est_rt.weights[est_idx],
                live.mem,
                model,
                inputs,
                live.skipped,
            )
    if not skipped_before:
        for i in range(live.skipped.size):
            if live.skipped[i] > 0.0:
                warn_first_skip(i, time)
                break
    determination = kind in (EST_QUEST, EST_TRIAD, EST_REQUEST)
    if determination:
        est_work[GYRO_VALID] = determination_gyro(reading_row, sensor_config) >= 0
    status = (
        -1
        if not ok
        else int(
            _solution_status(
                live.q, live.w, covariance, live.aug[: est_rt.aug_lens[est_idx]], determination
            )
        )
    )
    if status < 0:
        if est_work[HOLD_TICKS] < 0:
            names = (
                "none",
                "MEKF",
                "EKF",
                "UKF",
                "SRUKF",
                "batched UKF",
                "augmented MEKF",
                "augmented UKF",
                "augmented SRUKF",
                "QUEST",
                "TRIAD",
                "REQUEST",
            )
            name = names[kind] if 0 <= kind < len(names) else "custom"
            problem = (
                "numerical prediction or measurement update failed"
                if not ok
                else "invalid quaternion, rate, augmented state or covariance"
            )
            raise ValueError(
                "Python " + name + " estimator failure at tick " + str(index) + ": " + problem
            )
        estimates[row, : estimates.shape[1] - orbit_width] = np.nan
        if live.previous_wheel_momenta.size:
            live.previous_wheel_momenta[:] = y[
                layout.BASE_SIZE : layout.BASE_SIZE + p.wheel_commands.size
            ]
        est_work[TERMINAL] = est_idx
        return int(_unavailable(est_work, changes))
    if status > 0:
        est_work[PREDICTION_GAP] = 0
        est_work[ACQUIRED] = 1
        est_work[FAULT_AGE] = 0
        est_work[UNAVAILABLE] = 0
    if changes.size:
        changes[0, 0] = 0
    n = covariance.shape[0]
    live.p[: n * n] = covariance.ravel()
    if estimator_flags & log_fields.LOG_ATTITUDE:
        estimates[row, log_fields.ATTITUDE] = live.q
    if estimator_flags & log_fields.LOG_RATE:
        if determination and not est_work[GYRO_VALID]:
            estimates[row, log_fields.RATE] = np.nan
        else:
            estimates[row, log_fields.RATE] = live.w
    if estimator_flags & log_fields.LOG_COVARIANCE:
        estimates[row, cov_start : cov_start + n * n] = covariance.ravel()
    expected_stop = estimates.shape[1] - orbit_width
    if estimator_flags & SKIPPED_MEASUREMENTS_FLAG:
        expected_stop -= live.skipped.size
        estimates[row, expected_stop : expected_stop + live.skipped.size] = live.skipped
    if estimator_flags & EXPECTED_READING_FLAG:
        count_missing_expected_readings(
            kind,
            live.q,
            covariance,
            reading_row,
            orbit_pos,
            jd,
            p,
            sensor_config,
            estimates[:, :expected_stop],
            row,
            history_index(index - 1, history_every, estimates.shape[0]) if index else -1,
        )
    if status == 0:
        return int(_unavailable(est_work, changes))
    return kind
