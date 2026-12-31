"""Six-error-state multiplicative EKF. All operations are Numba nopython kernels."""

import numpy as np
from numba import njit

from GenADCS.backends.python.helpers.math.rotations.quaternion.algebra import (
    conjugate,
    multiply,
    normalize_quaternion,
)
from GenADCS.backends.python.helpers.math.rotations.quaternion.conversions import (
    quaternion_to_dcm,
)
from GenADCS.backends.python.helpers.math.rotations.quaternion.interpolation import (
    quaternion_to_rotation_vector,
    rotation_vector_to_quaternion,
)
from GenADCS.backends.python.helpers.math.rotations.sensor_kernels import (
    so3_left_jacobian,
    so3_left_jacobian_inverse,
)
from GenADCS.backends.python.helpers.math.vector import skew
from GenADCS.backends.shared._runtime_spec import (
    SENSOR_AUTONOMOUS_STAR_TRACKER,
    SENSOR_COARSE_SUN_SENSOR,
    SENSOR_FINE_EARTH_SENSOR,
    SENSOR_FINE_SUN_SENSOR,
    SENSOR_GYROSCOPE,
    SENSOR_MAGNETOMETER,
    SENSOR_WIDTHS,
)
from GenADCS.backends.shared.simulationresult import estimator_log as log_fields

from .base import AttitudeFilter
from .direction_updates import update_one as update_direction
from .innovation import attitude_nees, innovation_nis, innovation_solve, report_skipped_update
from .process_model import acceleration_noise, error_transition, held_command_noise
from .saturated_updates import linear_observation, mask_discarded, saturated


class AttitudeMEKF(AttitudeFilter):
    """MEKF with gyro, magnetic, Sun, Earth and tracker corrections.

    The mean is propagated with the rigid-body dynamics model (default,
    ``propagation="dynamics"``) or at constant rate
    (``propagation="constant_rate"``).

    ``acceleration_psd`` is continuous white angular-acceleration spectral
    density in rad²/s³. Tracker noise is a rotation-vector covariance in its
    sensor frame. Gyro noise is a rate covariance in its sensor frame.

    In constant-rate mode the state transition includes the finite rotation over
    the prediction interval. The added process covariance uses the zero-rate
    approximation.
    For a step of length h and acceleration density S, its attitude,
    attitude–rate and rate blocks are respectively S h³/3, −S h²/2 and S h.
    The minus sign follows from the left/body attitude error convention.

    This integral is exact at zero angular rate. At finite rates the error
    depends on the angle turned per prediction. For rapid spins or long
    prediction intervals, check sensitivity to the estimator update period.
    """


@njit(cache=True, nogil=True)
def predict(
    q: np.ndarray, w: np.ndarray, p: np.ndarray, acceleration_psd: np.ndarray, dt: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Propagate the nominal state and its left/body attitude error."""
    if not np.isfinite(dt) or dt < 0.0:
        raise ValueError("dt must be finite and nonnegative")
    # q maps inertial to body, so a body rate w turns it by -w * dt.
    rotation = -w * dt
    increment = rotation_vector_to_quaternion(rotation)
    q_next = normalize_quaternion(multiply(increment, q))
    phi = np.eye(6)
    phi[:3, :3] = quaternion_to_dcm(increment)
    phi[:3, 3:6] = -so3_left_jacobian(rotation) * dt
    noise = np.zeros((6, 6))
    noise[:3, :3] = acceleration_psd * (dt**3 / 3.0)
    noise[:3, 3:6] = -acceleration_psd * (dt**2 / 2.0)
    noise[3:6, :3] = noise[:3, 3:6]
    noise[3:6, 3:6] = acceleration_psd * dt
    result = phi @ p @ phi.T + noise
    return q_next, w.copy(), 0.5 * (result + result.T)


@njit(cache=True, nogil=True)
def predict_dynamics(
    q: np.ndarray,
    w: np.ndarray,
    p: np.ndarray,
    acceleration_psd: np.ndarray,
    dt: float,
    model,
    inputs,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Propagate with the rigid-body process model.

    The mean follows normalized RK4 of the estimator dynamics. ``Phi`` is
    the exact derivative of that RK4 step in the left error
    (``process_model.error_transition``). ``Qd`` is the Van Loan acceleration
    noise at the prior mean plus the held actuator noise through the exact
    command columns ``Gamma = d x+ / d u``.
    """
    if not np.isfinite(dt) or dt < 0.0:
        raise ValueError("dt must be finite and nonnegative")
    q_next, w_next, phi, gamma, _ = error_transition(
        q, w, model, inputs, dt, np.zeros(8, dtype=np.int64), 0
    )
    noise = acceleration_noise(q, w, acceleration_psd, model, inputs, dt)
    noise = noise + held_command_noise(gamma, model)
    result = phi @ p @ phi.T + noise
    return q_next, w_next, 0.5 * (result + result.T)


@njit(cache=True, nogil=True)
def correct(
    q: np.ndarray,
    w: np.ndarray,
    p: np.ndarray,
    residual: np.ndarray,
    h: np.ndarray,
    covariance: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Shared Joseph-form correction and multiplicative covariance reset."""
    hp = h @ p
    innovation = hp @ h.T + covariance
    solved, ok = innovation_solve(innovation, hp)
    if not ok:
        raise ValueError("innovation covariance is singular")
    gain = solved.T
    delta = gain @ residual
    return _apply_correction(q, w, p, h, covariance, gain, delta)


@njit(cache=True, nogil=True)
def _apply_correction(
    q: np.ndarray,
    w: np.ndarray,
    p: np.ndarray,
    h: np.ndarray,
    covariance: np.ndarray,
    gain: np.ndarray,
    delta: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply the gain and increment already computed for the measurement."""
    q_next = normalize_quaternion(multiply(rotation_vector_to_quaternion(delta[:3]), q))
    w_next = w + delta[3:6]
    identity = np.eye(6)
    remainder = identity - gain @ h
    updated = remainder @ p @ remainder.T + gain @ covariance @ gain.T
    reset = np.eye(6)
    reset[:3, :3] += 0.5 * skew(delta[:3])
    updated = reset @ updated @ reset.T
    return q_next, w_next, 0.5 * (updated + updated.T)


@njit(cache=True, nogil=True)
def correct_gyro(
    q: np.ndarray,
    w: np.ndarray,
    p: np.ndarray,
    measured_rate: np.ndarray,
    mounting: np.ndarray,
    covariance: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Update the rate from a body-to-sensor mounted gyroscope."""
    h = np.zeros((3, 6))
    h[:, 3:6] = mounting
    return correct(q, w, p, measured_rate - mounting @ w, h, covariance)


@njit(cache=True, nogil=True)
def tracker_residual(
    q: np.ndarray, measured_quaternion: np.ndarray, mounting_quaternion: np.ndarray
) -> np.ndarray:
    """Star-tracker residual ``Log(z (M q)*)``, a rotation vector in the sensor frame."""
    predicted = multiply(mounting_quaternion, q)
    return quaternion_to_rotation_vector(multiply(measured_quaternion, conjugate(predicted)))


@njit(cache=True, nogil=True)
def tracker_jacobian(residual: np.ndarray, mounting_quaternion: np.ndarray) -> np.ndarray:
    """Star-tracker measurement matrix in the left attitude error, ``-d residual / d e``.

    With ``q_true = Exp(e) q`` the residual ``r = Log(z (M q)*)`` becomes
    ``Log(Exp(r) Exp(-R(M) e))``, so ``-dr/de = J_r(r)^-1 R(M) =
    J_l(-r)^-1 R(M)``. At ``r = 0`` this is the mounting ``R(M)``; the
    inverse Jacobian is the correction for a residual of finite size.
    """
    return so3_left_jacobian_inverse(-residual) @ quaternion_to_dcm(mounting_quaternion)


@njit(cache=True, nogil=True)
def correct_star_tracker(
    q: np.ndarray,
    w: np.ndarray,
    p: np.ndarray,
    measured_quaternion: np.ndarray,
    mounting_quaternion: np.ndarray,
    covariance: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Update attitude from a scalar-first body-to-sensor mounted tracker."""
    residual = tracker_residual(q, measured_quaternion, mounting_quaternion)
    h = np.zeros((3, 6))
    h[:, :3] = tracker_jacobian(residual, mounting_quaternion)
    return correct(q, w, p, residual, h, covariance)


@njit(cache=True, nogil=True)
def step(
    q: np.ndarray,
    w: np.ndarray,
    p: np.ndarray,
    acceleration_psd: np.ndarray,
    dt: float,
    readings: np.ndarray,
    sensor_config: tuple[np.ndarray, ...],
    references: np.ndarray | None = None,
    model: tuple[np.ndarray, ...] | None = None,
    inputs: tuple[np.ndarray, ...] | None = None,
    skipped: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Predict and consume valid attitude sensor readings at one sensor tick.

    Readings are applied one sensor at a time in sensor-list order.
    References have three rows: the inertial magnetic field, the vector to the Sun
    and the vector to the Earth centre. A fourth row, the illumination that
    ``attitude_references`` appends, is accepted and not read.
    Accelerometer and GNSS readings are excluded; GNSS feeds the orbit
    estimators, whose estimate can supply the references.
    NaN readings, including occulted trackers, are skipped. Without a
    dynamics ``model`` (see ``process_model``) the prediction is constant rate.
    ``skipped`` (one entry per sensor) counts the readings whose update was not
    possible (``skipped_measurements`` in ``ResultsFormat``); without it each one
    raises a ``RuntimeWarning``.
    """
    if model is not None and model[0][0] == 1:
        q, w, p = predict_dynamics(q, w, p, acceleration_psd, dt, model, inputs)
    else:
        q, w, p = predict(q, w, p, acceleration_psd, dt)
    (
        code,
        orientation,
        misalignment,
        bias,
        chol,
        _normal,
        _fov,
        _scalars,
        enabled,
        offsets,
        _counts,
        _starts,
    ) = sensor_config
    for i in range(code.size):
        if not enabled[i]:
            continue
        kind = code[i]
        if (
            kind == SENSOR_MAGNETOMETER
            or kind == SENSOR_COARSE_SUN_SENSOR
            or kind == SENSOR_FINE_SUN_SENSOR
            or kind == SENSOR_FINE_EARTH_SENSOR
        ):
            q, w, p = update_direction(
                q, w, p, readings, sensor_config, references, False, i, skipped=skipped
            )
            continue
        if kind != SENSOR_GYROSCOPE and kind != SENSOR_AUTONOMOUS_STAR_TRACKER:
            continue
        offset = offsets[i]
        width = SENSOR_WIDTHS[kind]
        value = readings[offset : offset + width]
        if kind == SENSOR_AUTONOMOUS_STAR_TRACKER and value.size == 4 and not np.any(value):
            continue
        if not np.all(np.isfinite(value)):
            continue
        mounting_q = normalize_quaternion(multiply(misalignment[i], orientation[i]))
        noise = np.empty((3, 3))
        for row in range(3):
            for column in range(3):
                noise[row, column] = 0.0
                for k in range(3):
                    noise[row, column] += chol[i, row, k] * chol[i, column, k]
        if kind == SENSOR_GYROSCOPE:
            mount = quaternion_to_dcm(mounting_q)
            h = np.zeros((3, 6))
            h[:, 3:] = mount
            residual = value - bias[i, :3] - mount @ w
            if saturated(kind, value, _scalars[i]):
                residual, noise, keep = linear_observation(
                    value, _scalars[i], residual, noise, h, p
                )
                if not np.any(keep):
                    continue
            try:
                q, w, p = correct(q, w, p, residual, h, noise)
            except Exception:  # noqa: BLE001 - Numba allows only Exception; skip the reading
                if skipped is not None:
                    skipped[i] += 1.0
                else:
                    report_skipped_update(i)
        else:
            try:
                q, w, p = correct_star_tracker(q, w, p, value, mounting_q, noise)
            except Exception:  # noqa: BLE001 - Numba allows only Exception; skip the reading
                if skipped is not None:
                    skipped[i] += 1.0
                else:
                    report_skipped_update(i)
    return q, w, p


@njit(cache=True, nogil=True)
def step_with_diagnostics(
    q: np.ndarray,
    w: np.ndarray,
    p: np.ndarray,
    acceleration_psd: np.ndarray,
    dt: float,
    readings: np.ndarray,
    sensor_config: tuple[np.ndarray, ...],
    flags: int,
    truth_q: np.ndarray,
    truth_w: np.ndarray,
    diagnostics: np.ndarray,
    references: np.ndarray | None = None,
    model: tuple[np.ndarray, ...] | None = None,
    inputs: tuple[np.ndarray, ...] | None = None,
    skipped: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compiled update; diagnostics describe the last valid measurement at a tick.

    Sensors are applied in sensor-list order, so "last" is the last valid
    sensor in that list. A tick with no valid measurement leaves measurement
    fields as NaN.
    """
    if model is not None and model[0][0] == 1:
        q, w, p = predict_dynamics(q, w, p, acceleration_psd, dt, model, inputs)
    else:
        q, w, p = predict(q, w, p, acceleration_psd, dt)
    (
        code,
        orientation,
        misalignment,
        bias,
        chol,
        _normal,
        _fov,
        _scalars,
        enabled,
        offsets,
        _counts,
        _starts,
    ) = sensor_config
    for i in range(code.size):
        kind = code[i]
        if enabled[i] and (
            kind == SENSOR_MAGNETOMETER
            or kind == SENSOR_COARSE_SUN_SENSOR
            or kind == SENSOR_FINE_SUN_SENSOR
            or kind == SENSOR_FINE_EARTH_SENSOR
        ):
            q, w, p = update_direction(
                q, w, p, readings, sensor_config, references, False, i, flags, diagnostics, skipped
            )
            continue
        if not enabled[i] or (kind != SENSOR_GYROSCOPE and kind != SENSOR_AUTONOMOUS_STAR_TRACKER):
            continue
        value = readings[offsets[i] : offsets[i] + SENSOR_WIDTHS[kind]]
        if kind == SENSOR_AUTONOMOUS_STAR_TRACKER and value.size == 4 and not np.any(value):
            continue
        if not np.all(np.isfinite(value)):
            continue
        mount_q = normalize_quaternion(multiply(misalignment[i], orientation[i]))
        mount = quaternion_to_dcm(mount_q)
        r = np.zeros((3, 3))
        for a in range(3):
            for b in range(3):
                for k in range(3):
                    r[a, b] += chol[i, a, k] * chol[i, b, k]
        h = np.zeros((3, 6))
        if kind == SENSOR_GYROSCOPE:
            h[:, 3:] = mount
            residual = value - bias[i, :3] - mount @ w
        else:
            residual = tracker_residual(q, value, mount_q)
            h[:, :3] = tracker_jacobian(residual, mount_q)
        keep = None
        if saturated(kind, value, _scalars[i]):
            residual, r, keep = linear_observation(value, _scalars[i], residual, r, h, p)
            if not np.any(keep):
                continue
        hp = h @ p
        s = hp @ h.T + r
        solved, ok = innovation_solve(s, hp)
        if not ok:
            if skipped is not None:
                skipped[i] += 1.0
            else:
                report_skipped_update(i)
            continue
        gain = solved.T
        delta = gain @ residual
        if flags & log_fields.LOG_INNOVATION:
            diagnostics[log_fields.INNOVATION] = residual
        if flags & log_fields.LOG_INNOVATION_COV:
            diagnostics[log_fields.INNOVATION_COV] = s.ravel()
        if flags & log_fields.LOG_NIS:
            diagnostics[log_fields.NIS] = innovation_nis(s, residual)
        if flags & log_fields.LOG_RESIDUAL:
            diagnostics[log_fields.RESIDUAL] = residual - h @ delta
        if flags & log_fields.LOG_GAIN:
            diagnostics[log_fields.GAIN] = gain.ravel()
        if diagnostics is not None:
            mask_discarded(diagnostics, flags, keep)
        try:
            q, w, p = _apply_correction(q, w, p, h, r, gain, delta)
        except Exception:  # noqa: BLE001 - Numba allows only Exception; skip the reading
            if skipped is not None:
                skipped[i] += 1.0
            else:
                report_skipped_update(i)
            continue
    if flags & log_fields.LOG_ATTITUDE_COV:
        diagnostics[log_fields.DIAG_ATTITUDE_COV] = p[:3, :3].ravel()
    if flags & log_fields.LOG_RATE_COV:
        diagnostics[log_fields.DIAG_RATE_COV] = p[3:, 3:].ravel()
    if flags & log_fields.LOG_NEES:
        error_q = multiply(truth_q, conjugate(q))
        error = np.empty(6)
        error[:3] = quaternion_to_rotation_vector(error_q)
        error[3:] = truth_w - w
        diagnostics[log_fields.NEES] = attitude_nees(p, error)
    return q, w, p


@njit(cache=True, nogil=True)
def _correct_gyro_reading(
    q: np.ndarray,
    w: np.ndarray,
    p: np.ndarray,
    value: np.ndarray,
    orientation_i: np.ndarray,
    misalignment_i: np.ndarray,
    bias_i: np.ndarray,
    chol_i: np.ndarray,
    scalars_i: np.ndarray,
    sensor_idx: int,
    skipped: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mounting_q = normalize_quaternion(multiply(misalignment_i, orientation_i))
    mount = quaternion_to_dcm(mounting_q)
    noise = np.empty((3, 3))
    for row in range(3):
        for column in range(3):
            noise[row, column] = 0.0
            for k in range(3):
                noise[row, column] += chol_i[row, k] * chol_i[column, k]
    h = np.zeros((3, 6))
    h[:, 3:] = mount
    residual = value - bias_i[:3] - mount @ w
    if saturated(SENSOR_GYROSCOPE, value, scalars_i):
        residual, noise, keep = linear_observation(value, scalars_i, residual, noise, h, p)
        if not np.any(keep):
            return q, w, p
    try:
        q, w, p = correct(q, w, p, residual, h, noise)
    except Exception:  # noqa: BLE001 - Numba allows only Exception; skip the reading
        if skipped is not None:
            skipped[sensor_idx] += 1.0
        else:
            report_skipped_update(sensor_idx)
    return q, w, p


@njit(cache=True, nogil=True)
def _correct_tracker_reading(
    q: np.ndarray,
    w: np.ndarray,
    p: np.ndarray,
    value: np.ndarray,
    orientation_i: np.ndarray,
    misalignment_i: np.ndarray,
    chol_i: np.ndarray,
    sensor_idx: int,
    skipped: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mounting_q = normalize_quaternion(multiply(misalignment_i, orientation_i))
    noise = np.empty((3, 3))
    for row in range(3):
        for column in range(3):
            noise[row, column] = 0.0
            for k in range(3):
                noise[row, column] += chol_i[row, k] * chol_i[column, k]
    try:
        q, w, p = correct_star_tracker(q, w, p, value, mounting_q, noise)
    except Exception:  # noqa: BLE001 - Numba allows only Exception; skip the reading
        if skipped is not None:
            skipped[sensor_idx] += 1.0
        else:
            report_skipped_update(sensor_idx)
    return q, w, p


def step_py(
    q: np.ndarray,
    w: np.ndarray,
    p: np.ndarray,
    acceleration_psd: np.ndarray,
    dt: float,
    readings: np.ndarray,
    sensor_config: tuple[np.ndarray, ...],
    references: np.ndarray | None = None,
    model: tuple[np.ndarray, ...] | None = None,
    inputs: tuple[np.ndarray, ...] | None = None,
    skipped: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Python counterpart of ``step`` compiling only active prediction/sensor kernels."""
    if model is not None and model[0][0] == 1:
        q, w, p = predict_dynamics(q, w, p, acceleration_psd, dt, model, inputs)
    else:
        q, w, p = predict(q, w, p, acceleration_psd, dt)
    (
        code,
        orientation,
        misalignment,
        bias,
        chol,
        _normal,
        _fov,
        _scalars,
        enabled,
        offsets,
        _counts,
        _starts,
    ) = sensor_config
    for i in range(code.size):
        if not enabled[i]:
            continue
        kind = int(code[i])
        if kind in (
            SENSOR_MAGNETOMETER,
            SENSOR_COARSE_SUN_SENSOR,
            SENSOR_FINE_SUN_SENSOR,
            SENSOR_FINE_EARTH_SENSOR,
        ):
            q, w, p = update_direction(
                q, w, p, readings, sensor_config, references, False, i, skipped=skipped
            )
            continue
        if kind != SENSOR_GYROSCOPE and kind != SENSOR_AUTONOMOUS_STAR_TRACKER:
            continue
        offset = int(offsets[i])
        width = int(SENSOR_WIDTHS[kind])
        value = readings[offset : offset + width]
        if kind == SENSOR_AUTONOMOUS_STAR_TRACKER and value.size == 4 and not np.any(value):
            continue
        if not np.all(np.isfinite(value)):
            continue
        if kind == SENSOR_GYROSCOPE:
            q, w, p = _correct_gyro_reading(
                q,
                w,
                p,
                value,
                orientation[i],
                misalignment[i],
                bias[i],
                chol[i],
                _scalars[i],
                i,
                skipped,
            )
        else:
            q, w, p = _correct_tracker_reading(
                q, w, p, value, orientation[i], misalignment[i], chol[i], i, skipped
            )
    return q, w, p
