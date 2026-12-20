"""Six-error-state batched unscented Kalman filter. All hot-loop operations are Numba nopython kernels."""

import numpy as np
from GenADCS.backends.shared._runtime_spec import (
    SENSOR_WIDTHS,
    SENSOR_RESIDUAL_WIDTHS,
    SENSOR_AUTONOMOUS_STAR_TRACKER,
    SENSOR_COARSE_SUN_SENSOR,
    SENSOR_FINE_EARTH_SENSOR,
    SENSOR_FINE_SUN_SENSOR,
    SENSOR_GYROSCOPE,
    SENSOR_MAGNETOMETER,
)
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
    quaternion_mean,
    quaternion_to_rotation_vector,
    rotation_vector_to_quaternion,
)
from GenADCS.backends.python.helpers.math.rotations.sensor_kernels import (
    so3_left_jacobian,
)

from .attitude_sequential_ukf import (
    _correct_unscented,
    _fine_deviations,
    _record_measurement_diagnostics,
    _sensor_noise_matrix,
    _sigma_points,
    _state_deviations,
    _wrap_angles,
    predict,
    predict_dynamics,
)
from .base import AttitudeFilter
from .direction_updates import (
    coarse_sun_censoring,
    latent_field,
    latent_measurement,
    ungated_measurement,
)
from .innovation import attitude_nees, innovation_nis, innovation_solve, report_skipped_update
from GenADCS.backends.shared.simulationresult import estimator_log as log_fields
from .saturated_updates import mask_discarded, saturated, sigma_observation, use_latent_field


class AttitudeBatchedUKF(AttitudeFilter):
    """Multiplicative batched unscented Kalman attitude estimator.

    The state is the Hamilton quaternion (scalar first) q_B←I, which maps
    inertial vectors into the body frame, and the body rate. The attitude
    error is a body-frame rotation vector ``delta_theta`` applied by left
    multiplication, ``q = Exp(delta_theta) ⊗ q_hat``; sigma points, residuals
    and the post-update reset all use this convention, as in ``AttitudeMEKF``.

    Uses a 6-dimensional tangent error state ``[delta_theta, delta_omega]``
    with 13 sigma points. Each tick has two parts:

    1. Gyroscopes, magnetometers, star trackers and coarse Sun sensors with a
       finite reading are stacked into a single measurement update, which
       does not depend on the sensor order.
    2. Each fine Sun or fine Earth sensor with a finite reading is then
       applied on its own, in sensor order, with sigma points drawn again
       from the estimate left by the updates before it. This is the update of
       ``AttitudeSequentialUKF``. The two angles are far from linear over a
       wide prior, and stacking them on the prior sigma points made the
       filter overconfident.

    A fine Sun or Earth sensor reading is fused whenever it is finite (the
    sensor saw the target). Sigma points are not tested against the sensor's
    field of view.

    A sensor with a finite reading that cannot be used (its predicted
    measurement is not finite, or its innovation covariance is singular) is
    skipped, and counted in ``skipped_measurements`` by a simulation.

    Diagnostics (innovation, its covariance, NIS, residual, gain) describe the
    last update of the tick: the last fine sensor applied, or the first three
    rows of the stacked update when no fine sensor was applied.

    Args:
        quaternion: Initial attitude estimate q_B←I (Hamilton, scalar first);
            normalized on input.
        rate: Initial body angular rate estimate [rad/s], body frame.
        covariance: Initial 6x6 error covariance over ``[delta_theta,
            delta_omega]`` [rad^2, (rad/s)^2].
        acceleration_psd: Spectral density of the white angular acceleration
            [rad^2/s^3]: a scalar or a symmetric 3x3 matrix.
        alpha: Spread of the sigma points in the scaled unscented
            transform; must be positive. Default 1.0. If the widest sigma
            point would rotate more than 2*arcsin(0.95) (about 144 deg), alpha
            is reduced for that step.
        beta: Prior-distribution parameter of the scaled unscented transform
            (2 is optimal for a Gaussian prior). Default 2.0.
        kappa: Secondary scaling parameter of the scaled unscented transform.
            Default 0.0. ``alpha**2 * (6 + kappa)`` must be positive.
        record: Names of extra diagnostic fields to record (see
            ``DIAGNOSTIC_FIELDS``). Default: none.
    """

    def __init__(
        self,
        quaternion: np.ndarray,
        rate: np.ndarray,
        covariance: np.ndarray,
        acceleration_psd: float | np.ndarray,
        *,
        alpha: float = 1.0,
        beta: float = 2.0,
        kappa: float = 0.0,
        record: tuple[str, ...] = (),
        propagation: str = "dynamics",
        inertia: np.ndarray | None = None,
        disturbance_torques: tuple[str, ...] = (),
        control_noise: np.ndarray | None = None,
        saturation_policy: str = "discard",
        saturation_inflation: float | None = None,
    ) -> None:
        super().__init__(
            quaternion,
            rate,
            covariance,
            acceleration_psd,
            record=record,
            propagation=propagation,
            inertia=inertia,
            disturbance_torques=disturbance_torques,
            control_noise=control_noise,
            saturation_policy=saturation_policy,
            saturation_inflation=saturation_inflation,
        )
        alpha_f = float(alpha)
        beta_f = float(beta)
        kappa_f = float(kappa)
        if not np.isfinite(alpha_f) or alpha_f <= 0.0:
            raise ValueError("alpha must be finite and positive")
        if not np.isfinite(beta_f):
            raise ValueError("beta must be finite")
        if not np.isfinite(kappa_f):
            raise ValueError("kappa must be finite")
        if alpha_f * alpha_f * (self.COVARIANCE_SIZE + kappa_f) <= 0.0:
            raise ValueError("alpha and kappa must give a positive UKF scale")
        self.alpha = alpha_f
        self.beta = beta_f
        self.kappa = kappa_f
        self.ukf_params = np.array([alpha_f, beta_f, kappa_f], dtype=np.float64)


@njit(cache=True, nogil=True)
def _select(matrix: np.ndarray, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
    out = np.empty((rows.size, cols.size))
    for a in range(rows.size):
        for b in range(cols.size):
            out[a, b] = matrix[rows[a], cols[b]]
    return out


@njit(cache=True, nogil=True)
def _nonsingular_rows(
    p_zz: np.ndarray,
    block_sensor: np.ndarray,
    block_start: np.ndarray,
    block_width: np.ndarray,
    n_blocks: int,
    skipped: np.ndarray | None,
) -> np.ndarray:
    """Rows of the sensor blocks kept after dropping each block that makes
    the stacked innovation covariance fail the shared singular test. Each
    dropped sensor is counted in ``skipped`` or, without it, raises a warning."""
    rows = np.empty(p_zz.shape[0], dtype=np.int64)
    kept = 0
    for b in range(n_blocks):
        for k in range(block_width[b]):
            rows[kept + k] = block_start[b] + k
        trial = rows[: kept + block_width[b]]
        _, ok = innovation_solve(_select(p_zz, trial, trial), np.zeros((trial.size, 1)))
        if ok:
            kept += block_width[b]
        else:
            if skipped is not None:
                skipped[block_sensor[b]] += 1.0
            else:
                report_skipped_update(block_sensor[b])
    return rows[:kept].copy()


@njit(cache=True, nogil=True)
def step(
    q: np.ndarray,
    w: np.ndarray,
    p: np.ndarray,
    acceleration_psd: np.ndarray,
    dt: float,
    readings: np.ndarray,
    sensor_config: tuple[np.ndarray, ...],
    flags: int = 0,
    truth_q: np.ndarray | None = None,
    truth_w: np.ndarray | None = None,
    diagnostics: np.ndarray | None = None,
    references: np.ndarray | None = None,
    alpha: float = 1.0,
    beta: float = 2.0,
    kappa: float = 0.0,
    model=None,
    inputs=None,
    skipped: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Predict and consume all valid attitude sensor readings at one tick.

    Fine Sun and fine Earth sensors (codes 4 and 5) are applied one at a time
    after the stacked update of the other sensors; see ``AttitudeBatchedUKF``.

    ``skipped`` (one entry per sensor) counts the readings whose update was not
    possible (``skipped_measurements`` in ``ResultsFormat``); without it each one
    raises a ``RuntimeWarning``.
    """
    if dt != 0.0 and model is not None and model[0][0] == 1:
        q, w, p = predict_dynamics(
            q, w, p, acceleration_psd, dt, model, inputs, alpha, beta, kappa
        )
    else:
        q, w, p = predict(q, w, p, acceleration_psd, dt, alpha, beta, kappa)
    (
        code,
        orientation,
        misalignment,
        bias,
        chol,
        _normal,
        _fov,
        scalars,
        enabled,
        offsets,
        _counts,
        _starts,
    ) = sensor_config

    q_pts, w_pts, w_m, w_c = _sigma_points(q, w, p, alpha, beta, kappa)
    count = q_pts.shape[0]
    dx_pts = _state_deviations(q_pts, w_pts, q, w)

    # Exactly known attitudes have no cross-covariance even if q*q* rounds.
    if np.all(p[:3, :3] == 0.0):
        dx_pts[:, :3] = 0.0

    max_meas = 3 * code.size
    dz_buf = np.empty((max_meas, count))
    res_buf = np.empty(max_meas)
    r_buf = np.zeros((max_meas, max_meas))
    block_sensor = np.empty(code.size, dtype=np.int64)
    block_start = np.empty(code.size, dtype=np.int64)
    block_width = np.empty(code.size, dtype=np.int64)
    n_blocks = 0
    has_gyro = False
    active_rows = None
    m_total = 0
    fine_sensor = np.empty(code.size, dtype=np.int64)
    n_fine = 0

    for i in range(code.size):
        kind = code[i]
        if not enabled[i] or kind not in (
            SENSOR_GYROSCOPE,
            SENSOR_MAGNETOMETER,
            SENSOR_AUTONOMOUS_STAR_TRACKER,
            SENSOR_COARSE_SUN_SENSOR,
            SENSOR_FINE_SUN_SENSOR,
            SENSOR_FINE_EARTH_SENSOR,
        ):
            continue
        obs_width = SENSOR_WIDTHS[kind]
        observed = readings[offsets[i] : offsets[i] + obs_width]
        if kind == SENSOR_AUTONOMOUS_STAR_TRACKER and observed.size == 4 and not np.any(observed):
            continue
        if not np.all(np.isfinite(observed)):
            continue

        meas_width = SENSOR_RESIDUAL_WIDTHS[kind]
        r_i = _sensor_noise_matrix(kind, meas_width, chol[i], scalars[i])
        on_rail = saturated(kind, observed, scalars[i])
        latent_magnetic = use_latent_field(kind, scalars[i])
        if kind == SENSOR_GYROSCOPE:
            mount_q = normalize_quaternion(multiply(misalignment[i], orientation[i]))
            mount = quaternion_to_dcm(mount_q)
            # Rotate the rate deviations directly. A fixed bias shifts only
            # the mean and subtraction after rotation loses small deviations.
            z_mean = mount @ w_pts[0] + bias[i, :3]
            dz_buf[m_total : m_total + 3, :] = mount @ dx_pts[:, 3:].T.copy()
            res_buf[m_total : m_total + 3] = observed - z_mean
        elif kind == SENSOR_AUTONOMOUS_STAR_TRACKER:
            mount_q = normalize_quaternion(multiply(misalignment[i], orientation[i]))
            z_pts = np.empty((count, 4))
            for k in range(count):
                z_pts[k] = normalize_quaternion(multiply(mount_q, q_pts[k]))
            z_mean = quaternion_mean(z_pts, w_m)
            z_mean_conj = conjugate(z_mean)
            for k in range(count):
                dz_buf[m_total : m_total + 3, k] = quaternion_to_rotation_vector(
                    multiply(z_pts[k], z_mean_conj)
                )
            res_buf[m_total : m_total + 3] = quaternion_to_rotation_vector(
                multiply(normalize_quaternion(observed), z_mean_conj)
            )
        else:
            if references is None:
                raise ValueError(
                    "magnetic and optical corrections require inertial references"
                )
            if kind == SENSOR_FINE_SUN_SENSOR or kind == SENSOR_FINE_EARTH_SENSOR:
                # Applied one at a time after the stacked update.
                fine_sensor[n_fine] = i
                n_fine += 1
                continue
            z_pts = np.empty((count, meas_width))
            all_finite = True
            for k in range(count):
                if latent_magnetic:
                    z_k = latent_field(q_pts[k], i, sensor_config, references, bias[i, :3])
                else:
                    z_k = latent_measurement(q_pts[k], i, sensor_config, references)
                if not np.all(np.isfinite(z_k)):
                    all_finite = False
                    break
                z_pts[k] = z_k
            if not all_finite:
                if skipped is not None:
                    skipped[i] += 1.0
                else:
                    report_skipped_update(i)
                continue
            z_mean = w_m @ z_pts
            dz_pts = z_pts - z_mean
            if kind == SENSOR_COARSE_SUN_SENSOR:
                # Moments of the clipped reading; no change far from the limits.
                z_mean[0], slope, r_i[0, 0] = coarse_sun_censoring(
                    z_mean[0],
                    (w_c * dz_pts[:, 0] ** 2).sum(),
                    observed[0],
                    i,
                    sensor_config,
                )
                dz_pts *= slope
            dz_buf[m_total : m_total + meas_width, :] = dz_pts.T
            res_buf[m_total : m_total + meas_width] = observed - z_mean

        if on_rail:
            # Mask deviations before building cross-covariances and Joseph errors.
            end = m_total + 3
            effective, r_i, kept = sigma_observation(
                observed, scalars[i], res_buf[m_total:end], r_i, dz_buf[m_total:end, :].T, w_c
            )
            if not np.any(kept):
                continue
            res_buf[m_total:end] = effective
            if diagnostics is not None and not np.all(kept):
                if active_rows is None:
                    active_rows = np.ones(max_meas, dtype=np.bool_)
                active_rows[m_total:end] = kept
        r_buf[m_total : m_total + meas_width, m_total : m_total + meas_width] = r_i
        has_gyro = has_gyro or kind == SENSOR_GYROSCOPE
        block_sensor[n_blocks] = i
        block_start[n_blocks] = m_total
        block_width[n_blocks] = meas_width
        n_blocks += 1
        m_total += meas_width

    if m_total > 0:
        dz_t = np.ascontiguousarray(dz_buf[:m_total, :])
        res_all = res_buf[:m_total]
        r_all = r_buf[:m_total, :m_total]

        p_zz = (dz_t * w_c) @ dz_t.T + r_all
        p_zz = 0.5 * (p_zz + p_zz.T)
        p_xz = (dx_pts.T * w_c) @ dz_t.T
        solved, update_ok = innovation_solve(p_zz, p_xz.T.copy())
        if not update_ok:
            # Drop only the offending sensors: keep each block, in sensor
            # order, while the kept rows still pass the shared singular test.
            rows = _nonsingular_rows(
                p_zz, block_sensor, block_start, block_width, n_blocks, skipped
            )
            if rows.size > 0:
                p_zz = _select(p_zz, rows, rows)
                p_xz = _select(p_xz, np.arange(p_xz.shape[0]), rows)
                res_all = res_all[rows]
                if active_rows is not None:
                    active_rows = active_rows[rows]
                has_gyro = False
                for j in range(n_blocks):
                    if code[block_sensor[j]] == SENSOR_GYROSCOPE and block_start[j] in rows:
                        has_gyro = True
                        break
                if has_gyro:
                    dz_t = dz_t[rows]
                    r_all = r_all[rows][:, rows]
                m_total = rows.size
                solved, update_ok = innovation_solve(p_zz, p_xz.T.copy())
        if update_ok:
            gain = solved.T
            delta = gain @ res_all
            p_prior = p

            q = normalize_quaternion(
                multiply(rotation_vector_to_quaternion(delta[:3]), q)
            )
            w = w + delta[3:]
            if has_gyro:
                # Correct each sigma error before accumulating the covariance.
                # For linear observations this is the Joseph form. Retain the
                # existing nonlinear measurement deviations for mixed batches.
                errors = dx_pts.T - gain @ dz_t
                p_raw = (errors * w_c) @ errors.T + gain @ np.ascontiguousarray(r_all) @ gain.T
            else:
                p_raw = p - gain @ p_zz @ gain.T
            # Exact reset: with q_true = Exp(e) q_hat and the estimate moved by
            # Exp(delta), the error about the new estimate is J_l(delta) (e - delta)
            # to first order in (e - delta), for any size of delta.
            reset = np.eye(6)
            reset[:3, :3] = so3_left_jacobian(delta[:3])
            p = reset @ p_raw @ reset.T
            p = 0.5 * (p + p.T)

            if diagnostics is not None:
                diag_w = min(3, m_total)
                if flags & log_fields.LOG_INNOVATION:
                    diagnostics[log_fields.INNOVATION] = np.nan
                    diagnostics[
                        log_fields.INNOVATION.start : log_fields.INNOVATION.start + diag_w
                    ] = res_all[:diag_w]
                if flags & log_fields.LOG_INNOVATION_COV:
                    block = np.full((3, 3), np.nan)
                    block[:diag_w, :diag_w] = p_zz[:diag_w, :diag_w]
                    diagnostics[log_fields.INNOVATION_COV] = block.ravel()
                if flags & log_fields.LOG_NIS:
                    diagnostics[log_fields.NIS] = innovation_nis(p_zz, res_all)
                if flags & log_fields.LOG_RESIDUAL:
                    h_eff_t, prior_ok = innovation_solve(p_prior, p_xz)
                    diagnostics[log_fields.RESIDUAL] = np.nan
                    if prior_ok:
                        post_res = res_all - h_eff_t.T @ delta
                        diagnostics[
                            log_fields.RESIDUAL.start : log_fields.RESIDUAL.start + diag_w
                        ] = post_res[:diag_w]
                if flags & log_fields.LOG_GAIN:
                    block = np.full((6, 3), np.nan)
                    block[:, :diag_w] = gain[:, :diag_w]
                    diagnostics[log_fields.GAIN] = block.ravel()
                mask_discarded(diagnostics, flags, active_rows)

    # Fine Sun and Earth sensors, one at a time: sigma points are drawn again
    # from the current estimate and carry no field-of-view test (the finite
    # reading is the gate), as in the sequential UKF.
    if references is not None:
        for f in range(n_fine):
            i = fine_sensor[f]
            observed = readings[offsets[i] : offsets[i] + 2]
            q_pts, w_pts, w_m, w_c = _sigma_points(q, w, p, alpha, beta, kappa)
            dx_pts = _state_deviations(q_pts, w_pts, q, w)
            z_pts = np.empty((count, 2))
            all_finite = True
            for k in range(count):
                z_k = ungated_measurement(q_pts[k], i, sensor_config, references)
                if not np.all(np.isfinite(z_k)):
                    all_finite = False
                    break
                z_pts[k] = z_k
            if not all_finite:
                if skipped is not None:
                    skipped[i] += 1.0
                else:
                    report_skipped_update(i)
                continue
            dz_pts, residual, extra = _fine_deviations(
                z_pts, w_m, observed, q_pts, i, sensor_config, references
            )
            # A known attitude gives a constant bearing even when the rate varies.
            if np.all(p[:3, :3] == 0.0):
                dz_pts[:] = 0.0
            r_i = _sensor_noise_matrix(code[i], 2, chol[i], scalars[i]) + extra
            try:
                q_next, w_next, p_next, gain, innovation, _ = _correct_unscented(
                    q, w, p, dx_pts, dz_pts, w_c, r_i, residual
                )
            except Exception:  # noqa: BLE001 - Numba allows only Exception; skip the reading
                if skipped is not None:
                    skipped[i] += 1.0
                else:
                    report_skipped_update(i)
                continue
            if diagnostics is not None:
                post_pred = ungated_measurement(q_next, i, sensor_config, references)
                if np.all(np.isfinite(post_pred)):
                    post_res = _wrap_angles(observed - post_pred)
                else:
                    post_res = np.full(2, np.nan)
                _record_measurement_diagnostics(
                    diagnostics, flags, 2, residual, innovation, post_res, gain
                )
            q, w, p = q_next, w_next, p_next

    if diagnostics is not None:
        if flags & log_fields.LOG_ATTITUDE_COV:
            diagnostics[log_fields.DIAG_ATTITUDE_COV] = p[:3, :3].ravel()
        if flags & log_fields.LOG_RATE_COV:
            diagnostics[log_fields.DIAG_RATE_COV] = p[3:, 3:].ravel()
        if flags & log_fields.LOG_NEES and truth_q is not None and truth_w is not None:
            error = np.empty(6)
            error[:3] = quaternion_to_rotation_vector(multiply(truth_q, conjugate(q)))
            error[3:] = truth_w - w
            diagnostics[log_fields.NEES] = attitude_nees(p, error)

    return q, w, p
