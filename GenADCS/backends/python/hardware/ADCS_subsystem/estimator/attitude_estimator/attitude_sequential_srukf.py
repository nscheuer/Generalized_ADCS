"""Six-error-state square-root unscented Kalman filter. All hot-loop operations are Numba nopython kernels."""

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
    _chart_limited_alpha,
    _cholesky_psd,
    _fine_deviations,
    _record_measurement_diagnostics,
    _second_order_noise,
    _sigma_attitudes,
    _state_deviations,
    _ukf_weights,
    _wrap_angles,
)
from .base import AttitudeFilter
from .direction_updates import (
    coarse_sun_censoring,
    latent_field,
    non_detection_sigma_terms,
)
from .direction_updates import ungated_latent_measurement as latent_measurement
from .direction_updates import ungated_measurement as direction_measurement
from .innovation import (
    attitude_nees,
    innovation_solve,
    report_skipped_update,
    sqrt_factor_singular,
    whiten_in_place,
)
from .process_model import discrete_noise, propagate
from GenADCS.backends.shared.simulationresult import estimator_log as log_fields
from .saturated_updates import mask_discarded, saturated, square_root_observation, use_latent_field


class AttitudeSequentialSRUKF(AttitudeFilter):
    """Multiplicative square-root unscented Kalman attitude estimator.

    The state is the Hamilton quaternion (scalar first) q_B←I, which maps
    inertial vectors into the body frame, and the body rate. The attitude
    error is a body-frame rotation vector ``delta_theta`` applied by left
    multiplication, ``q = Exp(delta_theta) ⊗ q_hat``; sigma points, residuals
    and the post-update reset all use this convention, as in ``AttitudeMEKF``.

    Uses a 6-dimensional tangent error state ``[delta_theta, delta_omega]``
    with 13 sigma points, propagating and updating the lower-triangular
    Cholesky factor ``S`` (``P = S @ S.T``) via QR decompositions and rank-1
    Cholesky updates/downdates across all attitude sensors.

    A fine Sun or Earth sensor reading is fused whenever it is finite (the
    sensor saw the target). Sigma points are not tested against the sensor's
    field of view.

    ``fine_sensor_underweighting`` (on by default) underweights such an
    update from a wide prior, as in ``AttitudeSequentialUKF``: the computed
    second-order covariance is added to ``R`` and the square-root noise factor
    is refactored.

    With ``fine_sensor_no_reading_update`` (off by default) a fine Sun or fine
    Earth sensor that returns no reading is used as "target outside the field
    of view": a non-detection update on the angle from the nearest side of the
    field of view, with the moments of the truncated normal distribution (see
    ``direction_updates.non_detection_sigma_terms``). The Sun sensor is used
    this way only while the Sun is not eclipsed.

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
        fine_sensor_underweighting: Add the computed second-order covariance
            to the noise of fine Sun/Earth updates (see above). Default True. Pass
            False for the plain unscented update.
        fine_sensor_no_reading_update: Use a missing fine Sun/Earth reading
            as a non-detection update (see above). Default False.
        propagation, inertia, disturbance_torques, control_noise: The
            process model, as in ``AttitudeEstimator``. Default
            ``"dynamics"`` (sigma points follow the rigid-body model);
            ``"constant_rate"`` keeps the constant-rate model.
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
        fine_sensor_underweighting: bool = True,
        fine_sensor_no_reading_update: bool = False,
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
        self.fine_sensor_underweighting = bool(fine_sensor_underweighting)
        self.fine_sensor_no_reading_update = bool(fine_sensor_no_reading_update)


@njit(cache=True, nogil=True)
def _cholupdate(
    s_mat: np.ndarray, vec: np.ndarray, sign: float, innovation: bool = False,
) -> np.ndarray:
    """Rank-1 Cholesky update (sign=+1) or downdate (sign=-1) on lower-triangular S."""
    n = s_mat.shape[0]
    out = s_mat.copy()
    x = vec.copy()
    for k in range(n):
        diag = out[k, k]
        r2 = diag * diag + sign * x[k] * x[k]
        if abs(diag) < 1.0e-15 or r2 <= 1.0e-30:
            p_fallback = s_mat @ s_mat.T + sign * np.outer(vec, vec)
            if innovation:
                # Zero right-hand sides run only the relative pivot test.
                # Check before the state covariance fallback adds jitter.
                _, ok = innovation_solve(p_fallback, np.empty((n, 0)))
                if not ok:
                    # Return a singular measurement factor for the same pivot
                    # check as the QR path. State downdates must still raise.
                    return np.zeros_like(s_mat)
            return _cholesky_psd(p_fallback)
        r = np.sqrt(r2)
        c = r / diag
        s = x[k] / diag
        out[k, k] = r
        if k + 1 < n:
            for j in range(k + 1, n):
                out[j, k] = (out[j, k] + sign * s * x[j]) / c
                x[j] = c * x[j] - s * out[j, k]
    return out


@njit(cache=True, nogil=True)
def _sigma_points_from_sqrt(
    q: np.ndarray,
    w: np.ndarray,
    s_mat: np.ndarray,
    alpha: float = 1.0,
    beta: float = 2.0,
    kappa: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n = 6
    gamma, w_m, w_c = _ukf_weights(
        _chart_limited_alpha(alpha, kappa, s_mat), beta, kappa, n
    )
    q_pts = np.empty((2 * n + 1, 4))
    w_pts = np.empty((2 * n + 1, 3))
    q_pts[0] = normalize_quaternion(q)
    w_pts[0] = w
    for i in range(n):
        offset = gamma * s_mat[:, i]
        q_pts[1 + i], q_pts[1 + n + i] = _sigma_attitudes(q_pts[0], offset[:3])
        w_pts[1 + i] = w + offset[3:]
        w_pts[1 + n + i] = w - offset[3:]
    return q_pts, w_pts, w_m, w_c


@njit(cache=True, nogil=True)
def _square_root_prediction(
    q_prop: np.ndarray,
    w_prop: np.ndarray,
    w_m: np.ndarray,
    w_c: np.ndarray,
    noise: np.ndarray,
    dt: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mean and QR/cholupdate square root of propagated sigma points plus ``noise``."""
    count = q_prop.shape[0]
    q_mean = quaternion_mean(q_prop, w_m)
    w_mean = w_m @ w_prop
    deviations = _state_deviations(q_prop, w_prop, q_mean, w_mean)

    # Build compound matrix A = [sqrt(w_c[1:]) * deviations[1:]; S_Q.T]
    has_noise = dt > 0.0 and np.max(np.abs(noise)) > 0.0
    rows = (count - 1) + (6 if has_noise else 0)
    compound = np.empty((rows, 6))
    for k in range(1, count):
        compound[k - 1] = np.sqrt(w_c[k]) * deviations[k]
    if has_noise:
        s_q = _cholesky_psd(noise)
        compound[count - 1 :] = s_q.T
    _, r_qr = np.linalg.qr(compound)
    s_pred = r_qr.T
    # Enforce positive diagonal convention on lower-triangular S_pred
    for i in range(6):
        if s_pred[i, i] < 0.0:
            s_pred[:, i] = -s_pred[:, i]

    sign0 = 1.0 if w_c[0] >= 0.0 else -1.0
    s_pred = _cholupdate(s_pred, np.sqrt(abs(w_c[0])) * deviations[0], sign0)
    return q_mean, w_mean, s_pred


@njit(cache=True, nogil=True)
def _predict_sqrt(
    q: np.ndarray,
    w: np.ndarray,
    s_mat: np.ndarray,
    acceleration_psd: np.ndarray,
    dt: float,
    alpha: float = 1.0,
    beta: float = 2.0,
    kappa: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not np.isfinite(dt) or dt < 0.0:
        raise ValueError("dt must be finite and nonnegative")
    if dt == 0.0:
        # No elapsed time. Avoid inventing spread by recombining sigma points.
        _ukf_weights(alpha, beta, kappa)
        # Match the float64 arrays returned by the propagated sigma points.
        return normalize_quaternion(q.astype(np.float64)), w.astype(np.float64), s_mat.copy()
    q_pts, w_pts, w_m, w_c = _sigma_points_from_sqrt(q, w, s_mat, alpha, beta, kappa)
    count = q_pts.shape[0]
    q_prop = np.empty((count, 4))
    w_prop = np.empty((count, 3))
    for k in range(count):
        increment = rotation_vector_to_quaternion(-w_pts[k] * dt)
        q_prop[k] = normalize_quaternion(multiply(increment, q_pts[k]))
        w_prop[k] = w_pts[k]

    noise = np.zeros((6, 6))
    noise[:3, :3] = acceleration_psd * (dt**3 / 3.0)
    noise[:3, 3:6] = -acceleration_psd * (dt**2 / 2.0)
    noise[3:6, :3] = noise[:3, 3:6]
    noise[3:6, 3:6] = acceleration_psd * dt
    return _square_root_prediction(q_prop, w_prop, w_m, w_c, noise, dt)


@njit(cache=True, nogil=True)
def _predict_sqrt_dynamics(
    q: np.ndarray,
    w: np.ndarray,
    s_mat: np.ndarray,
    acceleration_psd: np.ndarray,
    dt: float,
    model,
    inputs,
    alpha: float = 1.0,
    beta: float = 2.0,
    kappa: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Square-root prediction through the rigid-body process model.

    The additive noise is the Van Loan ``Qd`` at the prior mean plus the held
    actuator-noise term through the exact command columns of the prior mean's
    RK4 step (``process_model.discrete_noise``). The Cholesky factor of their
    sum is folded in through the same QR as the constant-rate noise.
    """
    if not np.isfinite(dt) or dt < 0.0:
        raise ValueError("dt must be finite and nonnegative")
    if dt == 0.0:
        return _predict_sqrt(q, w, s_mat, acceleration_psd, dt, alpha, beta, kappa)
    q_pts, w_pts, w_m, w_c = _sigma_points_from_sqrt(q, w, s_mat, alpha, beta, kappa)
    count = q_pts.shape[0]
    q_prop = np.empty((count, 4))
    w_prop = np.empty((count, 3))
    for k in range(count):
        q_prop[k], w_prop[k] = propagate(q_pts[k], w_pts[k], model, inputs, dt)
    noise = discrete_noise(q, w, acceleration_psd, model, inputs, dt)
    return _square_root_prediction(q_prop, w_prop, w_m, w_c, noise, dt)


@njit(cache=True, nogil=True)
def predict(
    q: np.ndarray,
    w: np.ndarray,
    p: np.ndarray,
    acceleration_psd: np.ndarray,
    dt: float,
    alpha: float = 1.0,
    beta: float = 2.0,
    kappa: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Propagate sigma points in square-root form and return covariance P = S @ S.T."""
    s_in = _cholesky_psd(p)
    q_mean, w_mean, s_pred = _predict_sqrt(
        q, w, s_in, acceleration_psd, dt, alpha, beta, kappa
    )
    p_pred = s_pred @ s_pred.T
    return q_mean, w_mean, 0.5 * (p_pred + p_pred.T)


@njit(cache=True, nogil=True)
def predict_dynamics(
    q: np.ndarray,
    w: np.ndarray,
    p: np.ndarray,
    acceleration_psd: np.ndarray,
    dt: float,
    model,
    inputs,
    alpha: float = 1.0,
    beta: float = 2.0,
    kappa: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Dynamics-model prediction in square-root form; returns ``P = S S^T``."""
    s_in = _cholesky_psd(p)
    q_mean, w_mean, s_pred = _predict_sqrt_dynamics(
        q, w, s_in, acceleration_psd, dt, model, inputs, alpha, beta, kappa
    )
    p_pred = s_pred @ s_pred.T
    return q_mean, w_mean, 0.5 * (p_pred + p_pred.T)


@njit(cache=True, nogil=True)
def _sensor_noise_sqrt(
    kind: int, width: int, chol_i: np.ndarray, scalars_i: np.ndarray
) -> np.ndarray:
    if kind == SENSOR_COARSE_SUN_SENSOR:
        s_r = np.zeros((1, 1))
        s_r[0, 0] = abs(scalars_i[2])
        return s_r
    return chol_i[:width, :width].copy()


@njit(cache=True, nogil=True)
def _noise_sqrt_plus(s_r: np.ndarray, extra: np.ndarray) -> np.ndarray:
    """Lower Cholesky factor of ``s_r @ s_r.T + extra`` for a 2x2 noise factor."""
    r = s_r @ s_r.T + extra
    out = np.zeros((2, 2))
    out[0, 0] = np.sqrt(max(r[0, 0], 0.0))
    if out[0, 0] > 0.0:
        out[1, 0] = 0.5 * (r[1, 0] + r[0, 1]) / out[0, 0]
    out[1, 1] = np.sqrt(max(r[1, 1] - out[1, 0] * out[1, 0], 0.0))
    return out


@njit(cache=True, nogil=True)
def srukf_gain(
    dx_pts: np.ndarray, dz_pts: np.ndarray, w_c: np.ndarray, s_r: np.ndarray
) -> tuple[np.ndarray, np.ndarray] | None:
    """Return the innovation factor and gain, or None for a singular reading."""
    count = dz_pts.shape[0]
    m = dz_pts.shape[1]
    compound = np.empty((count - 1 + m, m))
    for k in range(1, count):
        compound[k - 1] = np.sqrt(w_c[k]) * dz_pts[k]
    compound[count - 1 :] = s_r.T
    _, r_z = np.linalg.qr(compound)
    s_z = r_z.T
    for i in range(m):
        if s_z[i, i] < 0.0:
            s_z[:, i] = -s_z[:, i]

    sign0 = 1.0 if w_c[0] >= 0.0 else -1.0
    s_z = _cholupdate(s_z, np.sqrt(abs(w_c[0])) * dz_pts[0], sign0, innovation=True)
    if sqrt_factor_singular(s_z):
        return None
    # Start with P_xz. Solve S_z Y = P_xz.T and S_z.T K.T = Y one state
    # at a time, reusing the cross-covariance rows for the gain.
    gain = (dx_pts.T * w_c) @ dz_pts
    for row in gain:
        whiten_in_place(s_z, row)
        for i in range(m - 1, -1, -1):
            value = row[i]
            for j in range(i + 1, m):
                value -= s_z[j, i] * row[j]
            row[i] = value / s_z[i, i]
    # The one finite test of this solve, the same with Numba on and off. A
    # non-finite cross covariance, or an overflow in either substitution,
    # leaves a non-finite gain, because s_z is finite with a nonzero diagonal.
    # The message is the one the state downdate gives for such a gain where
    # it detects it, here and in C++ and Rust.
    if not np.all(np.isfinite(gain)):
        raise ValueError("UKF covariance must be finite: the SRUKF gain is not finite")
    return s_z, gain


@njit(cache=True, nogil=True)
def _correct_srukf(
    q: np.ndarray,
    w: np.ndarray,
    s_mat: np.ndarray,
    dx_pts: np.ndarray,
    dz_pts: np.ndarray,
    w_c: np.ndarray,
    s_r: np.ndarray,
    residual: np.ndarray,
    gyro_mount: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    m = dz_pts.shape[1]
    solution = srukf_gain(dx_pts, dz_pts, w_c, s_r)
    if solution is None:
        return None
    s_z, gain = solution
    delta = gain @ residual

    q_next = normalize_quaternion(
        multiply(rotation_vector_to_quaternion(delta[:3]), q)
    )
    w_next = w + delta[3:]

    if gyro_mount is not None:
        # Factor the Joseph form in the reset QR below. A downdate can
        # erase the small remaining rate variance of a precise gyro.
        a = np.eye(6)
        a[:, 3:] -= gain @ gyro_mount
        s_raw = np.hstack((a @ s_mat, gain @ s_r))
    else:
        u_mat = gain @ s_z
        s_raw = s_mat.copy()
        for j in range(m):
            s_raw = _cholupdate(s_raw, u_mat[:, j], -1.0)

    # Exact reset: with q_true = Exp(e) q_hat and the estimate moved by
    # Exp(delta), the error about the new estimate is J_l(delta) (e - delta)
    # to first order in (e - delta), for any size of delta.
    reset = np.eye(6)
    reset[:3, :3] = so3_left_jacobian(delta[:3])
    _, r_post = np.linalg.qr((reset @ s_raw).T)
    s_next = r_post.T
    for i in range(6):
        if s_next[i, i] < 0.0:
            s_next[:, i] = -s_next[:, i]

    innovation = s_z @ s_z.T
    return q_next, w_next, s_next, gain, 0.5 * (innovation + innovation.T)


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
    fine_sensor_underweighting: bool = True,
    no_reading_update: bool = False,
    sun_lit: bool = False,
    model=None,
    inputs=None,
    skipped: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Predict and consume all valid attitude sensor readings in square-root form.

    With ``no_reading_update`` a fine Sun or fine Earth sensor whose reading is
    NaN is used as "target outside the field of view"; the Sun sensor only
    while ``sun_lit`` says that the Sun is not eclipsed. ``sun_lit`` defaults
    to False: a caller that leaves it out turns off the update of the fine Sun
    sensor only (the conservative direction); the fine Earth sensor still gets
    it.

    ``skipped`` (one entry per sensor) counts the readings whose update was not
    possible (``skipped_measurements`` in ``ResultsFormat``); without it each one
    raises a ``RuntimeWarning``.
    """
    s_mat = _cholesky_psd(p)
    if model is not None and model[0][0] == 1:
        q, w, s_mat = _predict_sqrt_dynamics(
            q, w, s_mat, acceleration_psd, dt, model, inputs, alpha, beta, kappa
        )
    else:
        q, w, s_mat = _predict_sqrt(
            q, w, s_mat, acceleration_psd, dt, alpha, beta, kappa
        )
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
            if (
                no_reading_update
                and (kind == SENSOR_FINE_SUN_SENSOR or kind == SENSOR_FINE_EARTH_SENSOR)
                and references is not None
                and np.all(np.isnan(observed))
            ):
                # No reading from a fine sensor: its target is outside the
                # field of view (non-detection update; see direction_updates).
                q_pts, w_pts, w_m, w_c = _sigma_points_from_sqrt(
                    q, w, s_mat, alpha, beta, kappa
                )
                dz_pts, shift, spread = non_detection_sigma_terms(
                    q_pts, w_m, w_c, i, sensor_config, references, sun_lit
                )
                if shift != 0.0 or spread != 0.0:
                    dx_pts = _state_deviations(q_pts, w_pts, q, w)
                    p_xz = (dx_pts.T * w_c) @ dz_pts
                    delta = p_xz * shift
                    s_raw = _cholupdate(
                        s_mat, np.sqrt(abs(spread)) * p_xz, 1.0 if spread > 0.0 else -1.0
                    )
                    reset = np.eye(6)
                    reset[:3, :3] = so3_left_jacobian(delta[:3])
                    _, r_post = np.linalg.qr((reset @ s_raw).T)
                    s_mat = r_post.T
                    for a in range(6):
                        if s_mat[a, a] < 0.0:
                            s_mat[:, a] = -s_mat[:, a]
                    q = normalize_quaternion(
                        multiply(rotation_vector_to_quaternion(delta[:3]), q)
                    )
                    w = w + delta[3:]
            continue

        q_pts, w_pts, w_m, w_c = _sigma_points_from_sqrt(
            q, w, s_mat, alpha, beta, kappa
        )
        count = q_pts.shape[0]
        dx_pts = _state_deviations(q_pts, w_pts, q, w)
        meas_width = SENSOR_RESIDUAL_WIDTHS[kind]
        s_r = _sensor_noise_sqrt(kind, meas_width, chol[i], scalars[i])

        on_rail = saturated(kind, observed, scalars[i])
        latent_magnetic = use_latent_field(kind, scalars[i])
        keep = None
        if kind == SENSOR_GYROSCOPE:
            mount_q = normalize_quaternion(multiply(misalignment[i], orientation[i]))
            mount = quaternion_to_dcm(mount_q)
            # Rotate the rate deviations directly. A fixed bias shifts only
            # the mean and subtraction after rotation loses small deviations.
            z_mean = mount @ w_pts[0] + bias[i, :3]
            dz_pts = dx_pts[:, 3:].copy() @ mount.T
            residual = observed - z_mean
            effective = observed
            if on_rail:
                residual, s_r, keep = square_root_observation(
                    observed, scalars[i], residual, s_r, dz_pts, w_c, mount
                )
                if not np.any(keep):
                    continue
                effective = z_mean + residual
            correction = _correct_srukf(q, w, s_mat, dx_pts, dz_pts, w_c, s_r, residual, mount)
            if correction is None:
                if skipped is not None:
                    skipped[i] += 1.0
                else:
                    report_skipped_update(i)
                continue
            q_next, w_next, s_next, gain, innovation = correction
            if diagnostics is not None:
                post_res = effective - (mount @ w_next + bias[i, :3])
                _record_measurement_diagnostics(
                    diagnostics, flags, 3, residual, innovation, post_res, gain
                )
                mask_discarded(diagnostics, flags, keep)
            q, w, s_mat = q_next, w_next, s_next
        elif kind == SENSOR_AUTONOMOUS_STAR_TRACKER:
            mount_q = normalize_quaternion(multiply(misalignment[i], orientation[i]))
            z_pts = np.empty((count, 4))
            for k in range(count):
                z_pts[k] = normalize_quaternion(multiply(mount_q, q_pts[k]))
            z_mean = quaternion_mean(z_pts, w_m)
            z_mean_conj = conjugate(z_mean)
            dz_pts = np.empty((count, 3))
            for k in range(count):
                dz_pts[k] = quaternion_to_rotation_vector(
                    multiply(z_pts[k], z_mean_conj)
                )
            residual = quaternion_to_rotation_vector(
                multiply(normalize_quaternion(observed), z_mean_conj)
            )
            correction = _correct_srukf(q, w, s_mat, dx_pts, dz_pts, w_c, s_r, residual)
            if correction is None:
                if skipped is not None:
                    skipped[i] += 1.0
                else:
                    report_skipped_update(i)
                continue
            q_next, w_next, s_next, gain, innovation = correction
            if diagnostics is not None:
                post_pred = normalize_quaternion(multiply(mount_q, q_next))
                post_res = quaternion_to_rotation_vector(
                    multiply(normalize_quaternion(observed), conjugate(post_pred))
                )
                _record_measurement_diagnostics(
                    diagnostics, flags, 3, residual, innovation, post_res, gain
                )
            q, w, s_mat = q_next, w_next, s_next
        else:
            if references is None:
                raise ValueError(
                    "magnetic and optical corrections require inertial references"
                )
            # No field-of-view test on sigma points: the finite reading is the gate.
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
                continue
            effective = observed
            if kind == SENSOR_FINE_SUN_SENSOR or kind == SENSOR_FINE_EARTH_SENSOR:
                dz_pts, residual, extra = _fine_deviations(
                    z_pts, w_m, observed, q_pts, i, sensor_config, references
                )
                if fine_sensor_underweighting:
                    extra += _second_order_noise(
                        q, i, sensor_config, references, dx_pts, w_m, z_pts[0]
                    )
                    if not np.all(np.isfinite(extra)):
                        continue
                if extra[0, 0] > 0.0 or extra[1, 1] > 0.0:
                    s_r = _noise_sqrt_plus(s_r, extra)
            else:
                z_mean = w_m @ z_pts
                dz_pts = z_pts - z_mean
                if kind == SENSOR_COARSE_SUN_SENSOR:
                    # Moments of the clipped reading; no change far from the limits.
                    z_mean[0], slope, noise = coarse_sun_censoring(
                        z_mean[0],
                        (w_c * dz_pts[:, 0] ** 2).sum(),
                        observed[0],
                        i,
                        sensor_config,
                    )
                    dz_pts *= slope
                    s_r[0, 0] = np.sqrt(noise)
                residual = observed - z_mean
                if on_rail:
                    residual, s_r, keep = square_root_observation(
                        observed, scalars[i], residual, s_r, dz_pts, w_c
                    )
                    if not np.any(keep):
                        continue
                    effective = z_mean + residual
            correction = _correct_srukf(q, w, s_mat, dx_pts, dz_pts, w_c, s_r, residual)
            if correction is None:
                if skipped is not None:
                    skipped[i] += 1.0
                else:
                    report_skipped_update(i)
                continue
            q_next, w_next, s_next, gain, innovation = correction
            if diagnostics is not None:
                if latent_magnetic:
                    post_pred = latent_field(q_next, i, sensor_config, references, bias[i, :3])
                else:
                    post_pred = direction_measurement(q_next, i, sensor_config, references)
                if np.all(np.isfinite(post_pred)):
                    post_res = effective - post_pred
                    if kind == SENSOR_FINE_SUN_SENSOR or kind == SENSOR_FINE_EARTH_SENSOR:
                        post_res = _wrap_angles(post_res)
                else:
                    post_res = np.full(meas_width, np.nan)
                _record_measurement_diagnostics(
                    diagnostics, flags, meas_width, residual, innovation, post_res, gain
                )
                mask_discarded(diagnostics, flags, keep)
            q, w, s_mat = q_next, w_next, s_next

    p_out = s_mat @ s_mat.T
    p_out = 0.5 * (p_out + p_out.T)
    if diagnostics is not None:
        if flags & log_fields.LOG_ATTITUDE_COV:
            diagnostics[log_fields.DIAG_ATTITUDE_COV] = p_out[:3, :3].ravel()
        if flags & log_fields.LOG_RATE_COV:
            diagnostics[log_fields.DIAG_RATE_COV] = p_out[3:, 3:].ravel()
        if flags & log_fields.LOG_NEES and truth_q is not None and truth_w is not None:
            error = np.empty(6)
            error[:3] = quaternion_to_rotation_vector(multiply(truth_q, conjugate(q)))
            error[3:] = truth_w - w
            diagnostics[log_fields.NEES] = attitude_nees(p_out, error)

    return q, w, p_out
