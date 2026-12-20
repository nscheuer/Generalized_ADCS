"""Six-error-state unscented Kalman filter. All hot-loop operations are Numba nopython kernels."""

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

from .base import AttitudeFilter
from .innovation import attitude_nees, innovation_nis, innovation_solve, report_skipped_update
from .direction_updates import (
    coarse_sun_censoring,
    latent_field,
    ungated_latent_measurement as latent_measurement,
    ungated_measurement as direction_measurement,
    fine_pole_weights,
    non_detection_sigma_terms,
)
from .process_model import discrete_noise, propagate
from GenADCS.backends.shared.simulationresult import estimator_log as log_fields
from .saturated_updates import mask_discarded, saturated, sigma_observation, use_latent_field

# Radians. Keep the sigma quaternion vector norm <= 0.95, away from the
# half-turn where the rotation vector changes branch.
_CHART_LIMIT_ANGLE = 2.0 * np.arcsin(0.95)


class AttitudeSequentialUKF(AttitudeFilter):
    """Multiplicative unscented Kalman attitude estimator, one sensor at a time.

    The state is the Hamilton quaternion (scalar first) q_B←I, which maps
    inertial vectors into the body frame, and the body rate. The attitude
    error is a body-frame rotation vector ``delta_theta`` applied by left
    multiplication, ``q = Exp(delta_theta) ⊗ q_hat``; sigma points, residuals
    and the post-update reset all use this convention, as in ``AttitudeMEKF``.

    Uses a 6-dimensional tangent error state ``[delta_theta, delta_omega]``
    with 13 sigma points, continuous white angular-acceleration process noise
    ``acceleration_psd`` (rad^2/s^3), and unscented updates across all attitude
    sensors (gyro, magnetometer, star tracker, coarse/fine sun, fine earth).

    A fine Sun or Earth sensor reading is fused whenever it is finite (the
    sensor saw the target). Sigma points are not tested against the sensor's
    field of view.

    ``fine_sensor_underweighting`` (on by default) underweights such an
    update from a wide prior: it adds to the sensor noise ``R`` the covariance
    of the angle curvature that the sigma points cannot see, computed from the
    prior by ``_second_order_noise``. The added term scales with the fourth
    power of the prior width and has no tuning parameter. It never reaches
    exactly zero, so tracking results change slightly with the switch on
    (with a 1 mrad sensor the term is below 1% of ``R`` for a prior under
    about 0.01 rad).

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
def _ukf_scale(alpha: float, beta: float, kappa: float, dimension: int) -> float:
    if not np.isfinite(alpha) or alpha <= 0.0:
        raise ValueError("alpha must be finite and positive")
    if not np.isfinite(beta):
        raise ValueError("beta must be finite")
    if not np.isfinite(kappa):
        raise ValueError("kappa must be finite")
    scale = alpha * alpha * (dimension + kappa)
    if scale <= 0.0:
        raise ValueError("alpha and kappa must give a positive UKF scale")
    return scale


@njit(cache=True, nogil=True)
def _ukf_weights(
    alpha: float, beta: float, kappa: float, dimension: int = 6
) -> tuple[float, np.ndarray, np.ndarray]:
    scale = _ukf_scale(alpha, beta, kappa, dimension)
    lam = scale - dimension
    gamma = np.sqrt(scale)
    count = 2 * dimension + 1
    w_m = np.full(count, 0.5 / scale)
    w_c = np.full(count, 0.5 / scale)
    w_m[0] = lam / scale
    w_c[0] = lam / scale + (1.0 - alpha * alpha + beta)
    return gamma, w_m, w_c


@njit(cache=True, nogil=True)
def _chart_limited_alpha(alpha: float, kappa: float, factor: np.ndarray) -> float:
    """Return the alpha that keeps every sigma point below the chart limit.

    Shrinks the spread of the whole sigma set instead of clipping single
    points, so the weights from ``_ukf_weights`` still reproduce
    ``factor @ factor.T`` exactly.
    """
    dimension = factor.shape[1]
    largest = 0.0
    for i in range(dimension):
        norm = np.sqrt(factor[0, i] ** 2 + factor[1, i] ** 2 + factor[2, i] ** 2)
        largest = max(largest, norm)
    root = np.sqrt(dimension + kappa)
    spread = alpha * root * largest
    if np.isfinite(spread) and spread > _CHART_LIMIT_ANGLE:
        return _CHART_LIMIT_ANGLE / (root * largest)
    return alpha


@njit(cache=True, nogil=True)
def _cholesky_psd(p: np.ndarray) -> np.ndarray:
    p_sym = 0.5 * (p + p.T)
    n = p_sym.shape[0]
    if not np.all(np.isfinite(p_sym)):
        raise ValueError("UKF covariance must be finite")
    d = np.zeros(n)
    has_positive = False
    for i in range(n):
        if p_sym[i, i] > 0.0:
            d[i] = np.sqrt(p_sym[i, i])
            has_positive = True
    if not has_positive:
        return np.zeros((n, n))
    c_mat = np.eye(n)
    for i in range(n):
        if d[i] > 0.0:
            for j in range(i + 1, n):
                if d[j] > 0.0:
                    val = p_sym[i, j] / (d[i] * d[j])
                    if not np.isfinite(val):
                        raise ValueError("UKF covariance correlation must be finite")
                    c_mat[i, j] = val
                    c_mat[j, i] = val
    # Gershgorin bounds the smallest correlation eigenvalue from below.
    # Leave a wide margin above the 1e-12 repair threshold for roundoff.
    well_conditioned = True
    for i in range(n):
        radius = 0.0
        for j in range(n):
            if i != j:
                radius += abs(c_mat[i, j])
        if radius >= 1.0 - 1.0e-8:
            well_conditioned = False
            break
    try:
        if not well_conditioned:
            vals, vecs = np.linalg.eigh(c_mat)
            if vals[0] <= 1.0e-12:
                for i in range(n):
                    vals[i] = max(vals[i], 0.0)
                reconstructed = (vecs * vals) @ vecs.T + 1.0e-12 * np.eye(n)
                c_mat = 0.5 * (reconstructed + reconstructed.T)
        l_c = np.linalg.cholesky(c_mat)
        for i in range(n):
            for j in range(i + 1):
                l_c[i, j] *= d[i]
        return l_c
    except Exception:  # noqa: BLE001 - Numba allows only Exception; one ValueError
        raise ValueError("UKF covariance factorization failed after correlation repair")


@njit(cache=True, nogil=True)
def _sigma_attitudes(q: np.ndarray, delta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    # A second normalization can move a component by one rounding step.
    # Zero attitude offsets must preserve the central prediction exactly.
    if delta[0] == 0.0 and delta[1] == 0.0 and delta[2] == 0.0:
        return q, q
    dq = rotation_vector_to_quaternion(delta)
    return normalize_quaternion(multiply(dq, q)), normalize_quaternion(multiply(conjugate(dq), q))


@njit(cache=True, nogil=True)
def _sigma_points(
    q: np.ndarray,
    w: np.ndarray,
    p: np.ndarray,
    alpha: float = 1.0,
    beta: float = 2.0,
    kappa: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n = 6
    chol = _cholesky_psd(p)
    gamma, w_m, w_c = _ukf_weights(
        _chart_limited_alpha(alpha, kappa, chol), beta, kappa, n
    )
    q_pts = np.empty((2 * n + 1, 4))
    w_pts = np.empty((2 * n + 1, 3))
    q_pts[0] = normalize_quaternion(q)
    w_pts[0] = w
    for i in range(n):
        offset = gamma * chol[:, i]
        q_pts[1 + i], q_pts[1 + n + i] = _sigma_attitudes(q_pts[0], offset[:3])
        w_pts[1 + i] = w + offset[3:]
        w_pts[1 + n + i] = w - offset[3:]
    return q_pts, w_pts, w_m, w_c


@njit(cache=True, nogil=True)
def _identical_attitudes(q_pts: np.ndarray) -> bool:
    # A zero attitude error must give zero cross-covariance even if other
    # state components vary. A quaternion product can introduce roundoff.
    for i in range(1, q_pts.shape[0]):
        for j in range(4):
            if q_pts[i, j] != q_pts[0, j]:
                return False
    return True


@njit(cache=True, nogil=True)
def _state_deviations(
    q_pts: np.ndarray, w_pts: np.ndarray, q_ref: np.ndarray, w_ref: np.ndarray
) -> np.ndarray:
    count = q_pts.shape[0]
    deviations = np.empty((count, 6))
    fixed_attitude = _identical_attitudes(q_pts)
    q_ref_conj = conjugate(q_ref)
    for k in range(count):
        if fixed_attitude:
            deviations[k, :3] = 0.0
        else:
            deviations[k, :3] = quaternion_to_rotation_vector(
                multiply(q_pts[k], q_ref_conj)
            )
        deviations[k, 3:] = w_pts[k] - w_ref
    return deviations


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
    """Propagate sigma points and add continuous white angular-acceleration noise."""
    if not np.isfinite(dt) or dt < 0.0:
        raise ValueError("dt must be finite and nonnegative")
    if dt == 0.0:
        # No elapsed time. Avoid inventing spread by recombining sigma points.
        _ukf_weights(alpha, beta, kappa)
        if not np.all(np.isfinite(p)):
            raise ValueError("UKF covariance must be finite")
        # Match the float64 arrays returned by the propagated sigma points.
        return normalize_quaternion(q.astype(np.float64)), w.astype(np.float64), p.astype(np.float64)
    q_pts, w_pts, w_m, w_c = _sigma_points(q, w, p, alpha, beta, kappa)
    count = q_pts.shape[0]
    q_prop = np.empty((count, 4))
    w_prop = np.empty((count, 3))
    for k in range(count):
        increment = rotation_vector_to_quaternion(-w_pts[k] * dt)
        q_prop[k] = normalize_quaternion(multiply(increment, q_pts[k]))
        w_prop[k] = w_pts[k]
    q_mean = quaternion_mean(q_prop, w_m)
    w_mean = w_m @ w_prop
    deviations = _state_deviations(q_prop, w_prop, q_mean, w_mean)
    noise = np.zeros((6, 6))
    noise[:3, :3] = acceleration_psd * (dt**3 / 3.0)
    noise[:3, 3:6] = -acceleration_psd * (dt**2 / 2.0)
    noise[3:6, :3] = noise[:3, 3:6]
    noise[3:6, 3:6] = acceleration_psd * dt
    p_pred = (deviations.T * w_c) @ deviations + noise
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
    """Propagate sigma points through the rigid-body process model.

    The additive noise is the Van Loan ``Qd`` of the error-state Jacobian at
    the prior mean plus the held actuator-noise term ``Gamma Q_u Gamma^T``,
    with ``Gamma`` the exact derivative of the prior mean's RK4 step with
    respect to the held commands (``process_model.discrete_noise``).
    """
    if not np.isfinite(dt) or dt < 0.0:
        raise ValueError("dt must be finite and nonnegative")
    if dt == 0.0:
        return predict(q, w, p, acceleration_psd, dt, alpha, beta, kappa)
    q_pts, w_pts, w_m, w_c = _sigma_points(q, w, p, alpha, beta, kappa)
    count = q_pts.shape[0]
    q_prop = np.empty((count, 4))
    w_prop = np.empty((count, 3))
    for k in range(count):
        q_prop[k], w_prop[k] = propagate(q_pts[k], w_pts[k], model, inputs, dt)
    q_mean = quaternion_mean(q_prop, w_m)
    w_mean = w_m @ w_prop
    deviations = _state_deviations(q_prop, w_prop, q_mean, w_mean)
    noise = discrete_noise(q, w, acceleration_psd, model, inputs, dt)
    p_pred = (deviations.T * w_c) @ deviations + noise
    return q_mean, w_mean, 0.5 * (p_pred + p_pred.T)


@njit(cache=True, nogil=True)
def _correct_unscented(
    q: np.ndarray,
    w: np.ndarray,
    p: np.ndarray,
    dx_pts: np.ndarray,
    dz_pts: np.ndarray,
    w_c: np.ndarray,
    r: np.ndarray,
    residual: np.ndarray,
    gyro_mount: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    p_zz = (dz_pts.T * w_c) @ dz_pts + r
    p_zz = 0.5 * (p_zz + p_zz.T)
    p_xz = (dx_pts.T * w_c) @ dz_pts
    solved, ok = innovation_solve(p_zz, p_xz.T.copy())
    if not ok:
        raise ValueError("innovation covariance is singular")
    gain = solved.T
    delta = gain @ residual
    q_next = normalize_quaternion(
        multiply(rotation_vector_to_quaternion(delta[:3]), q)
    )
    w_next = w + delta[3:]
    if gyro_mount is not None:
        # Joseph form for H = [0, mount]. Avoid subtracting nearly equal
        # covariances when gyro noise is small compared to rate uncertainty.
        a = np.eye(6)
        a[:, 3:] -= gain @ gyro_mount
        p_raw = a @ p @ a.T + gain @ r @ gain.T
    else:
        p_raw = p - gain @ p_zz @ gain.T
    # Exact reset: with q_true = Exp(e) q_hat and the estimate moved by
    # Exp(delta), the error about the new estimate is J_l(delta) (e - delta)
    # to first order in (e - delta), for any size of delta.
    reset = np.eye(6)
    reset[:3, :3] = so3_left_jacobian(delta[:3])
    p_next = reset @ p_raw @ reset.T
    return q_next, w_next, 0.5 * (p_next + p_next.T), gain, p_zz, delta


@njit(cache=True, nogil=True)
def _sensor_noise_matrix(
    kind: int, width: int, chol_i: np.ndarray, scalars_i: np.ndarray
) -> np.ndarray:
    r = np.zeros((width, width))
    if kind == SENSOR_COARSE_SUN_SENSOR:
        r[0, 0] = scalars_i[2] ** 2
        return r
    for a in range(width):
        for b in range(width):
            for k in range(width):
                r[a, b] += chol_i[a, k] * chol_i[b, k]
    return r


@njit(cache=True, nogil=True)
def _wrap_angles(values: np.ndarray) -> np.ndarray:
    return (values + np.pi) % (2.0 * np.pi) - np.pi


@njit(cache=True, nogil=True)
def _circular_mean(angles: np.ndarray, weights: np.ndarray, poles: np.ndarray) -> np.ndarray:
    """Local circular prediction for each fine Sun or Earth sensor angle.

    Work relative to the centre so identical predictions stay exact. A
    signed sum can point backwards even on the boresight. Limit the local
    shift by the forward projection of the sum and by each opposing pair's
    distance from a right angle. ``poles`` holds each point's weight away
    from a projection pole: a point at a pole takes the centre's angle.
    See the estimator guide for the bounds and limitations.
    """
    mean = np.empty(angles.shape[1])
    for j in range(angles.shape[1]):
        first = angles[0, j]
        relative = angles[:, j] - first
        rho = poles[:, j]
        sine = weights @ (rho * np.sin(relative))
        projections = rho * np.cos(relative) + (1.0 - rho)
        cosine = weights @ projections
        if cosine > 1e-12:
            shift = np.arctan2(sine, cosine)
            # Each opposing pair contributes its two absolute projections.
            n = len(weights) // 2
            bound = min(1.0, cosine)
            for i in range(1, n + 1):
                bound = min(bound, abs(projections[i]) + abs(projections[n + i]))
            value = first + min(bound, max(-bound, shift))
            if value > np.pi:
                value -= 2.0 * np.pi
            elif value < -np.pi:
                value += 2.0 * np.pi
            mean[j] = value
        else:
            mean[j] = first
    return mean


@njit(cache=True, nogil=True)
def _fine_deviations(
    z_pts: np.ndarray,
    w_m: np.ndarray,
    observed: np.ndarray,
    q_pts: np.ndarray,
    i: int,
    sensor_config: tuple[np.ndarray, ...],
    references: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Average the two possible deviations near the antipode of the prediction.

    Their squared lengths differ by 4*pi*gap. Blend only when that difference
    is below the off-centre second moment. Off-centre weights are positive
    and identical for the mean and covariance. The central point stays within
    a radian of the mean by construction.

    An angle is undefined at a projection pole. With weight ``rho`` from
    ``fine_pole_weights`` a sigma point's angle is its own with probability
    ``rho`` and the central point's otherwise: the mean, deviation and
    variance below are those of that mixture. See the estimator guide.
    """
    count = len(w_m)
    poles = np.ones((count, 2))
    for k in range(1, count):
        poles[k] = fine_pole_weights(q_pts[k], i, sensor_config, references)
    mean = _circular_mean(z_pts, w_m, poles)
    dz = _wrap_angles(z_pts - mean)
    extra = np.zeros((2, 2))
    for a in range(2):
        centre = dz[0, a]
        spread = 0.0
        for k in range(1, count):
            rho = poles[k, a]
            spread += w_m[k] * (rho * dz[k, a] ** 2 + (1.0 - rho) * centre**2)
        width = min(0.5 * np.pi, spread / (4.0 * np.pi))
        for k in range(1, count):
            angle = dz[k, a]
            gap = np.pi - abs(angle)
            variance = 0.0
            if gap < width:
                x = gap / width
                sign_mean = 0.5 * x * (3.0 - x * x)
                angle = np.copysign(np.pi * sign_mean - gap, angle)
                variance = np.pi**2 * (1.0 - sign_mean**2)
            rho = poles[k, a]
            if rho < 1.0:
                variance = rho * variance + rho * (1.0 - rho) * (angle - centre) ** 2
                angle = rho * angle + (1.0 - rho) * centre
            dz[k, a] = angle
            extra[a, a] += w_m[k] * variance
    return dz, _wrap_angles(observed - mean), extra


@njit(cache=True, nogil=True)
def _second_order_noise(
    q: np.ndarray,
    i: int,
    sensor_config: tuple[np.ndarray, ...],
    references: np.ndarray,
    dx_pts: np.ndarray,
    w_m: np.ndarray,
    z_center: np.ndarray,
) -> np.ndarray:
    """Covariance of the fine-sensor angle curvature the sigma points miss.

    Measurement underweighting by the second-order term (Zanetti, DeMars and
    Bishop, "Underweighting Nonlinear Measurements", JGCD 33(5), 2010): to
    second order in the attitude error ``e`` the angles are
    ``h + H e + (1/2) e^T H_a e``, and for a Gaussian prior ``P = C C^T`` the
    last term has covariance ``B_ab = (1/2) tr(H_a P H_b P)
    = (1/2) sum_ij M_a,ij M_b,ij`` with ``M_a = C^T H_a C``.

    The unscented transform already holds part of it. The sigma points
    ``+-gamma c_i`` move along one column of ``C`` at a time, so the
    second-order part of their spread ``P_zz`` is
    ``(gamma^2 / 4) sum_i M_a,ii M_b,ii + ((beta - alpha^2) / 4) t_a t_b``
    with ``t_a = tr(M_a)``: the ``i = j`` terms and a trace term, and none of
    the ``i != j`` terms. Only those are added here:
    ``sum_{i<j} M_a,ij M_b,ij``, positive semidefinite by construction.

    With the defaults (``gamma^2 = 6``, ``beta - alpha^2 = 1``) the sigma
    points hold ``1.5 sum_i M_ii^2 + 0.25 t^2`` where a Gaussian prior gives
    ``0.5 sum_i M_ii^2``, so the total is conservative (above the Gaussian
    value). For a small ``alpha``, which includes a wide prior whose spread
    the chart limit shrinks, the ``i = j`` weight goes to zero and only the
    trace term ``(beta / 4) t_a t_b`` is left: covering the ``i = j`` terms
    then relies on ``beta = 2``.

    ``gamma^2 M_ij`` is the four-point second difference of the angles at
    ``(+-gamma c_i +- gamma c_j) / 2``, half-way between sigma points, so the
    angle model is used as it is and no Hessian is coded. The sigma offsets
    ``gamma c_i`` are the attitude rows of ``dx_pts`` and ``gamma^2`` is
    ``0.5 / w_m[1]``. The term scales with the fourth power of the prior width
    and never reaches exactly zero: for a 1 mrad sensor it is about as large
    as ``R`` at a 0.05 rad prior and below 1% of ``R`` under about 0.01 rad
    (a few percent for a target near the edge of the field of view).
    """
    n = (dx_pts.shape[0] - 1) // 2
    width = z_center.size
    extra = np.zeros((width, width))
    for a in range(n):
        u = dx_pts[1 + a, :3]
        if u[0] == 0.0 and u[1] == 0.0 and u[2] == 0.0:
            continue
        for b in range(a + 1, n):
            v = dx_pts[1 + b, :3]
            if v[0] == 0.0 and v[1] == 0.0 and v[2] == 0.0:
                continue
            diff = np.zeros(width)
            for corner in range(4):
                su = 0.5 if corner < 2 else -0.5
                sv = 0.5 if corner % 2 == 0 else -0.5
                dq = rotation_vector_to_quaternion(su * u + sv * v)
                z = direction_measurement(
                    normalize_quaternion(multiply(dq, q)), i, sensor_config, references
                )
                diff += (4.0 * su * sv) * _wrap_angles(z - z_center)
            diff *= 2.0 * w_m[1]
            extra += np.outer(diff, diff)
    return extra


@njit(cache=True, nogil=True)
def _record_measurement_diagnostics(
    diagnostics: np.ndarray,
    flags: int,
    width: int,
    residual: np.ndarray,
    innovation: np.ndarray,
    post_residual: np.ndarray,
    gain: np.ndarray,
) -> None:
    if flags & log_fields.LOG_INNOVATION:
        diagnostics[log_fields.INNOVATION] = np.nan
        diagnostics[log_fields.INNOVATION.start : log_fields.INNOVATION.start + width] = residual
    if flags & log_fields.LOG_INNOVATION_COV:
        block = np.full((3, 3), np.nan)
        block[:width, :width] = innovation
        diagnostics[log_fields.INNOVATION_COV] = block.ravel()
    if flags & log_fields.LOG_NIS:
        diagnostics[log_fields.NIS] = innovation_nis(innovation, residual)
    if flags & log_fields.LOG_RESIDUAL:
        diagnostics[log_fields.RESIDUAL] = np.nan
        diagnostics[log_fields.RESIDUAL.start : log_fields.RESIDUAL.start + width] = post_residual
    if flags & log_fields.LOG_GAIN:
        block = np.full((6, 3), np.nan)
        block[:, :width] = gain
        diagnostics[log_fields.GAIN] = block.ravel()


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
    """Predict and consume all valid attitude sensor readings at one sensor tick.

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
    if model is not None and model[0][0] == 1:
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
                q_pts, w_pts, w_m, w_c = _sigma_points(q, w, p, alpha, beta, kappa)
                dz_pts, shift, spread = non_detection_sigma_terms(
                    q_pts, w_m, w_c, i, sensor_config, references, sun_lit
                )
                if shift != 0.0 or spread != 0.0:
                    dx_pts = _state_deviations(q_pts, w_pts, q, w)
                    p_xz = (dx_pts.T * w_c) @ dz_pts
                    delta = p_xz * shift
                    reset = np.eye(6)
                    reset[:3, :3] = so3_left_jacobian(delta[:3])
                    p = reset @ (p + spread * np.outer(p_xz, p_xz)) @ reset.T
                    p = 0.5 * (p + p.T)
                    q = normalize_quaternion(
                        multiply(rotation_vector_to_quaternion(delta[:3]), q)
                    )
                    w = w + delta[3:]
            continue

        q_pts, w_pts, w_m, w_c = _sigma_points(q, w, p, alpha, beta, kappa)
        count = q_pts.shape[0]
        dx_pts = _state_deviations(q_pts, w_pts, q, w)
        meas_width = SENSOR_RESIDUAL_WIDTHS[kind]
        r = _sensor_noise_matrix(kind, meas_width, chol[i], scalars[i])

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
                residual, r, keep = sigma_observation(
                    observed, scalars[i], residual, r, dz_pts, w_c, mount
                )
                if not np.any(keep):
                    continue
                effective = z_mean + residual
            try:
                q_next, w_next, p_next, gain, innovation, _ = _correct_unscented(
                    q, w, p, dx_pts, dz_pts, w_c, r, residual, mount
                )
            except Exception:  # noqa: BLE001 - Numba allows only Exception; skip the reading
                if skipped is not None:
                    skipped[i] += 1.0
                else:
                    report_skipped_update(i)
                continue
            if diagnostics is not None:
                post_res = effective - (mount @ w_next + bias[i, :3])
                _record_measurement_diagnostics(
                    diagnostics, flags, 3, residual, innovation, post_res, gain
                )
                mask_discarded(diagnostics, flags, keep)
            q, w, p = q_next, w_next, p_next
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
            try:
                q_next, w_next, p_next, gain, innovation, _ = _correct_unscented(
                    q, w, p, dx_pts, dz_pts, w_c, r, residual
                )
            except Exception:  # noqa: BLE001 - Numba allows only Exception; skip the reading
                if skipped is not None:
                    skipped[i] += 1.0
                else:
                    report_skipped_update(i)
                continue
            if diagnostics is not None:
                post_pred = normalize_quaternion(multiply(mount_q, q_next))
                post_res = quaternion_to_rotation_vector(
                    multiply(normalize_quaternion(observed), conjugate(post_pred))
                )
                _record_measurement_diagnostics(
                    diagnostics, flags, 3, residual, innovation, post_res, gain
                )
            q, w, p = q_next, w_next, p_next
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
                r += extra
                if fine_sensor_underweighting:
                    extra = _second_order_noise(
                        q, i, sensor_config, references, dx_pts, w_m, z_pts[0]
                    )
                    if not np.all(np.isfinite(extra)):
                        continue
                    r = r + extra
            else:
                z_mean = w_m @ z_pts
                dz_pts = z_pts - z_mean
                if kind == SENSOR_COARSE_SUN_SENSOR:
                    # Moments of the clipped reading; no change far from the limits.
                    z_mean[0], slope, r[0, 0] = coarse_sun_censoring(
                        z_mean[0],
                        (w_c * dz_pts[:, 0] ** 2).sum(),
                        observed[0],
                        i,
                        sensor_config,
                    )
                    dz_pts *= slope
                residual = observed - z_mean
                if on_rail:
                    residual, r, keep = sigma_observation(
                        observed, scalars[i], residual, r, dz_pts, w_c
                    )
                    if not np.any(keep):
                        continue
                    effective = z_mean + residual
            try:
                q_next, w_next, p_next, gain, innovation, _ = _correct_unscented(
                    q, w, p, dx_pts, dz_pts, w_c, r, residual
                )
            except Exception:  # noqa: BLE001 - Numba allows only Exception; skip the reading
                if skipped is not None:
                    skipped[i] += 1.0
                else:
                    report_skipped_update(i)
                continue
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
