"""Augmented square-root unscented Kalman filter with optional sensor bias, inertia, dipole, and torque estimation."""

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

from .attitude_sequential_srukf import _cholupdate, _noise_sqrt_plus, _sensor_noise_sqrt
from .attitude_sequential_srukf import srukf_gain
from .attitude_sequential_ukf import (
    _cholesky_psd,
    _fine_deviations,
    _record_measurement_diagnostics,
    _second_order_noise,  # pyright: ignore[reportPrivateUsage] -- shared with the sequential filters.
    _ukf_scale,
)
from . import augmented_process
from .augmented_attitude_mekf import (
    _check_augmented_layout,
    _check_bias_map,
    clamp_inertia_augmented,
)
from .augmented_attitude_ukf import (
    _AugmentedUKFBase,
    _augmented_post_residual,
    _build_process_noise_augmented,
    _propagate_sigma_points_augmented,
    _sigma_points_from_factor_augmented,
    _state_deviations_augmented,
    _ungated_direction_measurement,
)
from .innovation import report_skipped_update, whiten_in_place
from GenADCS.backends.shared.simulationresult import estimator_log as log_fields
from .saturated_updates import mask_discarded, saturated, square_root_observation, use_latent_field


class AugmentedAttitudeSRUKF(_AugmentedUKFBase):
    """Square-root unscented Kalman filter with optional augmented parameter blocks.

    Propagates and updates the lower-triangular Cholesky factor ``S``
    (``P = S @ S.T``) via QR decompositions and rank-1 Cholesky updates/downdates.
    The augmented state layout is that of ``AugmentedAttitudeUKF``.

    The constructor takes the same arguments as ``AugmentedAttitudeMEKF``
    (see its Args), plus the sigma-point parameters below.

    As in ``AugmentedAttitudeUKF``, a fine Sun or Earth sensor reading is
    fused whenever it is finite; sigma points are not tested against the
    sensor's field of view, and ``fine_sensor_underweighting`` (on by
    default) adds the second-order covariance of the angles to the noise.

    Args:
        alpha: Spread of the sigma points in the scaled unscented
            transform; must be positive. Default 1.0.
        beta: Prior-distribution parameter of the scaled unscented transform
            (2 is optimal for a Gaussian prior). Default 2.0.
        kappa: Secondary scaling parameter of the scaled unscented transform.
            Default ``None``, which means ``3 - n`` with ``n`` the size of
            the error state (6 plus the augmented blocks). With alpha 1,
            the nominal spread of ``sqrt(3)`` matches the Gaussian fourth
            moment along each standardized axis (Julier and Uhlmann, 2004).
            If a rotation would exceed ``2 * asin(0.95)``, the filter reduces
            the spread of the whole set and recomputes its weights.
            ``alpha**2 * (n + kappa)`` must be positive. For
            ``n > 9`` the default makes the centre covariance weight
            negative; the square-root filter then applies the centre point
            as a Cholesky downdate.
        fine_sensor_underweighting: Add the second-order covariance to the
            noise of fine Sun/Earth updates, as in ``AugmentedAttitudeUKF``.
            Default True.
    """


@njit(cache=True, nogil=True)
def predict_sqrt_augmented(
    q: np.ndarray,
    w: np.ndarray,
    aug_state: np.ndarray,
    s_mat: np.ndarray,
    acceleration_psd: np.ndarray,
    aug_psd: np.ndarray,
    aug_meta: np.ndarray,
    nominal_inertia: np.ndarray,
    applied_torque: np.ndarray,
    wheel_momentum: np.ndarray,
    mag_field_i: np.ndarray,
    dt: float,
    alpha: float,
    beta: float,
    kappa: float,
    dynamics: tuple[tuple[np.ndarray, ...], tuple[np.ndarray, ...]] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if not np.isfinite(dt) or dt < 0.0:
        raise ValueError("dt must be finite and nonnegative")
    if dt == 0.0:
        normalize_quaternion(q)  # reject a zero quaternion, as dt > 0 does
        _ukf_scale(alpha, beta, kappa, s_mat.shape[0])
        return q.copy(), w.copy(), aug_state.copy(), s_mat.copy()
    n_total = s_mat.shape[0]
    q_pts, w_pts, aug_pts, w_m, w_c = _sigma_points_from_factor_augmented(
        q, w, aug_state, s_mat, alpha, beta, kappa
    )
    count = q_pts.shape[0]
    q_mean, w_mean, aug_mean, deviations = _propagate_sigma_points_augmented(
        q_pts,
        w_pts,
        aug_pts,
        w_m,
        aug_meta,
        nominal_inertia,
        applied_torque,
        wheel_momentum,
        mag_field_i,
        dt,
        dynamics,
    )
    if dynamics is None:
        noise = _build_process_noise_augmented(acceleration_psd, aug_psd, dt)
    else:
        noise = augmented_process.process_noise(
            q, w, aug_state, aug_meta, acceleration_psd, aug_psd, dynamics[0], dynamics[1], dt
        )

    has_noise = dt > 0.0 and np.max(np.abs(noise)) > 0.0
    rows = (count - 1) + (n_total if has_noise else 0)
    compound = np.empty((rows, n_total))
    for k in range(1, count):
        compound[k - 1] = np.sqrt(w_c[k]) * deviations[k]
    if has_noise:
        s_q = _cholesky_psd(noise)
        compound[count - 1 :] = s_q.T
    _, r_qr = np.linalg.qr(compound)
    s_pred = r_qr.T
    for i in range(n_total):
        if s_pred[i, i] < 0.0:
            s_pred[:, i] = -s_pred[:, i]

    sign0 = 1.0 if w_c[0] >= 0.0 else -1.0
    s_pred = _cholupdate(s_pred, np.sqrt(abs(w_c[0])) * deviations[0], sign0)
    return q_mean, w_mean, aug_mean, s_pred


@njit(cache=True, nogil=True)
def predict_augmented_srukf(
    q: np.ndarray,
    w: np.ndarray,
    aug_state: np.ndarray,
    p: np.ndarray,
    acceleration_psd: np.ndarray,
    aug_psd: np.ndarray,
    aug_meta: np.ndarray,
    nominal_inertia: np.ndarray,
    applied_torque: np.ndarray,
    wheel_momentum: np.ndarray,
    mag_field_i: np.ndarray,
    dt: float,
    alpha: float = 1.0,
    beta: float = 2.0,
    kappa: float | None = None,
    dynamics=None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Propagate augmented sigma points in square-root form and return covariance P = S @ S.T."""
    _check_augmented_layout(aug_state, p, aug_psd, aug_meta)
    if kappa is None:
        kappa_n = 3.0 - p.shape[0]
    else:
        kappa_n = kappa
    s_in = _cholesky_psd(p)
    q_mean, w_mean, aug_mean, s_pred = predict_sqrt_augmented(
        q,
        w,
        aug_state,
        s_in,
        acceleration_psd,
        aug_psd,
        aug_meta,
        nominal_inertia,
        applied_torque,
        wheel_momentum,
        mag_field_i,
        dt,
        alpha,
        beta,
        kappa_n,
        dynamics,
    )
    p_pred = s_pred @ s_pred.T
    return q_mean, w_mean, aug_mean, 0.5 * (p_pred + p_pred.T)


@njit(cache=True, nogil=True)
def _correct_srukf_augmented(
    q: np.ndarray,
    w: np.ndarray,
    aug_state: np.ndarray,
    s_mat: np.ndarray,
    dx_pts: np.ndarray,
    dz_pts: np.ndarray,
    w_c: np.ndarray,
    s_r: np.ndarray,
    residual: np.ndarray,
    aug_meta: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    m = dz_pts.shape[1]
    n_total = s_mat.shape[0]
    solution = srukf_gain(dx_pts, dz_pts, w_c, s_r)
    if solution is None:
        return None
    s_z, gain = solution
    delta = gain @ residual

    q_next = normalize_quaternion(multiply(rotation_vector_to_quaternion(delta[:3]), q))
    w_next = w + delta[3:6]
    aug_next = aug_state + delta[6:]
    clamp_inertia_augmented(aug_next, aug_meta)

    u_mat = gain @ s_z
    s_raw = s_mat.copy()
    for j in range(m):
        s_raw = _cholupdate(s_raw, u_mat[:, j], -1.0)

    # Exact reset: with q_true = Exp(e) q_hat and the estimate moved by
    # Exp(delta), the error about the new estimate is J_l(delta) (e - delta)
    # to first order in (e - delta), for any size of delta.
    reset = np.eye(n_total)
    reset[:3, :3] = so3_left_jacobian(delta[:3])
    _, r_post = np.linalg.qr((reset @ s_raw).T)
    s_next = r_post.T
    for i in range(n_total):
        if s_next[i, i] < 0.0:
            s_next[:, i] = -s_next[:, i]

    return q_next, w_next, aug_next, s_next, s_z, gain


@njit(cache=True, nogil=True)
def step_augmented_srukf(
    q: np.ndarray,
    w: np.ndarray,
    aug_state: np.ndarray,
    p: np.ndarray,
    acceleration_psd: np.ndarray,
    aug_psd: np.ndarray,
    aug_meta: np.ndarray,
    sensor_bias_map: np.ndarray,
    nominal_inertia: np.ndarray,
    applied_torque: np.ndarray,
    wheel_momentum: np.ndarray,
    dt: float,
    readings: np.ndarray,
    sensor_config: tuple[np.ndarray, ...],
    references: np.ndarray | None = None,
    alpha: float = 1.0,
    beta: float = 2.0,
    kappa: float | None = None,
    fine_sensor_underweighting: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Predict and consume valid attitude sensor readings in square-root form for AugmentedAttitudeSRUKF.

    Active rows in ``sensor_bias_map`` must describe disjoint bias states.
    ``fine_sensor_underweighting`` is the estimator option of that name.
    """
    _check_augmented_layout(aug_state, p, aug_psd, aug_meta)
    sensor_bias_map = _check_bias_map(sensor_bias_map, sensor_config[0], aug_meta[0])
    return _step_augmented_srukf(
        q,
        w,
        aug_state,
        p,
        acceleration_psd,
        aug_psd,
        aug_meta,
        sensor_bias_map,
        nominal_inertia,
        applied_torque,
        wheel_momentum,
        dt,
        readings,
        sensor_config,
        references,
        alpha,
        beta,
        kappa,
        fine_sensor_underweighting,
        0,
        None,
        None,
    )


@njit(cache=True, nogil=True)
def load_srukf_factor(p: np.ndarray, live: np.ndarray | None) -> np.ndarray:
    """Consume a private factor once. An empty or invalidated slot needs repair checks."""
    if live is None or live.size < p.size or live[0] == 0.0:
        return _cholesky_psd(p)
    lower = live[: p.size].copy().reshape(p.shape)
    live[0] = 0.0
    return lower


@njit(cache=True, nogil=True)
def store_srukf_factor(lower: np.ndarray, live: np.ndarray | None) -> np.ndarray:
    """Keep the square root across simulation ticks if no eigenvalue repair is needed."""
    p = lower @ lower.T
    p = 0.5 * (p + p.T)
    if live is not None and live.size >= p.size:
        live[0] = 0.0
        # Bound the absolute row sums of inv(L) D by forward substitution,
        # where D contains the marginal standard deviations. The squared
        # norm bounds the largest eigenvalue of the inverse correlation.
        bound = np.empty(p.shape[0])
        total = 0.0
        for i in range(p.shape[0]):
            if not (lower[i, i] > 0.0 and p[i, i] > 0.0):
                return p
            row = np.sqrt(p[i, i])
            for j in range(i):
                row += abs(lower[i, j]) * bound[j]
            bound[i] = row / lower[i, i]
            total += bound[i] * bound[i]
            if not total < 1.0e8:
                return p
        live[: p.size] = lower.ravel()
    return p


@njit(cache=True, nogil=True)
def _step_augmented_srukf(
    q: np.ndarray,
    w: np.ndarray,
    aug_state: np.ndarray,
    p: np.ndarray,
    acceleration_psd: np.ndarray,
    aug_psd: np.ndarray,
    aug_meta: np.ndarray,
    sensor_bias_map: np.ndarray,
    nominal_inertia: np.ndarray,
    applied_torque: np.ndarray,
    wheel_momentum: np.ndarray,
    dt: float,
    readings: np.ndarray,
    sensor_config: tuple[np.ndarray, ...],
    references: np.ndarray | None,
    alpha: float,
    beta: float,
    kappa: float | None,
    underweighting: bool,
    flags: int,
    diagnostics: np.ndarray | None,
    skipped: np.ndarray | None,
    live_factor: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if kappa is None:
        kappa_n = 3.0 - p.shape[0]
    else:
        kappa_n = kappa
    mag_field_i = references[0] if references is not None else np.full(3, np.nan)
    s_mat = load_srukf_factor(p, live_factor)
    q, w, aug_state, s_mat = predict_sqrt_augmented(
        q,
        w,
        aug_state,
        s_mat,
        acceleration_psd,
        aug_psd,
        aug_meta,
        nominal_inertia,
        applied_torque,
        wheel_momentum,
        mag_field_i,
        dt,
        alpha,
        beta,
        kappa_n,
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
            continue

        q_pts, w_pts, aug_pts, w_m, w_c = _sigma_points_from_factor_augmented(
            q, w, aug_state, s_mat, alpha, beta, kappa_n
        )
        count = q_pts.shape[0]
        dx_pts = _state_deviations_augmented(
            q_pts, w_pts, aug_pts, q, w, aug_state
        )
        meas_width = SENSOR_RESIDUAL_WIDTHS[kind]
        s_r = _sensor_noise_sqrt(kind, meas_width, chol[i], scalars[i])

        on_rail = saturated(kind, observed, scalars[i])
        latent_magnetic = use_latent_field(kind, scalars[i])
        if kind == SENSOR_GYROSCOPE:
            mount_q = normalize_quaternion(multiply(misalignment[i], orientation[i]))
            mount = quaternion_to_dcm(mount_q)
            b_off = sensor_bias_map[i, 0]
            z_pts = np.empty((count, 3))
            for k in range(count):
                b_k = aug_pts[k, b_off : b_off + 3] if b_off >= 0 else bias[i, :3]
                z_pts[k] = mount @ w_pts[k] + b_k
            z_mean = w_m @ z_pts
            dz_pts = z_pts - z_mean
            residual = observed - z_mean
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
        else:
            # Keep this guard in the direction branch so Numba can discard
            # reference indexing when the caller omits the reference vectors.
            if references is None:
                continue
            b_off = sensor_bias_map[i, 0]
            use_override = b_off >= 0
            z_pts = np.empty((count, meas_width))
            all_finite = True
            for k in range(count):
                b_k = (
                    aug_pts[k, b_off : b_off + meas_width]
                    if use_override
                    else np.zeros(meas_width)
                )
                # No field-of-view test on sigma points: the finite reading is the gate.
                z_k = _ungated_direction_measurement(
                    q_pts[k], i, sensor_config, references, b_k, use_override, latent_magnetic
                )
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
            if kind == SENSOR_FINE_SUN_SENSOR or kind == SENSOR_FINE_EARTH_SENSOR:
                dz_pts, residual, extra = _fine_deviations(
                    z_pts, w_m, observed, q_pts, i, sensor_config, references
                )
                if underweighting:
                    # A fine-sensor bias adds to the angles: only the
                    # attitude rows of the sigma points bend them.
                    centre = _ungated_direction_measurement(
                        q, i, sensor_config, references, np.zeros(meas_width), False
                    )
                    extra += _second_order_noise(
                        q, i, sensor_config, references, dx_pts, w_m, centre
                    )
                    if not np.all(np.isfinite(extra)):
                        if skipped is not None:
                            skipped[i] += 1.0
                        else:
                            report_skipped_update(i)
                        continue
                if extra[0, 0] > 0.0 or extra[1, 1] > 0.0:
                    s_r = _noise_sqrt_plus(s_r, extra)
            else:
                z_mean = w_m @ z_pts
                dz_pts = z_pts - z_mean
                residual = observed - z_mean

        keep = None
        effective = observed
        if on_rail:
            raw_residual = residual
            residual, s_r, keep = square_root_observation(
                observed, scalars[i], residual, s_r, dz_pts, w_c
            )
            if not np.any(keep):
                continue
            effective = observed + (residual - raw_residual)
        correction = _correct_srukf_augmented(
            q, w, aug_state, s_mat, dx_pts, dz_pts, w_c, s_r, residual, aug_meta
        )
        if correction is None:
            if skipped is not None:
                skipped[i] += 1.0
            else:
                report_skipped_update(i)
            continue
        q, w, aug_state, s_mat, s_z, gain = correction
        if diagnostics is not None and flags & log_fields.MEASUREMENT_MASK:
            post = residual
            if flags & log_fields.LOG_RESIDUAL:
                post = _augmented_post_residual(
                    q,
                    w,
                    aug_state,
                    i,
                    effective,
                    sensor_config,
                    sensor_bias_map,
                    references,
                    latent_magnetic,
                )
            if flags & log_fields.LOG_NIS:
                # The accepted lower factor already passed the scaled pivot test.
                whitened = residual.copy()
                whiten_in_place(s_z, whitened)
                diagnostics[log_fields.NIS] = np.dot(whitened, whitened)
            innovation = s_z @ s_z.T if flags & log_fields.LOG_INNOVATION_COV else s_z
            _record_measurement_diagnostics(
                diagnostics,
                flags & ~log_fields.LOG_NIS,
                meas_width,
                residual,
                innovation,
                post,
                gain[:6],
            )
            mask_discarded(diagnostics, flags, keep)

    return q, w, aug_state, store_srukf_factor(s_mat, live_factor)
