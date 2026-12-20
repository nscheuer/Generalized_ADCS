"""Augmented unscented Kalman filter with optional sensor bias, inertia, dipole, and torque estimation."""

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

from GenADCS.backends.shared.sensor_records import sensor_bias_width

from ...sensors.kernels import fine_direction_measurement
from .attitude_sequential_ukf import (
    _chart_limited_alpha,
    _cholesky_psd,
    _fine_deviations,
    _identical_attitudes,
    _record_measurement_diagnostics,
    _second_order_noise,  # pyright: ignore[reportPrivateUsage] -- shared with the sequential filters.
    _sensor_noise_matrix,
    _sigma_attitudes,
    _ukf_scale,
    _ukf_weights,
    _wrap_angles,
)
from . import augmented_process
from .augmented_attitude_mekf import (
    _check_augmented_layout,
    _check_bias_map,
    clamp_inertia_augmented,
    _direction_measurement,
    prediction_inertia,
    _rk4_propagate_state,
    _to_inertia_vec6,
    _to_psd_vector,
)
from .base import AttitudeFilter
from .direction_updates import latent_field
from .innovation import innovation_solve, report_skipped_update
from GenADCS.backends.shared.simulationresult import estimator_log as log_fields
from .saturated_updates import mask_discarded, saturated, sigma_observation, use_latent_field


class _AugmentedUKFBase(AttitudeFilter):
    """Shared configuration and validation for augmented UKF and SRUKF estimators.

    The state layout and the meaning of each argument match
    ``AugmentedAttitudeMEKF``; ``alpha``, ``beta`` and ``kappa`` set the
    sigma points.

    Args:
        quaternion: Initial attitude estimate, a Hamilton quaternion (scalar
            first) that maps inertial vectors into the body frame, q_B←I.
            It is normalized on input.
        rate: Initial body angular rate estimate [rad/s], body frame.
        covariance: Initial ``N x N`` error covariance. The first six rows and
            columns are the body-frame attitude error [rad^2] and the rate
            error [(rad/s)^2]; the augmented blocks follow in the order listed
            above, each in the squared units of its state. At simulation time
            ``N`` must equal 6 plus the size of every enabled block.
        acceleration_psd: Spectral density of the white angular acceleration
            that drives the rate between samples [rad^2/s^3]. A scalar or a
            symmetric 3x3 matrix; a scalar ``s`` means ``s * I``.
        sensor_bias_psd: Random-walk spectral density of the sensor-bias
            states, in (bias unit)^2/s, where each bias has the unit of its
            sensor's reading (for example rad/s for a gyroscope). A scalar,
            a vector with one entry per bias state, or a matrix whose diagonal
            is used. Default 0.
        initial_sensor_bias: Initial bias estimates for every sensor built
            with ``estimate_bias=True``, in the order of the subsystem's
            sensor list: 3 values for a gyroscope or magnetometer, 1 for a
            coarse Sun sensor, 2 for a fine Sun or Earth sensor. Default:
            zeros.
        estimate_inertia: Add the six inertia parameters
            ``[Jxx, Jyy, Jzz, Jxy, Jxz, Jyz]`` to the state. Default False.
        initial_inertia: Initial inertia estimate [kg m^2], a symmetric 3x3
            matrix or the 6-vector above. Required when
            ``estimate_inertia=True`` (a ``ValueError`` is raised otherwise).
        inertia_psd: Random-walk spectral density of the inertia parameters
            [(kg m^2)^2/s]: a scalar, a 6-vector, or a 6x6 matrix whose
            diagonal is used. Default 0.
        estimate_residual_dipole: Add a body-frame residual magnetic dipole to
            the state. Default False.
        initial_residual_dipole: Initial dipole estimate [A m^2], body frame.
            Default: zeros.
        residual_dipole_psd: Random-walk spectral density of the dipole
            [(A m^2)^2/s]: a scalar, a 3-vector, or a 3x3 matrix whose
            diagonal is used. Default 0.
        estimate_external_torque: Add a body-frame external disturbance torque
            to the state. Default False.
        initial_external_torque: Initial torque estimate [N m], body frame.
            Default: zeros.
        external_torque_psd: Random-walk spectral density of the torque
            [(N m)^2/s]: a scalar, a 3-vector, or a 3x3 matrix whose diagonal
            is used. Default 0.
        propagation, inertia, disturbance_torques, control_noise: Simulation
            process model as in ``AttitudeEstimator``. The default is
            ``"dynamics"``. Use ``"constant_rate"`` for the previous bias-only
            prediction. Estimating inertia, dipole or torque requires dynamics.
            Estimated inertia and dipole replace their fixed model values.
            Estimated external torque adds to the specified disturbances.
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
        fine_sensor_underweighting: Add to the noise of a fine Sun or Earth
            update the covariance of the angle curvature that the sigma
            points cannot see, as in ``AttitudeSequentialUKF``. It is
            computed from the attitude rows of the sigma points and has no
            tuning parameter. Default True. Pass False for the plain
            unscented update.
        record: Names of extra diagnostic fields to record (see
            ``DIAGNOSTIC_FIELDS``). Default: none.
    """

    COVARIANCE_SIZE = None
    # Read only by objects pickled before the option existed: they keep the
    # update they were made with. ``__init__`` sets the default (on).
    fine_sensor_underweighting: bool = False
    DIAGNOSTIC_FIELDS = AttitudeFilter.DIAGNOSTIC_FIELDS | frozenset(
        (
            "estimated_sensor_biases",
            "estimated_inertia",
            "estimated_residual_dipole",
            "estimated_external_torque",
        )
    )

    def __init__(
        self,
        quaternion: np.ndarray,
        rate: np.ndarray,
        covariance: np.ndarray,
        acceleration_psd: float | np.ndarray,
        *,
        sensor_bias_psd: float | np.ndarray = 0.0,
        initial_sensor_bias: np.ndarray | None = None,
        estimate_inertia: bool = False,
        initial_inertia: np.ndarray | None = None,
        inertia_psd: float | np.ndarray = 0.0,
        estimate_residual_dipole: bool = False,
        initial_residual_dipole: np.ndarray | None = None,
        residual_dipole_psd: float | np.ndarray = 0.0,
        estimate_external_torque: bool = False,
        initial_external_torque: np.ndarray | None = None,
        external_torque_psd: float | np.ndarray = 0.0,
        propagation: str = "dynamics",
        inertia: np.ndarray | None = None,
        disturbance_torques: tuple[str, ...] = (),
        control_noise: np.ndarray | None = None,
        saturation_policy: str = "discard",
        saturation_inflation: float | None = None,
        alpha: float = 1.0,
        beta: float = 2.0,
        kappa: float | None = None,
        fine_sensor_underweighting: bool = True,
        record: tuple[str, ...] = (),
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
        self.sensor_bias_psd = sensor_bias_psd
        self.initial_sensor_bias = (
            None
            if initial_sensor_bias is None
            else np.ascontiguousarray(initial_sensor_bias, dtype=np.float64)
        )
        self.estimate_inertia = bool(estimate_inertia)
        if self.estimate_inertia:
            if initial_inertia is None:
                raise ValueError("initial_inertia is required when estimate_inertia=True")
            self.initial_inertia = _to_inertia_vec6(initial_inertia)
            self.inertia_psd = _to_psd_vector(inertia_psd, 6, "inertia_psd")
        else:
            self.initial_inertia = np.zeros(6, dtype=np.float64)
            self.inertia_psd = np.zeros(6, dtype=np.float64)

        self.estimate_residual_dipole = bool(estimate_residual_dipole)
        if self.estimate_residual_dipole:
            d0 = (
                np.zeros(3, dtype=np.float64)
                if initial_residual_dipole is None
                else np.asarray(initial_residual_dipole, dtype=np.float64)
            )
            if d0.shape != (3,) or not np.all(np.isfinite(d0)):
                raise ValueError("initial_residual_dipole must be a finite 3-vector")
            self.initial_residual_dipole = np.ascontiguousarray(d0)
            self.residual_dipole_psd = _to_psd_vector(
                residual_dipole_psd, 3, "residual_dipole_psd"
            )
        else:
            self.initial_residual_dipole = np.zeros(3, dtype=np.float64)
            self.residual_dipole_psd = np.zeros(3, dtype=np.float64)

        self.estimate_external_torque = bool(estimate_external_torque)
        if self.estimate_external_torque:
            t0 = (
                np.zeros(3, dtype=np.float64)
                if initial_external_torque is None
                else np.asarray(initial_external_torque, dtype=np.float64)
            )
            if t0.shape != (3,) or not np.all(np.isfinite(t0)):
                raise ValueError("initial_external_torque must be a finite 3-vector")
            self.initial_external_torque = np.ascontiguousarray(t0)
            self.external_torque_psd = _to_psd_vector(
                external_torque_psd, 3, "external_torque_psd"
            )
        else:
            self.initial_external_torque = np.zeros(3, dtype=np.float64)
            self.external_torque_psd = np.zeros(3, dtype=np.float64)

        if propagation == "constant_rate" and (
            self.estimate_inertia or self.estimate_residual_dipole or self.estimate_external_torque
        ):
            raise ValueError("estimating inertia, dipole or external torque requires dynamics propagation")

        min_aug = (
            (6 if self.estimate_inertia else 0)
            + (3 if self.estimate_residual_dipole else 0)
            + (3 if self.estimate_external_torque else 0)
        )
        if self.covariance.shape[0] < 6 + min_aug:
            raise ValueError(
                f"covariance must be at least {6 + min_aug}x{6 + min_aug} for configured augmented blocks"
            )

        alpha_f = float(alpha)
        beta_f = float(beta)
        kappa_f = 3.0 - self.covariance.shape[0] if kappa is None else float(kappa)
        if not np.isfinite(alpha_f) or alpha_f <= 0.0:
            raise ValueError("alpha must be finite and positive")
        if not np.isfinite(beta_f):
            raise ValueError("beta must be finite")
        if not np.isfinite(kappa_f):
            raise ValueError("kappa must be finite")
        if alpha_f * alpha_f * (self.covariance.shape[0] + kappa_f) <= 0.0:
            raise ValueError("alpha and kappa must give a positive UKF scale")
        self.alpha = alpha_f
        self.beta = beta_f
        self.kappa = kappa_f
        self.ukf_params = np.array([alpha_f, beta_f, kappa_f], dtype=np.float64)
        self.fine_sensor_underweighting = bool(fine_sensor_underweighting)

    def build_augmented_config(
        self,
        sensors: tuple[object, ...] | list[object] | None = None,
        satellite_inertia: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Build numeric augmented state, PSDs, metadata, sensor bias map, and nominal inertia."""
        sensor_list = list(sensors) if sensors is not None else []
        sensor_bias_map = np.full((len(sensor_list), 2), -1, dtype=np.int64)
        n_bias = 0
        for idx, sensor in enumerate(sensor_list):
            if getattr(sensor, "estimate_bias", False):
                if type(sensor).__name__ == "AutonomousStarTracker":
                    raise ValueError("AutonomousStarTracker has no bias states; set estimate_bias=False")
                w = sensor_bias_width(sensor)
                if w > 0:
                    sensor_bias_map[idx, 0] = n_bias
                    sensor_bias_map[idx, 1] = w
                    n_bias += w

        if self.initial_sensor_bias is not None:
            if self.initial_sensor_bias.shape != (n_bias,) or not np.all(
                np.isfinite(self.initial_sensor_bias)
            ):
                raise ValueError(f"initial_sensor_bias must have shape ({n_bias},)")
            bias0 = self.initial_sensor_bias.copy()
        else:
            bias0 = np.zeros(n_bias, dtype=np.float64)

        bias_psd = (
            _to_psd_vector(self.sensor_bias_psd, n_bias, "sensor_bias_psd")
            if n_bias > 0
            else np.zeros(0, dtype=np.float64)
        )

        idx_inertia = n_bias
        n_inertia = 6 if self.estimate_inertia else 0
        idx_dipole = idx_inertia + n_inertia
        n_dipole = 3 if self.estimate_residual_dipole else 0
        idx_torque = idx_dipole + n_dipole
        n_torque = 3 if self.estimate_external_torque else 0
        n_aug = n_bias + n_inertia + n_dipole + n_torque

        expected_dim = 6 + n_aug
        if self.covariance.shape != (expected_dim, expected_dim):
            raise ValueError(
                f"covariance must be {expected_dim}x{expected_dim} (6 physical + {n_aug} augmented), "
                f"got {self.covariance.shape}"
            )

        aug_state = np.zeros(n_aug, dtype=np.float64)
        aug_psd = np.zeros(n_aug, dtype=np.float64)
        if n_bias > 0:
            aug_state[:n_bias] = bias0
            aug_psd[:n_bias] = bias_psd
        if n_inertia > 0:
            aug_state[idx_inertia : idx_inertia + 6] = self.initial_inertia
            aug_psd[idx_inertia : idx_inertia + 6] = self.inertia_psd
        if n_dipole > 0:
            aug_state[idx_dipole : idx_dipole + 3] = self.initial_residual_dipole
            aug_psd[idx_dipole : idx_dipole + 3] = self.residual_dipole_psd
        if n_torque > 0:
            aug_state[idx_torque : idx_torque + 3] = self.initial_external_torque
            aug_psd[idx_torque : idx_torque + 3] = self.external_torque_psd

        aug_meta = np.array(
            [
                n_bias,
                1 if self.estimate_inertia else 0,
                idx_inertia,
                1 if self.estimate_residual_dipole else 0,
                idx_dipole,
                1 if self.estimate_external_torque else 0,
                idx_torque,
                n_aug,
            ],
            dtype=np.int64,
        )

        if self.inertia is not None:
            nom_inertia = self.inertia.copy()
        elif satellite_inertia is not None:
            nom_inertia = np.ascontiguousarray(satellite_inertia, dtype=np.float64)
        else:
            nom_inertia = np.eye(3, dtype=np.float64)

        return aug_state, aug_psd, aug_meta, sensor_bias_map, nom_inertia


class AugmentedAttitudeUKF(_AugmentedUKFBase):
    """Unscented Kalman filter with optional augmented parameter blocks.

    Augmented state layout (each block is optional):
    1. Sensor biases for all mounted sensors with ``estimate_bias=True``
    2. Symmetric inertia parameters ``[Jxx, Jyy, Jzz, Jxy, Jxz, Jyz]``
    3. Residual magnetic dipole ``[mx, my, mz]`` in body frame [A m^2]
    4. External disturbance torque ``[tx, ty, tz]`` in body frame [N m]

    The constructor takes the same arguments as ``AugmentedAttitudeMEKF``
    (see its Args), plus the sigma-point parameters below.

    Sensors are applied one at a time, in sensor order. A fine Sun or Earth
    sensor reading is fused whenever it is finite (the sensor saw the
    target). Sigma points are not tested against the sensor's field of view.
    A sensor with a finite reading whose predicted measurement is not finite
    is skipped, and counted in ``skipped_measurements`` by a simulation.

    ``fine_sensor_underweighting`` (on by default) underweights a fine Sun or
    Earth update from a wide prior, as in ``AttitudeSequentialUKF``: the
    noise ``R`` gains the covariance of the angle curvature that the sigma
    points cannot see. The term is built from the attitude rows of the
    augmented sigma points. A fine-sensor bias adds to the angles, so the
    other blocks add no curvature. If the term is not finite, that update is
    skipped without being counted, as in the sequential filters.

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
            noise of fine Sun/Earth updates (see above). Default True.
    """


@njit(cache=True, nogil=True)
def _ungated_direction_measurement(
    q: np.ndarray,
    i: int,
    config: tuple[np.ndarray, ...],
    references: np.ndarray,
    bias_override: np.ndarray,
    use_override: bool,
    latent_magnetic: bool = False,
) -> np.ndarray:
    """``_direction_measurement`` with no field-of-view test on fine Sun/Earth angles.

    The augmented UKF and SRUKF use this for sigma points: a sigma point is a
    hypothesis about the attitude, not a statement that the sensor saw the
    target. They gate on the reading instead, like the sequential UKF.
    """
    kind = config[0][i]
    if latent_magnetic:
        b = bias_override[:3] if use_override else config[3][i, :3]
        return latent_field(q, i, config, references, b)
    if kind == SENSOR_FINE_SUN_SENSOR or kind == SENSOR_FINE_EARTH_SENSOR:
        direction = references[1] if kind == SENSOR_FINE_SUN_SENSOR else references[2]  # pyright: ignore[reportUnknownVariableType] -- untyped kernel inputs
        b2 = bias_override[:2] if use_override else config[3][i, :2]
        return fine_direction_measurement(
            direction,
            q,
            config[1][i],
            config[2][i],
            b2,
            config[4][i, :2, :2],
            True,
            False,
        )
    return _direction_measurement(q, i, config, references, bias_override, use_override)


@njit(cache=True, nogil=True)
def _augmented_post_residual(
    q: np.ndarray,
    w: np.ndarray,
    aug_state: np.ndarray,
    i: int,
    observed: np.ndarray,
    config: tuple[np.ndarray, ...],
    sensor_bias_map: np.ndarray,
    references: np.ndarray | None,
    latent_magnetic: bool = False,
) -> np.ndarray:
    """Evaluate the accepted sensor model at the updated state, including its fitted bias."""
    kind = config[0][i]
    offset = sensor_bias_map[i, 0]
    if kind == SENSOR_GYROSCOPE or kind == SENSOR_AUTONOMOUS_STAR_TRACKER:
        mount = normalize_quaternion(multiply(config[2][i], config[1][i]))
        if kind == SENSOR_GYROSCOPE:
            bias = aug_state[offset : offset + 3] if offset >= 0 else config[3][i, :3]
            return observed - (quaternion_to_dcm(mount) @ w + bias)
        predicted = normalize_quaternion(multiply(mount, q))
        return quaternion_to_rotation_vector(
            multiply(normalize_quaternion(observed), conjugate(predicted))
        )
    if references is None:
        return np.full(observed.size, np.nan)
    bias = aug_state[offset : offset + observed.size] if offset >= 0 else config[3][i, :observed.size]
    predicted = _ungated_direction_measurement(
        q, i, config, references, bias, offset >= 0, latent_magnetic
    )
    if not np.all(np.isfinite(predicted)):
        return np.full(observed.size, np.nan)
    residual = observed - predicted
    fine = kind == SENSOR_FINE_SUN_SENSOR or kind == SENSOR_FINE_EARTH_SENSOR  # pyright: ignore[reportUnknownVariableType]
    return _wrap_angles(residual) if fine else residual  # pyright: ignore[reportUnknownVariableType, reportUnknownArgumentType]


@njit(cache=True, nogil=True)
def _sigma_points_from_factor_augmented(
    q: np.ndarray,
    w: np.ndarray,
    aug_state: np.ndarray,
    s_mat: np.ndarray,
    alpha: float,
    beta: float,
    kappa: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n_total = s_mat.shape[0]
    n_aug = aug_state.size
    # Rescale the entire set and its weights to preserve attitude cross-covariances.
    effective_alpha = _chart_limited_alpha(alpha, kappa, s_mat)
    gamma, w_m, w_c = _ukf_weights(effective_alpha, beta, kappa, n_total)
    count = 2 * n_total + 1
    q_pts = np.empty((count, 4))
    w_pts = np.empty((count, 3))
    aug_pts = np.empty((count, n_aug))
    q_pts[0] = normalize_quaternion(q)
    w_pts[0] = w
    if n_aug > 0:
        aug_pts[0] = aug_state
    for i in range(n_total):
        offset = gamma * s_mat[:, i]
        d_theta = offset[:3]
        q_pts[1 + i], q_pts[1 + n_total + i] = _sigma_attitudes(q_pts[0], d_theta)
        w_pts[1 + i] = w + offset[3:6]
        w_pts[1 + n_total + i] = w - offset[3:6]
        if n_aug > 0:
            aug_pts[1 + i] = aug_state + offset[6:]
            aug_pts[1 + n_total + i] = aug_state - offset[6:]
    return q_pts, w_pts, aug_pts, w_m, w_c


@njit(cache=True, nogil=True)
def _state_deviations_augmented(
    q_pts: np.ndarray,
    w_pts: np.ndarray,
    aug_pts: np.ndarray,
    q_ref: np.ndarray,
    w_ref: np.ndarray,
    aug_ref: np.ndarray,
) -> np.ndarray:
    count = q_pts.shape[0]
    n_aug = aug_ref.size
    deviations = np.empty((count, 6 + n_aug))
    fixed_attitude = _identical_attitudes(q_pts)
    q_ref_conj = conjugate(q_ref)
    for k in range(count):
        if fixed_attitude:
            deviations[k, :3] = 0.0
        else:
            deviations[k, :3] = quaternion_to_rotation_vector(
                multiply(q_pts[k], q_ref_conj)
            )
        deviations[k, 3:6] = w_pts[k] - w_ref
        if n_aug > 0:
            deviations[k, 6:] = aug_pts[k] - aug_ref
    return deviations


@njit(cache=True, nogil=True)
def _propagate_sigma_points_augmented(
    q_pts: np.ndarray,
    w_pts: np.ndarray,
    aug_pts: np.ndarray,
    w_m: np.ndarray,
    aug_meta: np.ndarray,
    nominal_inertia: np.ndarray,
    applied_torque: np.ndarray,
    wheel_momentum: np.ndarray,
    mag_field_i: np.ndarray,
    dt: float,
    dynamics=None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    count = q_pts.shape[0]
    n_aug = aug_pts.shape[1]
    q_prop = np.empty((count, 4))
    w_prop = np.empty((count, 3))
    aug_prop = aug_pts.copy()
    dynamic_mode = (aug_meta[1] == 1) or (aug_meta[3] == 1) or (aug_meta[5] == 1)

    if dynamics is None and dynamic_mode:
        # Every point needs the same solve unless inertia is itself a state.
        # Start with the central point, clamping it before factorization.
        clamp_inertia_augmented(aug_prop[0], aug_meta)
        factor = prediction_inertia(aug_prop[0], aug_meta, nominal_inertia)
        for k in range(count):
            if k > 0 and aug_meta[1] == 1:
                clamp_inertia_augmented(aug_prop[k], aug_meta)
                factor = prediction_inertia(aug_prop[k], aug_meta, nominal_inertia)
            q_prop[k], w_prop[k] = _rk4_propagate_state(
                q_pts[k],
                w_pts[k],
                aug_prop[k],
                aug_meta,
                factor,
                applied_torque,
                wheel_momentum,
                mag_field_i,
                dt,
            )
    elif dynamics is not None:
        for k in range(count):
            clamp_inertia_augmented(aug_prop[k], aug_meta)
            q_prop[k], w_prop[k] = augmented_process.propagate_point(
                q_pts[k], w_pts[k], aug_prop[k], aug_meta, dynamics[0], dynamics[1], dt
            )
    else:
        for k in range(count):
            increment = rotation_vector_to_quaternion(-w_pts[k] * dt)
            q_prop[k] = normalize_quaternion(multiply(increment, q_pts[k]))
            w_prop[k] = w_pts[k]

    q_mean = quaternion_mean(q_prop, w_m)
    w_mean = w_m @ w_prop
    aug_mean = w_m @ aug_prop if n_aug > 0 else np.zeros(0)
    clamp_inertia_augmented(aug_mean, aug_meta)
    deviations = _state_deviations_augmented(
        q_prop, w_prop, aug_prop, q_mean, w_mean, aug_mean
    )
    return q_mean, w_mean, aug_mean, deviations


@njit(cache=True, nogil=True)
def _build_process_noise_augmented(
    acceleration_psd: np.ndarray, aug_psd: np.ndarray, dt: float
) -> np.ndarray:
    n_aug = aug_psd.size
    n_total = 6 + n_aug
    noise = np.zeros((n_total, n_total))
    noise[:3, :3] = acceleration_psd * (dt**3 / 3.0)
    noise[:3, 3:6] = -acceleration_psd * (dt**2 / 2.0)
    noise[3:6, :3] = noise[:3, 3:6]
    noise[3:6, 3:6] = acceleration_psd * dt
    for j in range(n_aug):
        noise[6 + j, 6 + j] = aug_psd[j] * dt
    return noise


@njit(cache=True, nogil=True)
def predict_augmented_ukf(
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
    """Propagate augmented sigma points and add process noise."""
    _check_augmented_layout(aug_state, p, aug_psd, aug_meta)
    if kappa is None:
        kappa_n = 3.0 - p.shape[0]
    else:
        kappa_n = kappa
    if not np.isfinite(dt) or dt < 0.0:
        raise ValueError("dt must be finite and nonnegative")
    if dt == 0.0:
        normalize_quaternion(q)  # reject a zero quaternion, as dt > 0 does
        if not np.all(np.isfinite(p)):
            raise ValueError("UKF covariance must be finite")
        _ukf_scale(alpha, beta, kappa_n, p.shape[0])
        return q.copy(), w.copy(), aug_state.copy(), 0.5 * (p + p.T)
    s_mat = _cholesky_psd(p)
    q_pts, w_pts, aug_pts, w_m, w_c = _sigma_points_from_factor_augmented(
        q, w, aug_state, s_mat, alpha, beta, kappa_n
    )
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
    p_pred = (deviations.T * w_c) @ deviations + noise
    return q_mean, w_mean, aug_mean, 0.5 * (p_pred + p_pred.T)


@njit(cache=True, nogil=True)
def _correct_unscented_augmented(
    q: np.ndarray,
    w: np.ndarray,
    aug_state: np.ndarray,
    p: np.ndarray,
    dx_pts: np.ndarray,
    dz_pts: np.ndarray,
    w_c: np.ndarray,
    r: np.ndarray,
    residual: np.ndarray,
    aug_meta: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n_total = p.shape[0]
    p_zz = (dz_pts.T * w_c) @ dz_pts + r
    p_zz = 0.5 * (p_zz + p_zz.T)
    p_xz = (dx_pts.T * w_c) @ dz_pts
    solved, ok = innovation_solve(p_zz, p_xz.T.copy())
    if not ok:
        raise ValueError("innovation covariance is singular")
    gain = solved.T
    delta = gain @ residual
    q_next = normalize_quaternion(multiply(rotation_vector_to_quaternion(delta[:3]), q))
    w_next = w + delta[3:6]
    aug_next = aug_state + delta[6:]
    clamp_inertia_augmented(aug_next, aug_meta)
    p_raw = p - gain @ p_zz @ gain.T
    # Exact reset: with q_true = Exp(e) q_hat and the estimate moved by
    # Exp(delta), the error about the new estimate is J_l(delta) (e - delta)
    # to first order in (e - delta), for any size of delta.
    reset = np.eye(n_total)
    reset[:3, :3] = so3_left_jacobian(delta[:3])
    p_next = reset @ p_raw @ reset.T
    return q_next, w_next, aug_next, 0.5 * (p_next + p_next.T), p_zz, gain


@njit(cache=True, nogil=True)
def step_augmented_ukf(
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
    """Predict and consume valid attitude sensor readings for AugmentedAttitudeUKF.

    Active rows in ``sensor_bias_map`` must describe disjoint bias states.
    ``fine_sensor_underweighting`` is the estimator option of that name.
    """
    _check_augmented_layout(aug_state, p, aug_psd, aug_meta)
    sensor_bias_map = _check_bias_map(sensor_bias_map, sensor_config[0], aug_meta[0])
    return _step_augmented_ukf(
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
def _step_augmented_ukf(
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
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if kappa is None:
        kappa_n = 3.0 - p.shape[0]
    else:
        kappa_n = kappa
    mag_field_i = references[0] if references is not None else np.full(3, np.nan)
    q, w, aug_state, p = predict_augmented_ukf(
        q,
        w,
        aug_state,
        p,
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

        s_mat = _cholesky_psd(p)
        q_pts, w_pts, aug_pts, w_m, w_c = _sigma_points_from_factor_augmented(
            q, w, aug_state, s_mat, alpha, beta, kappa_n
        )
        count = q_pts.shape[0]
        dx_pts = _state_deviations_augmented(
            q_pts, w_pts, aug_pts, q, w, aug_state
        )
        meas_width = SENSOR_RESIDUAL_WIDTHS[kind]
        r = _sensor_noise_matrix(kind, meas_width, chol[i], scalars[i])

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
                r += extra
                if underweighting:
                    # A fine-sensor bias adds to the angles: only the
                    # attitude rows of the sigma points bend them.
                    centre = _ungated_direction_measurement(
                        q, i, sensor_config, references, np.zeros(meas_width), False
                    )
                    extra = _second_order_noise(
                        q, i, sensor_config, references, dx_pts, w_m, centre
                    )
                    if not np.all(np.isfinite(extra)):
                        continue  # as the sequential filters: skipped, not counted
                    r = r + extra
            else:
                z_mean = w_m @ z_pts
                dz_pts = z_pts - z_mean
                residual = observed - z_mean

        keep = None
        effective = observed
        if on_rail:
            raw_residual = residual
            residual, r, keep = sigma_observation(observed, scalars[i], residual, r, dz_pts, w_c)
            if not np.any(keep):
                continue
            effective = observed + (residual - raw_residual)
        try:
            q, w, aug_state, p, s, gain = _correct_unscented_augmented(
                q, w, aug_state, p, dx_pts, dz_pts, w_c, r, residual, aug_meta
            )
        except Exception:  # noqa: BLE001 - Numba allows only Exception; skip the reading
            if skipped is not None:
                skipped[i] += 1.0
            else:
                report_skipped_update(i)
            continue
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
            _record_measurement_diagnostics(diagnostics, flags, meas_width, residual, s, post, gain[:6])
            mask_discarded(diagnostics, flags, keep)

    return q, w, aug_state, p
