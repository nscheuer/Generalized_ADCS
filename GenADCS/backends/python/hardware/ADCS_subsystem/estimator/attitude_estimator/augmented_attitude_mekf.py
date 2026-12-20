"""Augmented multiplicative EKF with optional sensor bias, inertia, dipole, and torque estimation."""

import numpy as np
from numpy.typing import NDArray
from GenADCS.backends.shared._runtime_spec import (
    SENSOR_WIDTHS,
    SENSOR_AUTONOMOUS_STAR_TRACKER,
    SENSOR_COARSE_SUN_SENSOR,
    SENSOR_FINE_EARTH_SENSOR,
    SENSOR_FINE_SUN_SENSOR,
    SENSOR_GYROSCOPE,
    SENSOR_MAGNETOMETER,
)
from numba import njit

from GenADCS.backends.python.helpers.math.derivatives import (
    quaternion_derivative,
    quaternion_normalization_jacobian,
    quaternion_rate_matrix,
)
from GenADCS.backends.python.helpers.math.rotations.quaternion.algebra import (
    multiply,
    normalize_quaternion,
)
from GenADCS.backends.python.helpers.math.rotations.quaternion.conversions import (
    quaternion_to_dcm,
)
from GenADCS.backends.python.helpers.math.rotations.quaternion.interpolation import (
    rotation_vector_to_quaternion,
)
from GenADCS.backends.python.helpers.math.rotations.sensor_kernels import (
    so3_left_jacobian,
)
from GenADCS.backends.python.helpers.math.vector import skew

from GenADCS.backends.shared.sensor_records import sensor_bias_width

from ...sensors.sensor_config import SensorConfig
from ...sensors.kernels import (
    fine_direction_available,
    fine_direction_measurement,
    scalar_sun_measurement,
    vector_measurement,
)
from .attitude_mekf import tracker_jacobian, tracker_residual
from .attitude_sequential_ukf import _record_measurement_diagnostics
from .augmented_process import _build_inertia
from .augmented_process import propagate_covariance
from .base import AttitudeFilter
from .direction_updates import attitude_jacobian, bias_jacobian, latent_field
from .process_model import quaternion_derivative_jacobian, quaternion_error_basis
from .saturated_updates import linear_observation, mask_discarded, saturated, use_latent_field
from .innovation import innovation_nis, innovation_solve, magnetic_projection, report_skipped_update
from GenADCS.backends.shared.simulationresult import estimator_log as log_fields


# kg m^2. Keep estimated diagonal moments away from zero in the rate
# dynamics. The floor alone cannot ensure a positive definite tensor.
_INERTIA_FLOOR = 1e-5


@njit(cache=True, nogil=True)
def clamp_inertia_augmented(aug_state: np.ndarray, aug_meta: np.ndarray) -> None:
    if aug_meta[1] == 1:
        idx_j = aug_meta[2]
        for k in range(3):
            aug_state[idx_j + k] = max(aug_state[idx_j + k], _INERTIA_FLOOR)


def _to_inertia_vec6(value: np.ndarray) -> np.ndarray:
    arr = np.asarray(value, dtype=np.float64)
    if arr.shape == (6,):
        if not np.all(np.isfinite(arr)):
            raise ValueError("inertia 6-vector must be finite")
        return np.ascontiguousarray(arr)
    if arr.shape == (3, 3):
        if not np.all(np.isfinite(arr)) or not np.allclose(arr, arr.T):
            raise ValueError("inertia matrix must be finite and symmetric 3x3")
        return np.array(
            [arr[0, 0], arr[1, 1], arr[2, 2], arr[0, 1], arr[0, 2], arr[1, 2]],
            dtype=np.float64,
        )
    raise ValueError("inertia must be a 3x3 symmetric matrix or 6-vector [Jxx, Jyy, Jzz, Jxy, Jxz, Jyz]")


def _to_psd_vector(value: float | np.ndarray, size: int, name: str) -> np.ndarray:
    arr = np.asarray(value, dtype=np.float64)
    if arr.ndim == 0:
        v = float(arr)
        if not np.isfinite(v) or v < 0.0:
            raise ValueError(f"{name} must be finite and nonnegative")
        return np.full(size, v, dtype=np.float64)
    if arr.shape == (size,):
        if not np.all(np.isfinite(arr)) or np.any(arr < 0.0):
            raise ValueError(f"{name} must be finite and nonnegative")
        return np.ascontiguousarray(arr)
    if arr.shape == (size, size):
        if not np.all(np.isfinite(arr)) or not np.allclose(arr, arr.T):
            raise ValueError(f"{name} must be finite and symmetric")
        diag = np.diag(arr)
        if np.any(diag < 0.0):
            raise ValueError(f"{name} must be positive semidefinite")
        return np.ascontiguousarray(diag)
    raise ValueError(f"{name} must be a scalar, {size}-vector, or {size}x{size} matrix")


class AugmentedAttitudeMEKF(AttitudeFilter):
    """MEKF with optional augmented state blocks for biases, inertia, dipole, and external torque.

    Augmented state layout (each block is optional):
    1. Sensor biases for all mounted sensors with ``estimate_bias=True``
    2. Symmetric inertia parameters ``[Jxx, Jyy, Jzz, Jxy, Jxz, Jyz]``
    3. Residual magnetic dipole ``[mx, my, mz]`` in body frame [A m^2]
    4. External disturbance torque ``[tx, ty, tz]`` in body frame [N m]

    Each augmented block is a random walk. By default the simulated
    estimator predicts the rate with Euler's equations, including when
    sensor biases are the only additional states.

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
        record: Names of extra diagnostic fields to record (see
            ``DIAGNOSTIC_FIELDS``). Default: none.
    """

    COVARIANCE_SIZE = None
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
            d0 = np.zeros(3, dtype=np.float64) if initial_residual_dipole is None else np.asarray(initial_residual_dipole, dtype=np.float64)
            if d0.shape != (3,) or not np.all(np.isfinite(d0)):
                raise ValueError("initial_residual_dipole must be a finite 3-vector")
            self.initial_residual_dipole = np.ascontiguousarray(d0)
            self.residual_dipole_psd = _to_psd_vector(residual_dipole_psd, 3, "residual_dipole_psd")
        else:
            self.initial_residual_dipole = np.zeros(3, dtype=np.float64)
            self.residual_dipole_psd = np.zeros(3, dtype=np.float64)

        self.estimate_external_torque = bool(estimate_external_torque)
        if self.estimate_external_torque:
            t0 = np.zeros(3, dtype=np.float64) if initial_external_torque is None else np.asarray(initial_external_torque, dtype=np.float64)
            if t0.shape != (3,) or not np.all(np.isfinite(t0)):
                raise ValueError("initial_external_torque must be a finite 3-vector")
            self.initial_external_torque = np.ascontiguousarray(t0)
            self.external_torque_psd = _to_psd_vector(external_torque_psd, 3, "external_torque_psd")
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

    def build_augmented_config(
        self, sensors: tuple[object, ...] | list[object] | None = None, satellite_inertia: np.ndarray | None = None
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
            if self.initial_sensor_bias.shape != (n_bias,) or not np.all(np.isfinite(self.initial_sensor_bias)):
                raise ValueError(f"initial_sensor_bias must have shape ({n_bias},)")
            bias0 = self.initial_sensor_bias.copy()
        else:
            bias0 = np.zeros(n_bias, dtype=np.float64)

        bias_psd = _to_psd_vector(self.sensor_bias_psd, n_bias, "sensor_bias_psd") if n_bias > 0 else np.zeros(0, dtype=np.float64)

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


@njit(cache=True, nogil=True)
def _factor_inertia(j: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pivoted LU for the same three torque equations throughout a prediction."""
    lu = j.copy()
    rows = np.arange(3)
    for col in range(3):
        pivot = col
        for i in range(col + 1, 3):
            if abs(lu[i, col]) > abs(lu[pivot, col]):
                pivot = i
        if lu[pivot, col] == 0.0 or not np.isfinite(lu[pivot, col]):
            raise np.linalg.LinAlgError("inertia matrix is singular")
        if pivot != col:
            rows[col], rows[pivot] = rows[pivot], rows[col]
            for k in range(3):
                lu[col, k], lu[pivot, k] = lu[pivot, k], lu[col, k]
        for i in range(col + 1, 3):
            lu[i, col] /= lu[col, col]
            for k in range(col + 1, 3):
                lu[i, k] -= lu[i, col] * lu[col, k]
    return j, lu, rows


@njit(cache=True, nogil=True)
def _solve_inertia(
    factor: tuple[np.ndarray, np.ndarray, np.ndarray], rhs: np.ndarray
) -> np.ndarray:
    _, lu, rows = factor
    out = np.empty_like(rhs)
    for i in range(3):
        out[i] = rhs[rows[i]]
        for k in range(i):
            out[i] -= lu[i, k] * out[k]
    for i in range(2, -1, -1):
        for k in range(i + 1, 3):
            out[i] -= lu[i, k] * out[k]
        out[i] /= lu[i, i]
    return out


@njit(cache=True, nogil=True)
def prediction_inertia(
    aug_state: np.ndarray, aug_meta: np.ndarray, nominal_inertia: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if aug_meta[1] == 1:
        idx_j = aug_meta[2]
        j = _build_inertia(aug_state[idx_j : idx_j + 6])
    else:
        j = nominal_inertia

    return _factor_inertia(j)


@njit(cache=True, nogil=True)
def _stage_acceleration(
    q: np.ndarray,
    w: np.ndarray,
    aug_state: np.ndarray,
    aug_meta: np.ndarray,
    factor: tuple[np.ndarray, np.ndarray, np.ndarray],
    applied_torque: np.ndarray,
    wheel_momentum: np.ndarray,
    mag_field_i: np.ndarray,
) -> np.ndarray:
    j = factor[0]
    torque = applied_torque.copy()
    if aug_meta[3] == 1:
        idx_d = aug_meta[4]
        dipole_b = aug_state[idx_d : idx_d + 3]
        if np.all(np.isfinite(mag_field_i)):
            r_bi = quaternion_to_dcm(q)
            b_body = r_bi @ mag_field_i
            torque += np.cross(dipole_b, b_body)
    if aug_meta[5] == 1:
        idx_t = aug_meta[6]
        torque += aug_state[idx_t : idx_t + 3]

    h_total = j @ w + wheel_momentum
    rhs = torque - np.cross(w, h_total)
    return _solve_inertia(factor, rhs)


@njit(cache=True, nogil=True)
def _stage_jacobian(
    q: np.ndarray,
    w: np.ndarray,
    aug_state: np.ndarray,
    aug_meta: np.ndarray,
    factor: tuple[np.ndarray, np.ndarray, np.ndarray],
    wdot: np.ndarray,
    wheel_momentum: np.ndarray,
    mag_field_i: np.ndarray,
) -> np.ndarray:
    j = factor[0]
    jacobian = np.zeros((3, 6 + aug_state.size))
    if aug_meta[3] == 1 and np.all(np.isfinite(mag_field_i)):
        idx_d = aug_meta[4]
        b_body = quaternion_to_dcm(q) @ mag_field_i
        field_cross = skew(b_body)
        jacobian[:, 0:3] = -(skew(aug_state[idx_d : idx_d + 3]) @ field_cross)
        jacobian[:, 6 + idx_d : 9 + idx_d] = -field_cross
    jacobian[:, 3:6] = skew(j @ w + wheel_momentum) - skew(w) @ j
    if aug_meta[1] == 1:
        for k in range(6):
            basis = np.zeros(6)
            basis[k] = 1.0
            e = _build_inertia(basis)
            jacobian[:, 6 + aug_meta[2] + k] = -(e @ wdot) - np.cross(w, e @ w)
    if aug_meta[5] == 1:
        jacobian[:, 6 + aug_meta[6] : 9 + aug_meta[6]] = np.eye(3)
    return _solve_inertia(factor, jacobian)


@njit(cache=True, nogil=True)
def omega_dot(
    q: np.ndarray,
    w: np.ndarray,
    aug_state: np.ndarray,
    aug_meta: np.ndarray,
    nominal_inertia: np.ndarray,
    applied_torque: np.ndarray,
    wheel_momentum: np.ndarray,
    mag_field_i: np.ndarray,
) -> np.ndarray:
    factor = prediction_inertia(aug_state, aug_meta, nominal_inertia)
    return _stage_acceleration(
        q, w, aug_state, aug_meta, factor, applied_torque, wheel_momentum, mag_field_i
    )


@njit(cache=True, nogil=True)
def omega_dot_jacobian(
    q: np.ndarray,
    w: np.ndarray,
    aug_state: np.ndarray,
    aug_meta: np.ndarray,
    nominal_inertia: np.ndarray,
    applied_torque: np.ndarray,
    wheel_momentum: np.ndarray,
    mag_field_i: np.ndarray,
) -> np.ndarray:
    r"""``d omega_dot / d [dtheta, w, aug_state]``, 3 x (6 + ``aug_state.size``).

    ``omega_dot = J^-1 (tau - w x (J w + h))`` with
    ``tau = applied + m x B_b + tau_aug``, left attitude error
    ``q_true = Exp(dtheta) q`` and ``E_k = dJ/dj6[k]``:

    * attitude: ``-J^-1 [m]x [B_b]x`` (zero without a dipole state or field);
    * rate: ``J^-1 ([J w + h]x - [w]x J)``;
    * inertia: ``J^-1 (-E_k omega_dot - w x E_k w)``;
    * residual dipole: ``-J^-1 [B_b]x``; external torque: ``J^-1``;
    * sensor biases: zero.
    """
    factor = prediction_inertia(aug_state, aug_meta, nominal_inertia)
    wdot = np.zeros(3)
    if aug_meta[1] == 1:
        wdot = _stage_acceleration(
            q, w, aug_state, aug_meta, factor, applied_torque, wheel_momentum, mag_field_i
        )
    return _stage_jacobian(q, w, aug_state, aug_meta, factor, wdot, wheel_momentum, mag_field_i)


@njit(cache=True, nogil=True)
def _rk4_propagate_state(
    q: np.ndarray,
    w: np.ndarray,
    aug_state: np.ndarray,
    aug_meta: np.ndarray,
    factor: tuple[np.ndarray, np.ndarray, np.ndarray],
    applied_torque: np.ndarray,
    wheel_momentum: np.ndarray,
    mag_field_i: np.ndarray,
    dt: float,
) -> tuple[np.ndarray, np.ndarray]:
    k1_q = quaternion_derivative(q, w)
    k1_w = _stage_acceleration(
        q, w, aug_state, aug_meta, factor, applied_torque, wheel_momentum, mag_field_i
    )

    q2 = normalize_quaternion(q + 0.5 * dt * k1_q)
    w2 = w + 0.5 * dt * k1_w
    k2_q = quaternion_derivative(q2, w2)
    k2_w = _stage_acceleration(
        q2, w2, aug_state, aug_meta, factor, applied_torque, wheel_momentum, mag_field_i
    )

    q3 = normalize_quaternion(q + 0.5 * dt * k2_q)
    w3 = w + 0.5 * dt * k2_w
    k3_q = quaternion_derivative(q3, w3)
    k3_w = _stage_acceleration(
        q3, w3, aug_state, aug_meta, factor, applied_torque, wheel_momentum, mag_field_i
    )

    q4 = normalize_quaternion(q + dt * k3_q)
    w4 = w + dt * k3_w
    k4_q = quaternion_derivative(q4, w4)
    k4_w = _stage_acceleration(
        q4, w4, aug_state, aug_meta, factor, applied_torque, wheel_momentum, mag_field_i
    )

    q_next = normalize_quaternion(q + (dt / 6.0) * (k1_q + 2.0 * k2_q + 2.0 * k3_q + k4_q))
    w_next = w + (dt / 6.0) * (k1_w + 2.0 * k2_w + 2.0 * k3_w + k4_w)
    return q_next, w_next


@njit(cache=True, nogil=True)
def _standalone_stage(
    q: np.ndarray,
    w: np.ndarray,
    tq: np.ndarray,
    tw: np.ndarray,
    aug_state: np.ndarray,
    aug_meta: np.ndarray,
    factor: tuple[np.ndarray, np.ndarray, np.ndarray],
    applied_torque: np.ndarray,
    wheel_momentum: np.ndarray,
    mag_field_i: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Rates of one stage and their derivative along the sensitivity ``[tq; tw]``."""
    k_q = quaternion_derivative(q, w)
    k_w = _stage_acceleration(
        q, w, aug_state, aug_meta, factor, applied_torque, wheel_momentum, mag_field_i
    )
    jacobian = _stage_jacobian(q, w, aug_state, aug_meta, factor, k_w, wheel_momentum, mag_field_i)
    d_q = quaternion_derivative_jacobian(w) @ tq + quaternion_rate_matrix(q) @ tw
    # The attitude columns are in the left error: dtheta = 4 G(q)^T dq.
    d_w = (
        np.ascontiguousarray(jacobian[:, 0:3]) @ (4.0 * quaternion_error_basis(q).T @ tq)
        + np.ascontiguousarray(jacobian[:, 3:6]) @ tw
    )
    d_w[:, 6:] += jacobian[:, 6:]
    return k_q, k_w, d_q, d_w


@njit(cache=True, nogil=True)
def rk4_transition_state(
    q: np.ndarray,
    w: np.ndarray,
    aug_state: np.ndarray,
    aug_meta: np.ndarray,
    nominal_inertia: np.ndarray,
    applied_torque: np.ndarray,
    wheel_momentum: np.ndarray,
    mag_field_i: np.ndarray,
    dt: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    r"""``(q+, w+, Phi)``: the one-step RK4 of the standalone prediction and its derivative.

    ``Phi`` (6 x (6 + n)) is ``d[dtheta+, w+] / d[dtheta, w, aug_state]`` in
    the left error, chained through the four stages with the
    renormalisation of each stage quaternion: ``dq = G(q) dtheta`` at the
    start, ``dtheta+ = 4 G(q+)^T dq+`` at the end. The mean is bit-for-bit
    ``_rk4_propagate_state``.
    """
    factor = prediction_inertia(aug_state, aug_meta, nominal_inertia)
    n = 6 + aug_state.size
    tq = np.zeros((4, n))
    tq[:, :3] = quaternion_error_basis(q)
    tw = np.zeros((3, n))
    tw[:, 3:6] = np.eye(3)
    k1_q, k1_w, d1_q, d1_w = _standalone_stage(
        q,
        w,
        tq,
        tw,
        aug_state,
        aug_meta,
        factor,
        applied_torque,
        wheel_momentum,
        mag_field_i,
    )
    v2 = q + 0.5 * dt * k1_q
    q2 = normalize_quaternion(v2)
    w2 = w + 0.5 * dt * k1_w
    k2_q, k2_w, d2_q, d2_w = _standalone_stage(
        q2,
        w2,
        quaternion_normalization_jacobian(v2) @ (tq + 0.5 * dt * d1_q),
        tw + 0.5 * dt * d1_w,
        aug_state,
        aug_meta,
        factor,
        applied_torque,
        wheel_momentum,
        mag_field_i,
    )
    v3 = q + 0.5 * dt * k2_q
    q3 = normalize_quaternion(v3)
    w3 = w + 0.5 * dt * k2_w
    k3_q, k3_w, d3_q, d3_w = _standalone_stage(
        q3,
        w3,
        quaternion_normalization_jacobian(v3) @ (tq + 0.5 * dt * d2_q),
        tw + 0.5 * dt * d2_w,
        aug_state,
        aug_meta,
        factor,
        applied_torque,
        wheel_momentum,
        mag_field_i,
    )
    v4 = q + dt * k3_q
    q4 = normalize_quaternion(v4)
    w4 = w + dt * k3_w
    k4_q, k4_w, d4_q, d4_w = _standalone_stage(
        q4,
        w4,
        quaternion_normalization_jacobian(v4) @ (tq + dt * d3_q),
        tw + dt * d3_w,
        aug_state,
        aug_meta,
        factor,
        applied_torque,
        wheel_momentum,
        mag_field_i,
    )
    v_next = q + (dt / 6.0) * (k1_q + 2.0 * k2_q + 2.0 * k3_q + k4_q)
    q_next = normalize_quaternion(v_next)
    w_next = w + (dt / 6.0) * (k1_w + 2.0 * k2_w + 2.0 * k3_w + k4_w)
    sq = quaternion_normalization_jacobian(v_next) @ (
        tq + (dt / 6.0) * (d1_q + 2.0 * d2_q + 2.0 * d3_q + d4_q)
    )
    phi = np.empty((6, n))
    phi[:3] = 4.0 * quaternion_error_basis(q_next).T @ sq
    phi[3:] = tw + (dt / 6.0) * (d1_w + 2.0 * d2_w + 2.0 * d3_w + d4_w)
    return q_next, w_next, phi


@njit(cache=True, nogil=True)
def _check_augmented_layout(aug_state, p, aug_psd, aug_meta):
    """Check the layout returned by build_augmented_config before indexing it."""
    n = aug_state.size
    if p.shape != (6 + n, 6 + n) or aug_psd.size != n:
        raise ValueError("augmented state, covariance and PSD dimensions must agree")
    if aug_meta.size != 8 or aug_meta[7] != n or aug_meta[0] < 0 or aug_meta[0] > n:
        raise ValueError("invalid aug_meta dimensions")
    for i in (1, 3, 5):
        width = 6 if i == 1 else 3
        if aug_meta[i] == 0:
            continue
        start = aug_meta[i + 1]
        if aug_meta[i] != 1 or start < aug_meta[0] or start > n - width:
            raise ValueError("invalid aug_meta block layout")
        # Biases occupy the prefix. Other active blocks may occur in any order.
        for j in range(1, i, 2):
            if aug_meta[j] == 1:
                other = aug_meta[j + 1]
                if start < other + (6 if j == 1 else 3) and other < start + width:
                    raise ValueError("overlapping aug_meta blocks")


@njit(cache=True, nogil=True)
def _check_bias_map(sensor_bias_map: np.ndarray, codes: np.ndarray, n_bias: int) -> np.ndarray:
    """Omitted trailing rows denote sensors with no bias estimate."""
    rows = sensor_bias_map.shape[0]
    if rows > codes.size or sensor_bias_map.shape[1] != 2:
        raise ValueError("sensor_bias_map must have two columns and at most one row per sensor")
    for i in range(rows):
        offset, width = sensor_bias_map[i, 0], sensor_bias_map[i, 1]
        if offset == -1 and width == -1:
            continue
        code = codes[i]
        expected = (
            3
            if code in (SENSOR_GYROSCOPE, SENSOR_MAGNETOMETER)
            else 1
            if code == SENSOR_COARSE_SUN_SENSOR
            else 2
            if code in (SENSOR_FINE_SUN_SENSOR, SENSOR_FINE_EARTH_SENSOR)
            else 0
        )
        if not expected or width != expected or offset < 0 or offset > n_bias - width:
            raise ValueError("sensor_bias_map entry outside the configured bias block")
        # Widen narrow integer maps before adding endpoints with JIT disabled.
        end = int(offset) + int(width)
        for j in range(i):
            other, size = sensor_bias_map[j, 0], sensor_bias_map[j, 1]
            if other >= 0 and other < end and offset < int(other) + int(size):
                raise ValueError("overlapping sensor_bias_map rows")
    if rows < codes.size:
        padded = np.full((codes.size, 2), -1, dtype=sensor_bias_map.dtype)
        padded[:rows] = sensor_bias_map
        return padded
    return sensor_bias_map


@njit(cache=True, nogil=True)
def predict_augmented(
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
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Propagate nominal state, augmented parameters (random walk), and full covariance."""
    _check_augmented_layout(aug_state, p, aug_psd, aug_meta)
    if not np.isfinite(dt) or dt < 0.0:
        raise ValueError("dt must be finite and nonnegative")
    n_total = p.shape[0]
    n_aug = aug_state.size
    if dt == 0.0:
        normalize_quaternion(q)  # reject a zero quaternion, as dt > 0 does
        return q.copy(), w.copy(), aug_state.copy(), 0.5 * (p + p.T)

    dynamic_mode = (aug_meta[1] == 1) or (aug_meta[3] == 1) or (aug_meta[5] == 1)

    if not dynamic_mode:
        # q maps inertial to body, so a body rate w turns it by -w * dt.
        rotation = -w * dt
        increment = rotation_vector_to_quaternion(rotation)
        q_next = normalize_quaternion(multiply(increment, q))
        w_next = w.copy()
        top = np.zeros((6, n_total))
        top[:3, :3] = quaternion_to_dcm(increment)
        top[:3, 3:6] = -so3_left_jacobian(rotation) * dt
        for i in range(3, 6):
            top[i, i] = 1.0
    else:
        q_next, w_next, top = rk4_transition_state(
            q, w, aug_state, aug_meta, nominal_inertia, applied_torque, wheel_momentum, mag_field_i, dt
        )

    noise = np.empty((6, 6))
    noise[:3, :3] = acceleration_psd * (dt**3 / 3.0)
    noise[:3, 3:] = -acceleration_psd * (dt**2 / 2.0)
    noise[3:, :3] = noise[:3, 3:]
    noise[3:, 3:] = acceleration_psd * dt

    return q_next, w_next, aug_state.copy(), propagate_covariance(top, p, noise, aug_psd * dt)


@njit(cache=True, nogil=True)
def correct_augmented(
    q: np.ndarray,
    w: np.ndarray,
    aug_state: np.ndarray,
    p: np.ndarray,
    residual: np.ndarray,
    h: np.ndarray,
    r_cov: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Joseph-form Kalman correction and multiplicative attitude covariance reset."""
    return _correct_augmented_detail(q, w, aug_state, p, residual, h, r_cov)[:4]


@njit(cache=True, nogil=True)
def _correct_augmented_detail(
    q: np.ndarray,
    w: np.ndarray,
    aug_state: np.ndarray,
    p: np.ndarray,
    residual: np.ndarray,
    h: np.ndarray,
    r_cov: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n_total, m = 6 + aug_state.size, residual.size
    if m == 0 or (p.shape, h.shape, r_cov.shape) != ((n_total, n_total), (m, n_total), (m, m)):
        raise ValueError("inconsistent augmented correction dimensions")
    hp = h @ p
    innovation = hp @ h.T + r_cov
    solved, ok = innovation_solve(innovation, hp)
    if not ok:
        raise ValueError("innovation covariance is singular")
    gain = solved.T
    delta = gain @ residual
    q_next = normalize_quaternion(multiply(rotation_vector_to_quaternion(delta[:3]), q))
    w_next = w + delta[3:6]
    aug_next = aug_state + delta[6:]
    identity = np.eye(n_total)
    remainder = identity - gain @ h
    updated = remainder @ p @ remainder.T + gain @ r_cov @ gain.T
    reset = np.eye(n_total)
    reset[:3, :3] += 0.5 * skew(delta[:3])
    updated = reset @ updated @ reset.T
    return q_next, w_next, aug_next, 0.5 * (updated + updated.T), innovation, gain, delta


@njit(cache=True, nogil=True)
def _direction_measurement(
    q: NDArray[np.float64],
    i: int,
    config: SensorConfig,
    references: NDArray[np.float64],
    bias_override: NDArray[np.float64],
    use_override: bool,
):
    (
        code,
        ori,
        mis,
        bias,
        chol,
        normal,
        fov,
        scalars,
        _enabled,
        _offsets,
        _counts,
        _starts,
    ) = config
    kind = code[i]
    if kind == SENSOR_MAGNETOMETER:
        b = bias_override[:3] if use_override else bias[i, :3]
        return vector_measurement(
            references[0],
            q,
            ori[i],
            mis[i],
            b,
            chol[i, :3, :3],
            scalars[i, 0],
            True,
            False,
        )
    if kind == SENSOR_COARSE_SUN_SENSOR:
        b = bias_override[0] if use_override else bias[i, 0]
        return np.array(
            [
                scalar_sun_measurement(
                    references[1],
                    q,
                    ori[i],
                    mis[i],
                    normal[i],
                    scalars[i, 1],
                    b,
                    scalars[i, 2],
                    scalars[i, 0],
                    True,
                    False,
                    half_angle=fov[i, 0],
                )
            ]
        )
    direction = references[1] if kind == SENSOR_FINE_SUN_SENSOR else references[2]  # pyright: ignore[reportUnknownVariableType] -- untyped kernel inputs
    if not fine_direction_available(direction, q, ori[i], mis[i], fov[i], True, True):
        return np.full(2, np.nan)
    b2 = bias_override[:2] if use_override else bias[i, :2]
    return fine_direction_measurement(
        direction, q, ori[i], mis[i], b2, chol[i, :2, :2], True, False
    )


@njit(cache=True, nogil=True)
def step_augmented(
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
    sensor_config: SensorConfig,
    references: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Predict and consume valid attitude sensor readings for AugmentedAttitudeMEKF.

    Active rows in ``sensor_bias_map`` must describe disjoint bias states.
    """
    _check_augmented_layout(aug_state, p, aug_psd, aug_meta)
    sensor_bias_map = _check_bias_map(sensor_bias_map, sensor_config[0], aug_meta[0])
    return _step_augmented(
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
        0,
        None,
        None,
    )


@njit(cache=True, nogil=True)
def _step_augmented(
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
    sensor_config: SensorConfig,
    references: np.ndarray | None,
    flags: int,
    diagnostics: np.ndarray | None,
    skipped: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    mag_field_i = references[0] if references is not None else np.full(3, np.nan)
    q, w, aug_state, p = predict_augmented(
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
    n_total = p.shape[0]

    # 1. Direction sensors (magnetometer, sun sensors, earth sensor)
    for i in range(code.size):
        kind = code[i]
        if not enabled[i] or kind not in (
            SENSOR_MAGNETOMETER,
            SENSOR_COARSE_SUN_SENSOR,
            SENSOR_FINE_SUN_SENSOR,
            SENSOR_FINE_EARTH_SENSOR,
        ):
            continue
        width = SENSOR_WIDTHS[kind]
        observed = readings[offsets[i] : offsets[i] + width]
        if not np.all(np.isfinite(observed)):
            continue
        if references is None:
            continue

        b_off = sensor_bias_map[i, 0]
        use_override = b_off >= 0
        b_est = aug_state[b_off : b_off + width] if use_override else np.zeros(width)

        on_rail = saturated(kind, observed, scalars[i])
        latent_magnetic = use_latent_field(kind, scalars[i])
        if latent_magnetic:
            b = b_est if use_override else bias[i, :3]
            expected = latent_field(q, i, sensor_config, references, b)
        else:
            expected = _direction_measurement(q, i, sensor_config, references, b_est, use_override)
        if not np.all(np.isfinite(expected)):
            # The enabled sensor supplied a finite reading, even if the
            # estimated direction places its target outside the field of view.
            if skipped is not None:
                skipped[i] += 1.0
            else:
                report_skipped_update(i)
            continue

        h = np.zeros((width, n_total))
        h[:, :3] = attitude_jacobian(
            q, i, sensor_config, references, expected, True, latent_magnetic
        )

        if use_override:
            columns = np.ones(3) if latent_magnetic else bias_jacobian(i, sensor_config, expected)
            for j in range(width):
                h[j, 6 + b_off + j] = columns[j]

        if not np.all(np.isfinite(h)):
            continue

        noise_factor = np.ascontiguousarray(chol[i, :width, :width])
        r_cov = noise_factor @ np.ascontiguousarray(noise_factor.T)
        if kind == SENSOR_COARSE_SUN_SENSOR:
            r_cov[0, 0] = scalars[i, 2] ** 2
        residual = observed - expected
        if kind == SENSOR_FINE_SUN_SENSOR or kind == SENSOR_FINE_EARTH_SENSOR:
            residual = (residual + np.pi) % (2.0 * np.pi) - np.pi
        # A fitted bias makes the radial observation informative about the state.
        projection = None
        keep = None
        if on_rail:
            residual, r_cov, keep = linear_observation(observed, scalars[i], residual, r_cov, h, p)
            if not np.any(keep):
                continue
        elif kind == SENSOR_MAGNETOMETER and not use_override:
            projection = magnetic_projection(
                expected, observed, bias[i, :3], scalars[i, 0], chol[i, :3, :3]
            )
        prior = p
        r_update, h_update, noise = residual, h, r_cov
        if projection is not None:
            basis, transform, noise, _, _ = projection
            r_update = transform @ residual
            h_update = basis @ h
        try:
            q, w, aug_state, p, s, gain, delta = _correct_augmented_detail(
                q, w, aug_state, p, r_update, h_update, noise
            )
        except Exception:  # noqa: BLE001 - Numba allows only Exception; skip the reading
            if skipped is not None:
                skipped[i] += 1.0
            else:
                report_skipped_update(i)
            continue

        if diagnostics is not None and flags & log_fields.MEASUREMENT_MASK:
            record_flags = flags
            if projection is not None:
                # Return to sensor coordinates. The radial noise contributes
                # to the three-axis NIS even though it carries no state signal.
                _, transform, _, u, variance = projection
                if flags & log_fields.LOG_NIS:
                    diagnostics[log_fields.NIS] = np.nan
                    if variance > 0.0:
                        diagnostics[log_fields.NIS] = (
                            innovation_nis(s, r_update) + np.dot(u, residual) ** 2 / variance
                        )
                    record_flags &= ~log_fields.LOG_NIS
                if flags & log_fields.LOG_INNOVATION_COV:
                    s = h @ prior @ h.T + r_cov
                if flags & log_fields.LOG_GAIN:
                    gain = gain @ transform
            post = residual - h @ delta if flags & log_fields.LOG_RESIDUAL else residual
            _record_measurement_diagnostics(
                diagnostics, record_flags, width, residual, s, post, gain[:6]
            )
            mask_discarded(diagnostics, flags, keep)

    # 2. Gyroscope and AutonomousStarTracker
    for i in range(code.size):
        if not enabled[i]:
            continue
        kind = code[i]
        if kind != SENSOR_GYROSCOPE and kind != SENSOR_AUTONOMOUS_STAR_TRACKER:
            continue
        width = SENSOR_WIDTHS[kind]
        value = readings[offsets[i] : offsets[i] + width]
        if kind == SENSOR_AUTONOMOUS_STAR_TRACKER and value.size == 4 and not np.any(value):
            continue
        if not np.all(np.isfinite(value)):
            continue
        mounting_q = normalize_quaternion(multiply(misalignment[i], orientation[i]))
        mount = quaternion_to_dcm(mounting_q)
        noise_factor = np.ascontiguousarray(chol[i, :3, :3])
        noise = noise_factor @ np.ascontiguousarray(noise_factor.T)
        h = np.zeros((3, n_total))
        if kind == SENSOR_GYROSCOPE:
            h[:, 3:6] = mount
            b_off = sensor_bias_map[i, 0]
            if b_off >= 0:
                b_est = aug_state[b_off : b_off + 3]
                h[:, 6 + b_off : 6 + b_off + 3] = np.eye(3)
            else:
                b_est = bias[i, :3]
            residual = value - (mount @ w + b_est)
        else:
            residual = tracker_residual(q, value, mounting_q)
            h[:, :3] = tracker_jacobian(residual, mounting_q)

        keep = None
        if saturated(kind, value, scalars[i]):
            residual, noise, keep = linear_observation(value, scalars[i], residual, noise, h, p)
            if not np.any(keep):
                continue
        try:
            q, w, aug_state, p, s, gain, delta = _correct_augmented_detail(
                q, w, aug_state, p, residual, h, noise
            )
            clamp_inertia_augmented(aug_state, aug_meta)
        except Exception:  # noqa: BLE001 - Numba allows only Exception; skip the reading
            if skipped is not None:
                skipped[i] += 1.0
            else:
                report_skipped_update(i)
            continue

        if diagnostics is not None and flags & log_fields.MEASUREMENT_MASK:
            post = residual - h @ delta if flags & log_fields.LOG_RESIDUAL else residual
            _record_measurement_diagnostics(diagnostics, flags, 3, residual, s, post, gain[:6])
            mask_discarded(diagnostics, flags, keep)

    return q, w, aug_state, p
