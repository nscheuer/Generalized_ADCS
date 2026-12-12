"""Cached Numba measurement kernels for use from sensor wrappers or a solver."""

import numpy as np
from numba import njit

from GenADCS.backends.python.bias.bias import add_bias
from GenADCS.backends.python.environment.gravity.j_gravity_model import (
    EARTH_REFERENCE_RADIUS_M,
)
from GenADCS.backends.python.helpers.math.rotations.quaternion.algebra import (
    conjugate,
    multiply,
    normalize_quaternion,
)
from GenADCS.backends.python.helpers.math.rotations.quaternion.conversions import (
    quaternion_to_dcm,
)
from GenADCS.backends.python.helpers.math.rotations.sensor_kernels import (
    coarse_sun_measurement,
    fine_sun_angles,
    fine_sun_direction_jacobian,
    mounting_dcm,
    rotate_body_to_sensor,
    rotate_inertial_to_sensor,
    sun_in_body,
    sun_pair_measurement,
)
from GenADCS.backends.python.helpers.math.vector import saturate_vector, skew
from GenADCS.backends.python.helpers.random.philox import standard_normals
from GenADCS.backends.python.noise.noise import add_gaussian_noise


@njit(cache=True)
def vector_measurement(
    vector: np.ndarray,
    attitude: np.ndarray,
    orientation: np.ndarray,
    misalignment: np.ndarray,
    bias: np.ndarray,
    noise_cholesky: np.ndarray,
    saturation: float,
    with_bias: bool,
    with_noise: bool,
    noise_draw: np.ndarray | None = None,
) -> np.ndarray:
    """Magnetometer or accelerometer measurement in sensor coordinates."""
    result = rotate_inertial_to_sensor(vector, attitude, orientation, misalignment)
    if with_bias:
        result = add_bias(result, bias)
    if with_noise:
        result = (
            add_gaussian_noise(result, noise_cholesky)
            if noise_draw is None
            else result + noise_cholesky @ noise_draw
        )
    return saturate_vector(result, saturation)


@njit(cache=True)
def rate_measurement(
    angular_velocity_body: np.ndarray,
    orientation: np.ndarray,
    misalignment: np.ndarray,
    bias: np.ndarray,
    noise_cholesky: np.ndarray,
    saturation: float,
    with_bias: bool,
    with_noise: bool,
    noise_draw: np.ndarray | None = None,
) -> np.ndarray:
    result = rotate_body_to_sensor(angular_velocity_body, orientation, misalignment)
    if with_bias:
        result = add_bias(result, bias)
    if with_noise:
        result = (
            add_gaussian_noise(result, noise_cholesky)
            if noise_draw is None
            else result + noise_cholesky @ noise_draw
        )
    return saturate_vector(result, saturation)


@njit(cache=True)
def scalar_sun_measurement(
    sun_inertial: np.ndarray,
    attitude: np.ndarray,
    orientation: np.ndarray,
    misalignment: np.ndarray,
    normal: np.ndarray,
    sensitivity: float,
    bias: float,
    noise_std: float,
    saturation: float,
    with_bias: bool,
    with_noise: bool,
    noise_draw: np.ndarray | None = None,
) -> float:
    result = coarse_sun_measurement(
        sun_inertial, attitude, orientation, misalignment, normal, sensitivity
    )
    if with_bias:
        result += bias
    if with_noise:
        result += noise_std * (
            standard_normals(np.uint64(0), 0, 0, 1)[0]
            if noise_draw is None
            else noise_draw[0]
        )
    return min(max(result, 0.0), saturation)


@njit(cache=True)
def fine_direction_measurement(
    direction_inertial: np.ndarray,
    attitude: np.ndarray,
    orientation: np.ndarray,
    misalignment: np.ndarray,
    bias: np.ndarray,
    noise_cholesky: np.ndarray,
    with_bias: bool,
    with_noise: bool,
    noise_draw: np.ndarray | None = None,
) -> np.ndarray:
    result = fine_sun_angles(direction_inertial, attitude, orientation, misalignment)
    if with_bias:
        result = add_bias(result, bias)
    if with_noise:
        result = (
            add_gaussian_noise(result, noise_cholesky)
            if noise_draw is None
            else result + noise_cholesky @ noise_draw
        )
    return result


@njit(cache=True)
def gnss_measurement(
    position_inertial: np.ndarray,
    velocity_inertial: np.ndarray,
    bias: np.ndarray,
    noise_cholesky: np.ndarray,
    with_bias: bool,
    with_noise: bool,
    noise_draw: np.ndarray | None = None,
) -> np.ndarray:
    result = np.concatenate((position_inertial, velocity_inertial))
    if with_bias:
        result = add_bias(result, bias)
    if with_noise:
        result = (
            add_gaussian_noise(result, noise_cholesky)
            if noise_draw is None
            else result + noise_cholesky @ noise_draw
        )
    return result


@njit(cache=True)
def star_tracker_sun_excluded(
    direction: np.ndarray,
    attitude: np.ndarray,
    orientation: np.ndarray,
    misalignment: np.ndarray,
    fov_half_angle: float,
) -> bool:
    """True while ``direction`` lies inside the forward exclusion cone."""
    v = rotate_inertial_to_sensor(direction, attitude, orientation, misalignment)
    return v[2] > 0.0 and np.arctan2(np.hypot(v[0], v[1]), v[2]) < fov_half_angle


@njit(cache=True)
def star_tracker_earth_excluded(
    earth: np.ndarray,
    attitude: np.ndarray,
    orientation: np.ndarray,
    misalignment: np.ndarray,
    earth_limb_margin: float,
) -> bool:
    """True while the boresight is within the margin of Earth's apparent disk.

    ``earth`` is the spacecraft-to-Earth-center vector in metres. A range that
    is nonfinite or at or below the spherical radius always excludes.
    """
    distance = np.sqrt(np.dot(earth, earth))
    if not np.isfinite(distance) or distance <= EARTH_REFERENCE_RADIUS_M:
        return True
    v = rotate_inertial_to_sensor(earth, attitude, orientation, misalignment)
    separation = np.arctan2(np.hypot(v[0], v[1]), v[2])
    radius = np.arcsin(EARTH_REFERENCE_RADIUS_M / distance)
    # Include a tangent ray despite roundoff after mounting rotations.
    return separation <= radius + earth_limb_margin + 1e-14


@njit(cache=True)
def star_tracker_measurement(
    attitude: np.ndarray,
    orientation: np.ndarray,
    misalignment: np.ndarray,
    noise_cholesky: np.ndarray,
    with_noise: bool,
    noise_draw: np.ndarray | None = None,
) -> np.ndarray:
    result = normalize_quaternion(
        multiply(misalignment, multiply(orientation, attitude))
    )
    if with_noise:
        noise_quaternion = small_rotation_noise_quaternion_from_cholesky(
            noise_cholesky, noise_draw
        )
        result = normalize_quaternion(multiply(noise_quaternion, result))
    return result


@njit(cache=True)
def small_rotation_noise_quaternion_from_cholesky(
    noise_cholesky: np.ndarray, noise_draw: np.ndarray | None = None
) -> np.ndarray:
    eta = noise_cholesky @ (
        standard_normals(np.uint64(0), 0, 0, 3) if noise_draw is None else noise_draw
    )
    q = np.empty(4)
    q[0] = 1.0
    q[1:4] = 0.5 * eta
    return normalize_quaternion(q)


@njit(cache=True)
def star_tracker_residual(
    measured_attitude: np.ndarray, estimated_attitude: np.ndarray
) -> np.ndarray:
    relative = normalize_quaternion(
        multiply(measured_attitude, conjugate(estimated_attitude))
    )
    if relative[0] < 0.0:
        relative = -relative
    return 2.0 * relative[1:4]


@njit(cache=True)
def star_tracker_mrp_jacobian(delta_mrp: np.ndarray) -> np.ndarray:
    square = np.dot(delta_mrp, delta_mrp)
    return (
        4.0
        / (1.0 + square) ** 2
        * ((1.0 + square) * np.eye(3) - 2.0 * np.outer(delta_mrp, delta_mrp))
    )


@njit(cache=True)
def star_tracker_information(
    noise_covariance: np.ndarray, orientation: np.ndarray, misalignment: np.ndarray
) -> np.ndarray:
    mounting = mounting_dcm(orientation, misalignment)
    return mounting.T @ np.linalg.solve(noise_covariance, mounting)


@njit(cache=True)
def magnetometer_information(
    field_inertial: np.ndarray,
    attitude: np.ndarray,
    orientation: np.ndarray,
    misalignment: np.ndarray,
    noise_covariance: np.ndarray,
    field_covariance: np.ndarray,
) -> np.ndarray:
    mounting = mounting_dcm(orientation, misalignment)
    q = attitude / np.sqrt(np.dot(attitude, attitude))
    body_rotation = quaternion_to_dcm(q)
    field = mounting @ (body_rotation @ field_inertial)
    covariance = (
        noise_covariance
        + mounting @ body_rotation @ field_covariance @ body_rotation.T @ mounting.T
    )
    cross = skew(field)
    return mounting.T @ cross.T @ np.linalg.solve(covariance, cross) @ mounting


@njit(cache=True)
def coarse_sun_available(
    sun_inertial: np.ndarray,
    attitude: np.ndarray,
    orientation: np.ndarray,
    misalignment: np.ndarray,
    normal: np.ndarray,
    fov_half_angle: float,
    enabled: bool,
    sun_visible: bool,
) -> bool:
    if not enabled or not sun_visible:
        return False
    sun_norm = np.sqrt(np.dot(sun_inertial, sun_inertial))
    if sun_norm <= 0.0:
        return False
    sun_body = sun_in_body(sun_inertial, attitude)
    normal_body = mounting_dcm(orientation, misalignment).T @ normal
    return np.dot(normal_body, sun_body) >= sun_norm * np.cos(fov_half_angle)


@njit(cache=True)
def coarse_sun_information(
    sun_inertial: np.ndarray,
    attitude: np.ndarray,
    orientation: np.ndarray,
    misalignment: np.ndarray,
    normal: np.ndarray,
    sensitivity: float,
    noise_variance: float,
) -> np.ndarray:
    sun_norm = np.sqrt(np.dot(sun_inertial, sun_inertial))
    if sun_norm <= 0.0:
        return np.zeros((3, 3))
    sun_body = sun_in_body(sun_inertial / sun_norm, attitude)
    normal_body = mounting_dcm(orientation, misalignment).T @ normal
    direction = np.cross(normal_body, sun_body)
    return (sensitivity**2 / noise_variance) * np.outer(direction, direction)


@njit(cache=True)
def sun_pair_scalar_measurement(
    sun_inertial: np.ndarray,
    attitude: np.ndarray,
    orientation: np.ndarray,
    misalignment: np.ndarray,
    axis: np.ndarray,
    sensitivity_positive: float,
    sensitivity_negative: float,
    bias: float,
    noise_std: float,
    with_bias: bool,
    with_noise: bool,
    noise_draw: np.ndarray | None = None,
) -> float:
    """Signed coarse Sun sensor pair reading; bias and noise are not clipped."""
    result = sun_pair_measurement(
        sun_inertial,
        attitude,
        orientation,
        misalignment,
        axis,
        sensitivity_positive,
        sensitivity_negative,
    )
    if with_bias:
        result += bias
    if with_noise:
        result += noise_std * (
            standard_normals(np.uint64(0), 0, 0, 1)[0]
            if noise_draw is None
            else noise_draw[0]
        )
    return result


@njit(cache=True)
def sun_pair_available(sun_inertial: np.ndarray, enabled: bool, sun_visible: bool) -> bool:
    """A pair sees the whole sphere: it reads whenever the Sun is visible."""
    return enabled and sun_visible and np.dot(sun_inertial, sun_inertial) > 0.0


@njit(cache=True)
def sun_pair_information(
    sun_inertial: np.ndarray,
    attitude: np.ndarray,
    orientation: np.ndarray,
    misalignment: np.ndarray,
    axis: np.ndarray,
    sensitivity_positive: float,
    sensitivity_negative: float,
    noise_variance: float,
) -> np.ndarray:
    """Attitude Fisher information k^2 / var (a x s)(a x s)^T of the lit hemisphere."""
    lit = (
        sun_pair_measurement(
            sun_inertial, attitude, orientation, misalignment, axis, 1.0, 1.0
        )
        > 0.0
    )
    return coarse_sun_information(
        sun_inertial,
        attitude,
        orientation,
        misalignment,
        axis,
        sensitivity_positive if lit else sensitivity_negative,
        noise_variance,
    )


@njit(cache=True)
def fine_direction_available(
    direction_inertial: np.ndarray,
    attitude: np.ndarray,
    orientation: np.ndarray,
    misalignment: np.ndarray,
    fov_half_angles: np.ndarray,
    enabled: bool,
    visible: bool,
) -> bool:
    if not enabled or not visible:
        return False
    angles = fine_sun_angles(direction_inertial, attitude, orientation, misalignment)
    return abs(angles[0]) <= fov_half_angles[0] and abs(angles[1]) <= fov_half_angles[1]


@njit(cache=True)
def fine_direction_angle_sigma(
    direction_inertial: np.ndarray,
    attitude: np.ndarray,
    orientation: np.ndarray,
    misalignment: np.ndarray,
    attitude_covariance: np.ndarray,
) -> np.ndarray:
    """One-sigma spread of the two predicted angles, to first order.

    ``attitude_covariance`` is the 3x3 covariance of the body-frame rotation
    vector error of ``attitude`` in rad^2.
    """
    s = rotate_inertial_to_sensor(direction_inertial, attitude, orientation, misalignment)
    norm = np.sqrt(np.dot(s, s))
    if norm == 0.0:
        return np.full(2, np.nan)
    s = s / norm
    # A body-frame rotation error e moves the sensor-frame direction by s x (C e).
    h = fine_sun_direction_jacobian(s) @ skew(s) @ mounting_dcm(orientation, misalignment)
    covariance = h @ np.ascontiguousarray(attitude_covariance) @ h.T
    return np.sqrt(np.array((max(covariance[0, 0], 0.0), max(covariance[1, 1], 0.0))))


@njit(cache=True)
def fine_direction_expected(
    direction_inertial: np.ndarray,
    attitude: np.ndarray,
    orientation: np.ndarray,
    misalignment: np.ndarray,
    fov_half_angles: np.ndarray,
    attitude_covariance: np.ndarray,
    margin_sigma: float,
    enabled: bool,
    visible: bool,
) -> bool:
    """Whether the estimate puts the target inside the FOV by ``margin_sigma`` sigma.

    When this is true and the sensor returns no reading, the silence
    contradicts the estimate.
    """
    if not enabled or not visible:
        return False
    angles = fine_sun_angles(direction_inertial, attitude, orientation, misalignment)
    sigma = fine_direction_angle_sigma(
        direction_inertial, attitude, orientation, misalignment, attitude_covariance
    )
    return bool(
        abs(angles[0]) + margin_sigma * sigma[0] <= fov_half_angles[0]
        and abs(angles[1]) + margin_sigma * sigma[1] <= fov_half_angles[1]
    )
