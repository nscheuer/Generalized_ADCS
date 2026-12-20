"""Cached Numba measurement kernels for use from sensor wrappers or a solver.

Callers supply the standard normal draw for each noisy measurement. The
sensor wrappers and simulation own the streams and advance them per sample.
"""

import numpy as np
from numba import njit

from GenADCS.backends.python.bias.bias import add_bias
from GenADCS.backends.python.helpers.math.rotations.mrp.kernels import mrp_to_quaternion
from GenADCS.backends.python.helpers.math.rotations.quaternion.algebra import (
    conjugate,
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
    coarse_sun_attitude_jacobian,
    coarse_sun_measurement,
    fine_sun_angles,
    fine_sun_direction_jacobian,
    mounting_dcm,
    rotate_body_to_sensor,
    rotate_inertial_to_sensor,
    sun_in_body,
)
from GenADCS.backends.python.helpers.math.vector import saturate_vector, skew
from GenADCS.backends.shared.earth_constants import EARTH_EQUATORIAL_RADIUS_M


# Spherical Earth of the limb rule: the WGS 84 semi-major axis, the same radius as
# ``Earth().reference_radius``. It is deliberately not the gravity-field reference
# radius (6378136.3 m of EGM2008), which only scales the zonal coefficients.
EARTH_LIMB_RADIUS_M = EARTH_EQUATORIAL_RADIUS_M


@njit(cache=True, nogil=True)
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
        if noise_draw is None:
            raise ValueError("Magnetometer/Accelerometer requires noise_draw when noise is enabled")
        result = result + np.ascontiguousarray(noise_cholesky) @ noise_draw
    return saturate_vector(result, saturation)


@njit(cache=True, nogil=True)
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
        if noise_draw is None:
            raise ValueError("Gyroscope requires noise_draw when noise is enabled")
        result = result + np.ascontiguousarray(noise_cholesky) @ noise_draw
    return saturate_vector(result, saturation)


@njit(cache=True, nogil=True)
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
    earthshine: float = 0.0,
    half_angle: float = 0.5 * np.pi,
) -> float:
    """Coarse Sun reading; ``earthshine`` adds before bias, noise and clamping."""
    result = coarse_sun_measurement(
        sun_inertial, attitude, orientation, misalignment, normal, sensitivity, half_angle
    )
    if earthshine != 0.0:
        result += earthshine
    if with_bias:
        result += bias
    if with_noise:
        if noise_draw is None:
            raise ValueError("CoarseSunSensor requires noise_draw when noise is enabled")
        result += noise_std * noise_draw[0]
    return min(max(result, 0.0), saturation)


@njit(cache=True, nogil=True)
def earthshine_scale(
    sun_from_earth: np.ndarray,
    position: np.ndarray,
    albedo: float,
    earth_radius: float,
) -> float:
    r"""Attitude-free earthshine factor :math:`a (R/|r|)^2 \max(\hat r\cdot\hat s_\oplus, 0)`.

    ``sun_from_earth`` is the Sun position from the Earth's centre and
    ``position`` the satellite position, both inertial. The last factor is the
    solar elevation at the sub-satellite point, so the term is zero over the
    night side. Lambertian Earth seen as a point at the sub-satellite point,
    as in GenADCS 0.2.2; Bhanderi and Bak (2005, doi:10.2514/6.2005-6465)
    give the full disc-integrated model this approximates.
    """
    radius = np.sqrt(np.dot(position, position))
    sun_norm = np.sqrt(np.dot(sun_from_earth, sun_from_earth))
    if albedo == 0.0 or radius <= 0.0 or sun_norm <= 0.0:
        return 0.0
    elevation = max(np.dot(position, sun_from_earth) / (radius * sun_norm), 0.0)
    return albedo * (earth_radius / radius) ** 2 * elevation


@njit(cache=True, nogil=True)
def earthshine_measurement(
    sun_from_earth: np.ndarray,
    position: np.ndarray,
    attitude: np.ndarray,
    orientation: np.ndarray,
    misalignment: np.ndarray,
    normal: np.ndarray,
    sensitivity: float,
    albedo: float,
    earth_radius: float,
    half_angle: float = 0.5 * np.pi,
) -> float:
    """Earthshine reading of one photodiode: the factor times its cosine to nadir."""
    factor = earthshine_scale(sun_from_earth, position, albedo, earth_radius)
    if factor == 0.0:
        return 0.0
    return factor * coarse_sun_measurement(
        -position, attitude, orientation, misalignment, normal, sensitivity, half_angle
    )


@njit(cache=True, nogil=True)
def earthshine_attitude_jacobian(
    sun_from_earth: np.ndarray,
    position: np.ndarray,
    attitude: np.ndarray,
    orientation: np.ndarray,
    misalignment: np.ndarray,
    normal: np.ndarray,
    sensitivity: float,
    albedo: float,
    earth_radius: float,
    parameter: np.ndarray,
    kind: int,
    half_angle: float = 0.5 * np.pi,
) -> np.ndarray:
    """Attitude Jacobian of :func:`earthshine_measurement`; zero unless facing the Earth.

    Only the nadir direction depends on attitude, so this is the factor times
    the cosine-law Jacobian with nadir as the direction (kind: 0 quaternion,
    1 MRP, 2 angle vector).
    """
    factor = earthshine_scale(sun_from_earth, position, albedo, earth_radius)
    if factor == 0.0:
        return np.zeros(3)
    # Test visibility at the same left perturbation used by the Jacobian.
    if kind == 0:
        delta = parameter
    elif kind == 1:
        delta = mrp_to_quaternion(parameter)
    else:
        delta = rotation_vector_to_quaternion(parameter)
    if (
        coarse_sun_measurement(
            -position,
            multiply(delta, attitude),
            orientation,
            misalignment,
            normal,
            sensitivity,
            half_angle,
        )
        <= 0.0
    ):
        return np.zeros(3)
    return factor * coarse_sun_attitude_jacobian(
        -position,
        attitude,
        orientation,
        misalignment,
        normal,
        sensitivity,
        parameter,
        kind,
        half_angle,
    )


@njit(cache=True, nogil=True)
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
        if noise_draw is None:
            raise ValueError(
                "FineSunSensor/FineEarthSensor requires noise_draw when noise is enabled"
            )
        result = result + np.ascontiguousarray(noise_cholesky) @ noise_draw
    return result


@njit(cache=True, nogil=True)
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
        if noise_draw is None:
            raise ValueError("GNSS requires noise_draw when noise is enabled")
        result = result + np.ascontiguousarray(noise_cholesky) @ noise_draw
    return result


@njit(cache=True, nogil=True)
def star_tracker_sun_excluded(
    direction: np.ndarray,
    attitude: np.ndarray,
    orientation: np.ndarray,
    misalignment: np.ndarray,
    fov_half_angle: float,
) -> bool:
    """Exclude the Sun strictly inside the +Z cone, even beyond 90 degrees."""
    if direction[0] == 0.0 and direction[1] == 0.0 and direction[2] == 0.0:
        return False
    v = rotate_inertial_to_sensor(direction, attitude, orientation, misalignment)
    return np.arctan2(np.hypot(v[0], v[1]), v[2]) < fov_half_angle


@njit(cache=True, nogil=True)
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
    if not np.isfinite(distance) or distance <= EARTH_LIMB_RADIUS_M:
        return True
    v = rotate_inertial_to_sensor(earth, attitude, orientation, misalignment)
    separation = np.arctan2(np.hypot(v[0], v[1]), v[2])
    radius = np.arcsin(EARTH_LIMB_RADIUS_M / distance)
    # Include a tangent ray despite roundoff after mounting rotations.
    return separation <= radius + earth_limb_margin + 1e-14


@njit(cache=True, nogil=True)
def star_tracker_measurement(
    attitude: np.ndarray,
    orientation: np.ndarray,
    misalignment: np.ndarray,
    noise_cholesky: np.ndarray,
    with_noise: bool,
    noise_draw: np.ndarray | None = None,
) -> np.ndarray:
    result = normalize_quaternion(multiply(misalignment, multiply(orientation, attitude)))
    if with_noise:
        if noise_draw is None:
            raise ValueError("AutonomousStarTracker requires noise_draw when noise is enabled")
        noise_quaternion = small_rotation_noise_quaternion_from_cholesky(noise_cholesky, noise_draw)
        result = normalize_quaternion(multiply(noise_quaternion, result))
    return result


@njit(cache=True, nogil=True)
def small_rotation_noise_quaternion_from_cholesky(
    noise_cholesky: np.ndarray, noise_draw: np.ndarray | None = None
) -> np.ndarray:
    if noise_draw is None:
        raise ValueError(
            "AutonomousStarTracker rotation noise requires noise_draw when noise is enabled"
        )
    eta = np.ascontiguousarray(noise_cholesky) @ noise_draw
    q = np.empty(4)
    q[0] = 1.0
    q[1:4] = 0.5 * eta
    return normalize_quaternion(q)


@njit(cache=True, nogil=True)
def star_tracker_residual(
    measured_attitude: np.ndarray, estimated_attitude: np.ndarray
) -> np.ndarray:
    relative = normalize_quaternion(
        multiply(measured_attitude, conjugate(estimated_attitude))
    )
    if relative[0] < 0.0:
        relative = -relative
    return 2.0 * relative[1:4]


@njit(cache=True, nogil=True)
def star_tracker_mrp_jacobian(delta_mrp: np.ndarray) -> np.ndarray:
    square = np.dot(delta_mrp, delta_mrp)
    return (
        4.0
        / (1.0 + square) ** 2
        * ((1.0 + square) * np.eye(3) - 2.0 * np.outer(delta_mrp, delta_mrp))
    )


@njit(cache=True, nogil=True)
def star_tracker_information(
    noise_covariance: np.ndarray, orientation: np.ndarray, misalignment: np.ndarray
) -> np.ndarray:
    mounting = mounting_dcm(orientation, misalignment)
    return mounting.T @ np.linalg.solve(noise_covariance, mounting)


@njit(cache=True, nogil=True)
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


@njit(cache=True, nogil=True)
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


@njit(cache=True, nogil=True)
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


@njit(cache=True, nogil=True)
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


@njit(cache=True, nogil=True)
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


@njit(cache=True, nogil=True)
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
