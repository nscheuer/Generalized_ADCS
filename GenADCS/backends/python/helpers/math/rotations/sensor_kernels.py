"""Compiled rotation and measurement geometry kernels shared by sensors."""

import numpy as np
from numba import njit

from GenADCS.backends.python.helpers.random.philox import standard_normals

from ..vector import skew
from .mrp.kernels import mrp_to_quaternion
from .quaternion.algebra import multiply, normalize_quaternion
from .quaternion.conversions import quaternion_to_dcm
from .quaternion.interpolation import rotation_vector_to_quaternion

DEFAULT_SEED = np.uint64(0)


@njit(cache=True)
def mounting_dcm(orientation: np.ndarray, misalignment: np.ndarray) -> np.ndarray:
    return quaternion_to_dcm(multiply(misalignment, orientation))


@njit(cache=True)
def rotate_inertial_to_sensor(vector_inertial: np.ndarray, attitude: np.ndarray, orientation: np.ndarray, misalignment: np.ndarray) -> np.ndarray:
    q = attitude / np.sqrt(np.dot(attitude, attitude))
    return mounting_dcm(orientation, misalignment) @ (
        quaternion_to_dcm(q) @ vector_inertial
    )


@njit(cache=True)
def rotate_body_to_sensor(vector_body: np.ndarray, orientation: np.ndarray, misalignment: np.ndarray) -> np.ndarray:
    return mounting_dcm(orientation, misalignment) @ vector_body


@njit(cache=True)
def attitude_vector_jacobian_quaternion(vector: np.ndarray, delta_q: np.ndarray) -> np.ndarray:
    q = delta_q / np.sqrt(np.dot(delta_q, delta_q))
    rotated = quaternion_to_dcm(q) @ vector
    v = q[1:4]
    return -2.0 * skew(rotated) @ (q[0] * np.eye(3) + skew(v) + np.outer(v, v) / q[0])


@njit(cache=True)
def attitude_vector_jacobian_mrp(vector: np.ndarray, delta_mrp: np.ndarray) -> np.ndarray:
    square = np.dot(delta_mrp, delta_mrp)
    rotated = quaternion_to_dcm(mrp_to_quaternion(delta_mrp)) @ vector
    matrix = (
        (1.0 - square) * np.eye(3)
        + 2.0 * skew(delta_mrp)
        + 2.0 * np.outer(delta_mrp, delta_mrp)
    )
    return -4.0 / (1.0 + square) ** 2 * skew(rotated) @ matrix


@njit(cache=True)
def so3_left_jacobian(vector: np.ndarray) -> np.ndarray:
    angle = np.sqrt(np.dot(vector, vector))
    cross = skew(vector)
    if angle < 1e-5:
        a = 0.5 - angle * angle / 24.0
        b = 1.0 / 6.0 - angle * angle / 120.0
    else:
        a = (1.0 - np.cos(angle)) / angle**2
        b = (angle - np.sin(angle)) / angle**3
    return np.eye(3) + a * cross + b * (cross @ cross)


@njit(cache=True)
def attitude_vector_jacobian_angle(vector: np.ndarray, delta_angle: np.ndarray) -> np.ndarray:
    rotated = quaternion_to_dcm(rotation_vector_to_quaternion(delta_angle)) @ vector
    return -skew(rotated) @ so3_left_jacobian(delta_angle)


@njit(cache=True)
def star_tracker_angle_jacobian(delta_angle: np.ndarray) -> np.ndarray:
    angle = np.sqrt(np.dot(delta_angle, delta_angle))
    if angle < 1e-7:
        a = 1.0 - angle * angle / 24.0
        b = -1.0 / 12.0 + angle * angle / 480.0
    else:
        a = 2.0 * np.sin(angle / 2.0) / angle
        b = np.cos(angle / 2.0) / angle**2 - 2.0 * np.sin(angle / 2.0) / angle**3
    return a * np.eye(3) + b * np.outer(delta_angle, delta_angle)


@njit(cache=True)
def small_rotation_noise_quaternion(covariance: np.ndarray, seed: int = 0, tick: int = 0) -> np.ndarray:
    """Sample a small rotation vector from covariance and return its quaternion."""
    eta = np.linalg.cholesky(covariance) @ standard_normals(seed, tick, 0, 3)
    return normalize_quaternion(np.concatenate((np.ones(1), 0.5 * eta)))


@njit(cache=True)
def coarse_sun_measurement(
    sun_inertial: np.ndarray, attitude: np.ndarray, orientation: np.ndarray, misalignment: np.ndarray, normal: np.ndarray, sensitivity: float
) -> float:
    sun_norm = np.sqrt(np.dot(sun_inertial, sun_inertial))
    if sun_norm <= 0.0:
        return 0.0
    sun_body = sun_in_body(sun_inertial, attitude)
    normal_body = mounting_dcm(orientation, misalignment).T @ normal
    return sensitivity * max(0.0, np.dot(normal_body, sun_body) / sun_norm)


@njit(cache=True)
def sun_in_body(sun_inertial: np.ndarray, attitude: np.ndarray) -> np.ndarray:
    """Rotate an inertial Sun vector into body coordinates."""
    q = attitude / np.sqrt(np.dot(attitude, attitude))
    return quaternion_to_dcm(q) @ sun_inertial


@njit(cache=True)
def scalar_measurement_angle_jacobian(angle: np.ndarray) -> np.ndarray:
    """SO(3) angle-vector Jacobian used for scalar attitude measurements."""
    magnitude = np.sqrt(np.dot(angle, angle))
    cross = skew(angle)
    if magnitude < 1e-5:
        a = 0.5 - magnitude * magnitude / 24.0
        b = 1.0 / 6.0 - magnitude * magnitude / 120.0
    else:
        a = (1.0 - np.cos(magnitude)) / magnitude**2
        b = (magnitude - np.sin(magnitude)) / magnitude**3
    return np.eye(3) + a * cross + b * (cross @ cross)


@njit(cache=True)
def coarse_sun_attitude_jacobian(
    sun_inertial: np.ndarray,
    attitude: np.ndarray,
    orientation: np.ndarray,
    misalignment: np.ndarray,
    normal: np.ndarray,
    sensitivity: float,
    parameter: np.ndarray,
    kind: int,
) -> np.ndarray:
    """Scalar sun-angle Jacobian; kind: 0 quaternion, 1 MRP, 2 angle vector."""
    sun_norm = np.sqrt(np.dot(sun_inertial, sun_inertial))
    if sun_norm <= 0.0:
        return np.zeros(3)
    q = attitude / np.sqrt(np.dot(attitude, attitude))
    sun_body = sun_in_body(sun_inertial / sun_norm, q)
    normal_body = mounting_dcm(orientation, misalignment).T @ normal
    if kind == 0:
        qd = parameter / np.sqrt(np.dot(parameter, parameter))
        sun = quaternion_to_dcm(qd) @ sun_body
        v = qd[1:4]
        right = (
            -2.0 * skew(sun) @ (qd[0] * np.eye(3) + skew(v) + np.outer(v, v) / qd[0])
        )
    elif kind == 1:
        square = np.dot(parameter, parameter)
        sun = quaternion_to_dcm(mrp_to_quaternion(parameter)) @ sun_body
        matrix = (
            (1.0 - square) * np.eye(3)
            + 2.0 * skew(parameter)
            + 2.0 * np.outer(parameter, parameter)
        )
        right = -4.0 / (1.0 + square) ** 2 * skew(sun) @ matrix
    else:
        sun = quaternion_to_dcm(rotation_vector_to_quaternion(parameter)) @ sun_body
        right = -skew(sun) @ so3_left_jacobian(parameter)
    return sensitivity * normal_body @ right


@njit(cache=True)
def sun_pair_measurement(
    sun_inertial: np.ndarray,
    attitude: np.ndarray,
    orientation: np.ndarray,
    misalignment: np.ndarray,
    axis: np.ndarray,
    sensitivity_positive: float,
    sensitivity_negative: float,
) -> float:
    """Signed cosine law of two opposed coarse Sun sensors along ``axis``.

    The reading is ``k * a . s`` with ``s`` the unit Sun direction in body axes
    and ``k`` the gain of the lit hemisphere (``sensitivity_positive`` when
    ``a . s > 0``, otherwise ``sensitivity_negative``). There is no clipping.
    Cosine-law photodiodes: Markley and Crassidis, *Fundamentals of Spacecraft
    Attitude Determination and Control*, Springer, 2014, Ch. 4,
    doi:10.1007/978-1-4939-0802-8.
    """
    sun_norm = np.sqrt(np.dot(sun_inertial, sun_inertial))
    if sun_norm <= 0.0:
        return 0.0
    sun_body = sun_in_body(sun_inertial, attitude)
    axis_body = mounting_dcm(orientation, misalignment).T @ axis
    projection = np.dot(axis_body, sun_body) / sun_norm
    gain = sensitivity_positive if projection > 0.0 else sensitivity_negative
    return gain * projection


@njit(cache=True)
def sun_pair_attitude_jacobian(
    sun_inertial: np.ndarray,
    attitude: np.ndarray,
    orientation: np.ndarray,
    misalignment: np.ndarray,
    axis: np.ndarray,
    sensitivity_positive: float,
    sensitivity_negative: float,
    parameter: np.ndarray,
    kind: int,
) -> np.ndarray:
    """Jacobian of :func:`sun_pair_measurement`; kind: 0 quaternion, 1 MRP, 2 angle.

    The gain of the hemisphere lit at the perturbed attitude is held constant.
    """
    sun_norm = np.sqrt(np.dot(sun_inertial, sun_inertial))
    if sun_norm <= 0.0:
        return np.zeros(3)
    sun_body = sun_in_body(sun_inertial / sun_norm, attitude)
    if kind == 0:
        perturbation = quaternion_to_dcm(
            parameter / np.sqrt(np.dot(parameter, parameter))
        )
    elif kind == 1:
        perturbation = quaternion_to_dcm(mrp_to_quaternion(parameter))
    else:
        perturbation = quaternion_to_dcm(rotation_vector_to_quaternion(parameter))
    axis_body = mounting_dcm(orientation, misalignment).T @ axis
    lit = np.dot(axis_body, perturbation @ sun_body) > 0.0
    return coarse_sun_attitude_jacobian(
        sun_inertial,
        attitude,
        orientation,
        misalignment,
        axis,
        sensitivity_positive if lit else sensitivity_negative,
        parameter,
        kind,
    )


@njit(cache=True)
def fine_sun_angles(sun_inertial: np.ndarray, attitude: np.ndarray, orientation: np.ndarray, misalignment: np.ndarray) -> np.ndarray:
    s = rotate_inertial_to_sensor(sun_inertial, attitude, orientation, misalignment)
    return np.array((np.arctan2(s[0], s[2]), np.arctan2(s[1], s[2])))


@njit(cache=True)
def fine_sun_direction_jacobian(sensor_vector: np.ndarray) -> np.ndarray:
    x, y, z = sensor_vector
    xden = x * x + z * z
    yden = y * y + z * z
    result = np.zeros((2, 3))
    result[0, 0], result[0, 2] = z / xden, -x / xden
    result[1, 1], result[1, 2] = z / yden, -y / yden
    return result


@njit(cache=True)
def fine_sun_attitude_jacobian(
    sun_inertial: np.ndarray, attitude: np.ndarray, orientation: np.ndarray, misalignment: np.ndarray, parameter: np.ndarray, kind: int
) -> np.ndarray:
    sun_body = sun_in_body(sun_inertial, attitude)
    mounting = mounting_dcm(orientation, misalignment)
    if kind == 0:
        q = parameter / np.sqrt(np.dot(parameter, parameter))
        perturbed_body = quaternion_to_dcm(q) @ sun_body
        direction_jac = attitude_vector_jacobian_quaternion(sun_body, parameter)
    elif kind == 1:
        perturbed_body = quaternion_to_dcm(mrp_to_quaternion(parameter)) @ sun_body
        direction_jac = attitude_vector_jacobian_mrp(sun_body, parameter)
    else:
        perturbed_body = (
            quaternion_to_dcm(rotation_vector_to_quaternion(parameter)) @ sun_body
        )
        direction_jac = attitude_vector_jacobian_angle(sun_body, parameter)
    return (
        fine_sun_direction_jacobian(mounting @ perturbed_body)
        @ mounting
        @ direction_jac
    )


@njit(cache=True)
def fine_sun_fisher_information(angles: np.ndarray, covariance: np.ndarray, orientation: np.ndarray, misalignment: np.ndarray) -> np.ndarray:
    alpha, beta = angles
    u, v = np.tan(alpha), np.tan(beta)
    k = np.array(
        (
            (-u * v / (1.0 + u * u), 1.0, -v / (1.0 + u * u)),
            (-1.0, u * v / (1.0 + v * v), u / (1.0 + v * v)),
        )
    )
    mounting = mounting_dcm(orientation, misalignment)
    return mounting.T @ k.T @ np.linalg.solve(covariance, k) @ mounting
