"""Compiled rotation and measurement geometry kernels shared by sensors.

The body-to-sensor rotation applies orientation first, then misalignment.
See docs/source/CONVENTIONS.md.
"""

import numpy as np
from numba import njit

from GenADCS.backends.python.helpers.random.philox import standard_normals

from ..vector import skew
from .mrp.kernels import mrp_to_quaternion
from .quaternion.algebra import multiply, normalize_quaternion
from .quaternion.conversions import quaternion_to_dcm
from .quaternion.interpolation import rotation_vector_to_quaternion

DEFAULT_SEED = np.uint64(0)


@njit(cache=True, nogil=True)
def mounting_dcm(orientation: np.ndarray, misalignment: np.ndarray) -> np.ndarray:
    return quaternion_to_dcm(multiply(misalignment, orientation))


@njit(cache=True, nogil=True)
def rotate_inertial_to_sensor(vector_inertial: np.ndarray, attitude: np.ndarray, orientation: np.ndarray, misalignment: np.ndarray) -> np.ndarray:
    q = attitude / np.sqrt(np.dot(attitude, attitude))
    return mounting_dcm(orientation, misalignment) @ (
        quaternion_to_dcm(q) @ vector_inertial
    )


@njit(cache=True, nogil=True)
def rotate_body_to_sensor(vector_body: np.ndarray, orientation: np.ndarray, misalignment: np.ndarray) -> np.ndarray:
    return mounting_dcm(orientation, misalignment) @ vector_body


@njit(cache=True, nogil=True)
def attitude_vector_jacobian_quaternion(vector: np.ndarray, delta_q: np.ndarray) -> np.ndarray:
    q = delta_q / np.sqrt(np.dot(delta_q, delta_q))
    rotated = quaternion_to_dcm(q) @ vector
    v = q[1:4]
    return -2.0 * skew(rotated) @ (q[0] * np.eye(3) + skew(v) + np.outer(v, v) / q[0])


@njit(cache=True, nogil=True)
def attitude_vector_jacobian_mrp(vector: np.ndarray, delta_mrp: np.ndarray) -> np.ndarray:
    square = np.dot(delta_mrp, delta_mrp)
    rotated = quaternion_to_dcm(mrp_to_quaternion(delta_mrp)) @ vector
    matrix = (
        (1.0 - square) * np.eye(3)
        + 2.0 * skew(delta_mrp)
        + 2.0 * np.outer(delta_mrp, delta_mrp)
    )
    return -4.0 / (1.0 + square) ** 2 * skew(rotated) @ matrix


@njit(cache=True, nogil=True)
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


@njit(cache=True, nogil=True)
def so3_left_jacobian_inverse(vector: np.ndarray) -> np.ndarray:
    r"""Inverse of :func:`so3_left_jacobian`: ``I - [v x] / 2 + c [v x]^2``.

    ``c = 1 / t^2 - (1 + cos t) / (2 t sin t)`` with ``t = |v|``. It is the
    derivative of ``Log`` under a left perturbation:
    ``Log(Exp(d) Exp(v)) = v + J_l(v)^-1 d`` to first order. The right
    form is ``J_r(v)^-1 = J_l(-v)^-1``. Below 1e-2 rad the series
    ``1/12 + t^2/720 + t^4/30240`` is used (next term under 1e-18); the
    closed form cancels there. Singular at ``t = 2 pi``; finite up to pi,
    which is as far as a rotation vector from ``Log`` goes.
    """
    angle = np.sqrt(np.dot(vector, vector))
    cross = skew(vector)
    if angle < 1e-2:
        square = angle * angle
        c = 1.0 / 12.0 + square / 720.0 + square * square / 30240.0
    else:
        c = 1.0 / angle**2 - (1.0 + np.cos(angle)) / (2.0 * angle * np.sin(angle))
    return np.eye(3) - 0.5 * cross + c * (cross @ cross)


@njit(cache=True, nogil=True)
def quaternion_error_jacobian(q: np.ndarray) -> np.ndarray:
    r"""Left rotation vector of a change in the four raw components of ``q``.

    The 3x4 matrix ``2 [-v | w I + [v x]] / |q|`` of the unit quaternion
    ``(w, v) = q / |q|``: a change ``dq`` normalises to ``Exp(e) * q / |q|``
    with ``e`` this matrix times ``dq``, to first order. It annihilates
    ``q``, so it includes the normalisation. A seven-state Jacobian in the
    raw components is the left-error Jacobian times this matrix.
    """
    norm = np.sqrt(np.dot(q, q))
    w = q[0] / norm
    v = q[1:4] / norm
    result = np.empty((3, 4))
    result[:, 0] = -2.0 * v / norm
    result[:, 1:] = 2.0 * (w * np.eye(3) + skew(v)) / norm
    return result


@njit(cache=True, nogil=True)
def attitude_vector_jacobian_angle(vector: np.ndarray, delta_angle: np.ndarray) -> np.ndarray:
    rotated = quaternion_to_dcm(rotation_vector_to_quaternion(delta_angle)) @ vector
    return -skew(rotated) @ so3_left_jacobian(delta_angle)


@njit(cache=True, nogil=True)
def star_tracker_angle_jacobian(delta_angle: np.ndarray) -> np.ndarray:
    angle = np.sqrt(np.dot(delta_angle, delta_angle))
    if angle < 1e-7:
        a = 1.0 - angle * angle / 24.0
        b = -1.0 / 12.0 + angle * angle / 480.0
    else:
        a = 2.0 * np.sin(angle / 2.0) / angle
        b = np.cos(angle / 2.0) / angle**2 - 2.0 * np.sin(angle / 2.0) / angle**3
    return a * np.eye(3) + b * np.outer(delta_angle, delta_angle)


@njit(cache=True, nogil=True)
def small_rotation_noise_quaternion(covariance: np.ndarray, seed: int = 0, tick: int = 0) -> np.ndarray:
    """Sample a small rotation vector from covariance and return its quaternion."""
    eta = np.linalg.cholesky(covariance) @ standard_normals(seed, tick, 0, 3)
    return normalize_quaternion(np.concatenate((np.ones(1), 0.5 * eta)))


@njit(cache=True, nogil=True)
def outside_coarse_cone(cosine: float, half_angle: float) -> bool:
    """A zero angle in an unconfigured filter slot means no extra baffle."""
    return 0.0 < half_angle < 0.5 * np.pi and cosine < np.cos(half_angle)


@njit(cache=True, nogil=True)
def coarse_sun_measurement(
    sun_inertial: np.ndarray,
    attitude: np.ndarray,
    orientation: np.ndarray,
    misalignment: np.ndarray,
    normal: np.ndarray,
    sensitivity: float,
    half_angle: float = 0.5 * np.pi,
) -> float:
    sun_norm = np.sqrt(np.dot(sun_inertial, sun_inertial))
    if sun_norm <= 0.0:
        return 0.0
    sun_body = sun_in_body(sun_inertial, attitude)
    normal_body = mounting_dcm(orientation, misalignment).T @ normal
    cosine = np.dot(normal_body, sun_body) / sun_norm
    return 0.0 if outside_coarse_cone(cosine, half_angle) else sensitivity * max(0.0, cosine)


@njit(cache=True, nogil=True)
def sun_in_body(sun_inertial: np.ndarray, attitude: np.ndarray) -> np.ndarray:
    """Rotate an inertial Sun vector into body coordinates."""
    q = attitude / np.sqrt(np.dot(attitude, attitude))
    return quaternion_to_dcm(q) @ sun_inertial


@njit(cache=True, nogil=True)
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


@njit(cache=True, nogil=True)
def coarse_sun_attitude_jacobian(
    sun_inertial: np.ndarray,
    attitude: np.ndarray,
    orientation: np.ndarray,
    misalignment: np.ndarray,
    normal: np.ndarray,
    sensitivity: float,
    parameter: np.ndarray,
    kind: int,
    half_angle: float = 0.5 * np.pi,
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
    # The direct response is flat behind the sensor. At grazing incidence
    # retain the one-sided slope from the illuminated side.
    cosine = np.dot(normal_body, sun)
    if cosine < 0.0 or outside_coarse_cone(cosine, half_angle):
        return np.zeros(3)
    return sensitivity * normal_body @ right


@njit(cache=True, nogil=True)
def fine_sun_angles(sun_inertial: np.ndarray, attitude: np.ndarray, orientation: np.ndarray, misalignment: np.ndarray) -> np.ndarray:
    s = rotate_inertial_to_sensor(sun_inertial, attitude, orientation, misalignment)
    return np.array((np.arctan2(s[0], s[2]), np.arctan2(s[1], s[2])))


@njit(cache=True, nogil=True)
def fine_sun_direction_jacobian(sensor_vector: np.ndarray) -> np.ndarray:
    x, y, z = sensor_vector
    xden = x * x + z * z
    yden = y * y + z * z
    result = np.zeros((2, 3))
    result[0, 0], result[0, 2] = z / xden, -x / xden
    result[1, 1], result[1, 2] = z / yden, -y / yden
    return result


@njit(cache=True, nogil=True)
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


@njit(cache=True, nogil=True)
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


@njit(cache=True, nogil=True)
def mounted_vector_attitude_jacobian(
    vector_inertial: np.ndarray, attitude: np.ndarray, orientation: np.ndarray, misalignment: np.ndarray, parameter: np.ndarray, kind: int
) -> np.ndarray:
    """Jacobian of a mounted three-axis vector measurement for a body-frame attitude error.

    The measurement is ``M R(delta) R(q) v`` with mounting ``M`` and attitude
    ``q``; the derivative is taken in the error ``delta`` (kind: 0 quaternion
    vector part, 1 MRP, 2 angle vector), as for the Sun and Earth sensors.
    """
    vector_body = sun_in_body(vector_inertial, attitude)
    mounting = mounting_dcm(orientation, misalignment)
    if kind == 0:
        return mounting @ attitude_vector_jacobian_quaternion(vector_body, parameter)
    if kind == 1:
        return mounting @ attitude_vector_jacobian_mrp(vector_body, parameter)
    return mounting @ attitude_vector_jacobian_angle(vector_body, parameter)
