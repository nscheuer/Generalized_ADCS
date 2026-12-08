"""Shared conversions for the satellite factory presets.

The presets build configuration objects only, once, before a simulation runs,
so these helpers are plain NumPy rather than compiled kernels.
"""

from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from GenADCS.backends.python.bias import Bias

IDENTITY_QUATERNION = np.array([1.0, 0.0, 0.0, 0.0])
DEG2RAD = np.pi / 180.0
ARCSEC2RAD = np.pi / (180.0 * 3600.0)

# GenADCS 0.2.2 sensors had no saturation. 3.0 sensors require a positive
# saturation value, so the presets use limits far above any reading they can
# produce: 1e-3 T is about fifteen times Earth's strongest surface field, and
# 10 rad/s is about 573 deg/s.
MAGNETOMETER_SATURATION = 1.0e-3
GYROSCOPE_SATURATION = 10.0
STAR_TRACKER_SATURATION = 1.0
# Coarse Sun sensors clip at ``saturation_value``; twice the sensitivity keeps
# the bias and noise of a fully lit diode unclipped.
SUN_SENSOR_SATURATION_FACTOR = 2.0

RandomSource = np.random.Generator | int | None


def generator(rng: RandomSource) -> np.random.Generator:
    """Return ``rng`` if it is a Generator, else a new one seeded with it."""
    return np.random.default_rng(rng)


def random_unit_vector(rng: np.random.Generator, n: int) -> np.ndarray:
    """Unit vector with normally drawn components, as 0.2.2's ``random_n_unit_vec``."""
    draw = rng.standard_normal(n)
    return draw / np.linalg.norm(draw)


def axes_from_az_el_deg(az_el_deg: ArrayLike) -> np.ndarray:
    r"""Convert rows of azimuth/elevation in degrees to body unit vectors.

    :math:`(\cos e \cos a, \cos e \sin a, \sin e)`, as 0.2.2's
    ``math_helpers.axes_from_az_el_deg``.
    """
    angles = np.deg2rad(np.atleast_2d(np.asarray(az_el_deg, dtype=float)))
    if angles.ndim != 2 or angles.shape[1] != 2:
        raise ValueError("az_el_deg must have rows of (azimuth, elevation)")
    az, el = angles[:, 0], angles[:, 1]
    return np.column_stack((np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)))


def triad_mountings(axes: ArrayLike) -> list[np.ndarray]:
    """Body-to-sensor quaternions for the three-axis sensors given by ``axes``.

    ``axes`` stacks 0.2.2 single-axis channels as rows, three per sensor. Each
    block of three rows must be a right-handed orthonormal triad: its rows are
    the sensor x, y and z axes in body coordinates, so the block is the
    body-to-sensor rotation matrix. The result is scalar-first (3.0).
    """
    rows = np.asarray(axes, dtype=float)
    if rows.ndim != 2 or rows.shape[1] != 3 or rows.shape[0] == 0 or rows.shape[0] % 3:
        raise ValueError("axes must stack whole triads: an array of shape (3k, 3)")
    mountings = []
    for start in range(0, rows.shape[0], 3):
        matrix = rows[start : start + 3]
        if not (
            np.allclose(matrix @ matrix.T, np.eye(3), atol=1e-9)
            and np.linalg.det(matrix) > 0.0
        ):
            raise ValueError(
                "each block of three axes must be a right-handed orthonormal triad"
            )
        mountings.append(dcm_to_quaternion(matrix))
    return mountings


def dcm_to_quaternion(matrix: np.ndarray) -> np.ndarray:
    """Scalar-first unit quaternion q with ``R(q) = matrix`` and ``q[0] >= 0``."""
    m = np.asarray(matrix, dtype=float)
    trace = np.trace(m)
    if trace > 0.0:
        s = 2.0 * np.sqrt(trace + 1.0)
        q = np.array(
            [0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s]
        )
    elif m[0, 0] >= m[1, 1] and m[0, 0] >= m[2, 2]:
        s = 2.0 * np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2])
        q = np.array(
            [(m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s]
        )
    elif m[1, 1] >= m[2, 2]:
        s = 2.0 * np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2])
        q = np.array(
            [(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s]
        )
    else:
        s = 2.0 * np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1])
        q = np.array(
            [(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s]
        )
    q /= np.linalg.norm(q)
    return -q if q[0] < 0.0 else q


def boresight_mounting(boresight: ArrayLike) -> np.ndarray:
    """Shortest-arc body-to-sensor quaternion that turns ``boresight`` onto sensor +Z.

    3.0 sensors look along their own +Z axis and take a scalar-first
    body-to-sensor quaternion (the conjugate of 0.2.2's convention). A
    boresight along body -Z is turned by 180 degrees about body X.
    """
    b = np.asarray(boresight, dtype=float)
    norm = np.linalg.norm(b) if b.shape == (3,) else 0.0
    if norm == 0.0 or not np.isfinite(norm):
        raise ValueError("boresight must be a finite nonzero 3-vector")
    b = b / norm
    z = np.array([0.0, 0.0, 1.0])
    cos_angle = float(np.clip(b @ z, -1.0, 1.0))
    axis = np.cross(b, z)
    sin_angle = np.linalg.norm(axis)
    if sin_angle < 1e-12:
        return IDENTITY_QUATERNION.copy() if cos_angle > 0.0 else np.array([0.0, 1.0, 0.0, 0.0])
    angle = np.arctan2(sin_angle, cos_angle)
    return np.concatenate(([np.cos(angle / 2.0)], np.sin(angle / 2.0) * axis / sin_angle))


def per_sensor(value: Any, count: int, name: str) -> list[Any] | None:
    """Spread a caller override over ``count`` sensors, one entry per sensor.

    ``None`` keeps the preset default. Otherwise ``value`` holds one entry per
    sensor; with a single sensor the bare entry is also accepted.
    """
    if value is None:
        return None
    if count == 1 and not (isinstance(value, (list, tuple)) and len(value) == 1):
        return [value]
    if isinstance(value, Bias) or len(value) != count:
        raise ValueError(f"{name} must have one entry per sensor ({count})")
    return list(value)


def scalar_value(value: float | Bias | Any, attribute: str) -> float:
    """Reduce a 0.2.2 error object (``Bias``, ``Noise``) or a number to a float."""
    if isinstance(value, Bias):
        return float(value.bias[0])
    if hasattr(value, attribute):
        return float(np.ravel(getattr(value, attribute))[0])
    return float(value)
