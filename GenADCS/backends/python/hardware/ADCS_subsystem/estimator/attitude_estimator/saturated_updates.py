"""Adapt clipped vector readings before the existing Kalman corrections."""

import numpy as np
from numba import njit

from GenADCS.backends.shared._runtime_spec import SENSOR_GYROSCOPE, SENSOR_MAGNETOMETER

from .saturation import AS_REPORTED, CENSORED, INFLATE, condition_saturated


@njit(cache=True, nogil=True)
def use_latent_field(kind: int, scalars: np.ndarray) -> bool:
    """An in-range observation still constrains a prediction beyond the limit."""
    return kind == SENSOR_MAGNETOMETER and scalars.size >= 3 and scalars[1] != AS_REPORTED


@njit(cache=True, nogil=True)
def saturated(kind: int, observed: np.ndarray, scalars: np.ndarray) -> bool:
    """Use the latent gyro or field only for an observed rail and an opt-in policy."""
    if (
        kind not in (SENSOR_GYROSCOPE, SENSOR_MAGNETOMETER)
        or scalars.size < 3
        or scalars[1] == AS_REPORTED
    ):
        return False
    limit = scalars[0]
    if limit > 0.0:
        for value in observed:
            if abs(value) >= limit:
                return True
    return False


@njit(cache=True, nogil=True)
def linear_observation(
    observed: np.ndarray,
    scalars: np.ndarray,
    residual: np.ndarray,
    noise: np.ndarray,
    h: np.ndarray,
    p: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Condition in the sensor frame before applying the Joseph correction."""
    innovation = h @ p @ h.T + noise if scalars[1] == CENSORED else noise
    effective, covariance, keep = condition_saturated(
        residual, innovation, noise, observed, scalars[0], int(scalars[1]), scalars[2]
    )
    for axis in range(3):
        if not keep[axis]:
            h[axis, :] = 0.0
    return effective, covariance, keep


@njit(cache=True, nogil=True)
def sigma_observation(
    observed: np.ndarray,
    scalars: np.ndarray,
    residual: np.ndarray,
    noise: np.ndarray,
    dz: np.ndarray,
    weights: np.ndarray,
    gyro_mount: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Use the full latent innovation, then mask discarded sigma deviations."""
    # Callers pass a slice of the sigma deviations; '@' needs it contiguous.
    innovation = (
        (dz.T * weights) @ np.ascontiguousarray(dz) + noise if scalars[1] == CENSORED else noise
    )
    effective, covariance, keep = condition_saturated(
        residual, innovation, noise, observed, scalars[0], int(scalars[1]), scalars[2]
    )
    for axis in range(3):
        if not keep[axis]:
            dz[:, axis] = 0.0
            if gyro_mount is not None:
                gyro_mount[axis, :] = 0.0
    return effective, covariance, keep


@njit(cache=True, nogil=True)
def square_root_observation(
    observed: np.ndarray,
    scalars: np.ndarray,
    residual: np.ndarray,
    factor: np.ndarray,
    dz: np.ndarray,
    weights: np.ndarray,
    gyro_mount: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Refactor scaled rows and independent variances without jitter for singular noise."""
    noise = factor @ factor.T
    effective, covariance, keep = sigma_observation(
        observed, scalars, residual, noise, dz, weights, gyro_mount
    )
    rows = np.zeros((6, 3))
    for axis in range(3):
        if not keep[axis]:
            rows[axis + 3, axis] = 1.0
            continue
        rows[:3, axis] = factor[axis, :]
        if scalars[1] == INFLATE and abs(observed[axis]) >= scalars[0]:
            rows[:3, axis] *= np.sqrt(scalars[2])
        elif scalars[1] == CENSORED:
            rows[axis + 3, axis] = np.sqrt(covariance[axis, axis] - noise[axis, axis])
    _, upper = np.linalg.qr(rows)
    for axis in range(3):
        if upper[axis, axis] < 0.0:
            upper[axis, :] *= -1.0
    return effective, upper.T.copy(), keep


@njit(cache=True, nogil=True)
def mask_discarded(diagnostics: np.ndarray, flags: int, keep: np.ndarray | None) -> None:
    """Hide padding after computing NIS. The gain for discarded axes is zero."""
    if keep is None:
        return
    for axis in range(min(3, keep.size)):
        if not keep[axis]:
            if flags & 16:
                diagnostics[axis] = np.nan
            if flags & 32:
                for j in range(3):
                    diagnostics[3 + 3 * axis + j] = np.nan
                    diagnostics[3 + 3 * j + axis] = np.nan
            if flags & 256:
                diagnostics[14 + axis] = np.nan
