"""Numeric boundary between an orbit estimator and the compiled loops.

:func:`prepare_orbit_runtime` converts the optional Python estimator once per
run. :func:`orbit_tick` runs inside the compiled propagators at every sensor
tick: it updates the estimate from the GNSS readings of that tick, records it
and returns the position and velocity the attitude-estimator references and
the goal should use.
"""

from typing import NamedTuple

import numpy as np
from numba import njit

from .base import (
    ORBIT_NONE,
    ORBIT_RECORD_WIDTH,
    OrbitEstimator,
    orbit_update,
)

GNSS_CODE = 6


class OrbitRuntime(NamedTuple):
    """Numeric orbit-estimator state for one run (``kind`` 0 means none)."""

    kind: int
    use_estimated: bool
    gravity_degree: int
    ecef_axes: bool
    x: np.ndarray
    covariance: np.ndarray
    process_noise: np.ndarray
    status: np.ndarray


def prepare_orbit_runtime(
    estimator: OrbitEstimator | None,
    use_estimated: bool = True,
    sensors=(),
) -> OrbitRuntime:
    """Validate the estimator against the sensors and copy its numeric state."""
    if estimator is None:
        return OrbitRuntime(
            ORBIT_NONE,
            False,
            0,
            False,
            np.zeros(6),
            np.zeros((6, 6)),
            np.zeros((6, 6)),
            np.zeros(2, dtype=np.int64),
        )
    if not isinstance(estimator, OrbitEstimator):
        raise TypeError("orbit_estimator must be an OrbitEstimator")
    if not any(type(sensor).__name__ == "GNSS" for sensor in sensors):
        raise ValueError("an orbit estimator requires at least one GNSS sensor")
    state = estimator.prepare()
    return OrbitRuntime(
        int(estimator.KIND),
        bool(use_estimated),
        int(estimator.gravity_degree),
        estimator.measurement_noise_frame == "ecef",
        np.concatenate((state.position, state.velocity)),
        state.covariance.copy(),
        estimator.process_noise.copy(),
        np.array([int(state.valid), int(state.predicted)], dtype=np.int64),
    )


@njit(cache=True)
def orbit_record_width(runtime: OrbitRuntime) -> int:
    """Width of the orbit history, zero when no orbit estimator is configured."""
    return ORBIT_RECORD_WIDTH if runtime.kind != ORBIT_NONE else 0


def record_orbit_estimates(
    sensor_rows: dict[str, np.ndarray],
    resultsformat,
    estimates: np.ndarray,
    ticks: np.ndarray,
) -> None:
    """Sample the orbit history on this member's sensor ticks."""
    valid = (ticks >= 0) & (ticks < estimates.shape[0])
    for name, first, last in (
        ("estimated_position", 0, 3),
        ("estimated_velocity", 3, 6),
        ("estimated_orbit_covariance", 6, ORBIT_RECORD_WIDTH),
    ):
        if getattr(resultsformat, name):
            values = np.full((len(ticks), last - first), np.nan)
            values[valid] = estimates[ticks[valid], first:last]
            sensor_rows[name] = values


@njit(cache=True)
def gnss_measurements(
    reading_row: np.ndarray, sensor_config: tuple[np.ndarray, ...]
) -> tuple[np.ndarray, np.ndarray]:
    """GNSS readings of one tick in sensor order, with their 6x6 noise.

    Disabled or masked receivers have NaN readings and are kept as NaN rows,
    which the update skips.
    """
    code = sensor_config[0]
    chol = sensor_config[4]
    enabled = sensor_config[8]
    offsets = sensor_config[9]
    count = 0
    for i in range(code.size):
        if code[i] == GNSS_CODE:
            count += 1
    z = np.full((count, 6), np.nan)
    noise = np.zeros((count, 6, 6))
    k = 0
    for i in range(code.size):
        if code[i] != GNSS_CODE:
            continue
        if enabled[i]:
            z[k] = reading_row[offsets[i] : offsets[i] + 6]
        noise[k] = chol[i] @ chol[i].T
        k += 1
    return z, noise


@njit(cache=True)
def orbit_tick(
    rt: OrbitRuntime,
    y: np.ndarray,
    julian_date: float,
    dt: float,
    reading_row: np.ndarray,
    sensor_config: tuple[np.ndarray, ...],
    estimates_row: np.ndarray,
) -> np.ndarray:
    """Update the orbit estimate at a sensor tick and return the GNC orbit.

    The returned 6-vector is the estimated ``[r, v]`` when the estimate exists
    and ``use_estimated`` is set, otherwise the true ``y[7:13]``. With an
    estimate the last 42 columns of ``estimates_row`` receive position,
    velocity and the row-major covariance.
    """
    if rt.kind == ORBIT_NONE:
        return y[7:13].copy()
    z, noise = gnss_measurements(reading_row, sensor_config)
    orbit_update(
        rt.kind,
        rt.x,
        rt.covariance,
        rt.process_noise,
        rt.status,
        rt.gravity_degree,
        rt.ecef_axes,
        dt,
        z,
        noise,
        julian_date,
    )
    if rt.status[0]:
        n = estimates_row.size
        estimates_row[n - 42 : n - 36] = rt.x
        estimates_row[n - 36 : n] = rt.covariance.ravel()
        if rt.use_estimated:
            return rt.x.copy()
    return y[7:13].copy()


@njit(cache=True)
def goal_state(y: np.ndarray, orbit: np.ndarray) -> np.ndarray:
    """The state seen by goal evaluation: ``y`` with ``[7:13]`` set to ``orbit``."""
    out = y.copy()
    out[7:13] = orbit
    return out
