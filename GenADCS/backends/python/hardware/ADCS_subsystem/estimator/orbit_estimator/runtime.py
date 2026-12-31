"""Numeric boundary between an orbit estimator and the compiled loops.

:func:`prepare_orbit_runtime` converts the optional Python estimator once per
run. :func:`orbit_tick` runs inside the compiled propagators at every sensor
tick: it updates the estimate from the GNSS readings of that tick, records it
and returns the position and velocity the attitude-estimator references and
the goal should use.
"""

from collections.abc import Sequence
from typing import Any, NamedTuple

import numpy as np
from numba import njit

from GenADCS.backends.shared import _runtime_spec as layout

from ...sensors.sensor_config import SensorConfig
from ...sensors.wheel_speed import WheelTelemetry, prepare_wheel_telemetry
from .base import (
    ORBIT_NONE,
    ORBIT_RECORD_WIDTH,
    OrbitEstimator,
    orbit_update,
)

GNSS_CODE = 6


class FlightSources(NamedTuple):
    """Compile the per-satellite selection once, independently of plant dynamics."""

    selected: bool = False
    ideal_attitude: bool = False
    ideal_rate: bool = False
    strict: bool = False
    member: int = 0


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
    gnss_noise: np.ndarray
    wheels: WheelTelemetry
    sources: FlightSources = FlightSources()


def prepare_orbit_runtime(
    estimator: OrbitEstimator | None,
    use_estimated: bool = True,
    sensors: Sequence[Any] = (),
    satellite: Any = None,
    model_satellite: Any = None,
) -> OrbitRuntime:
    """Validate the estimator against the sensors and copy its numeric state."""
    policy = getattr(satellite, "_onboard_inputs", None)
    wheels = prepare_wheel_telemetry(satellite, model_satellite)
    sources = FlightSources()
    if policy is not None:
        sources = FlightSources(
            True,
            policy.attitude == "ideal",
            policy.angular_rate == "ideal",
            policy.on_missing == "raise",
            getattr(satellite, "_onboard_member", 0),
        )
        use_estimated = policy.orbit == "estimated"
    if estimator is None:
        return OrbitRuntime(
            ORBIT_NONE,
            sources.selected and use_estimated,
            0,
            False,
            np.zeros(6),
            np.zeros((6, 6)),
            np.zeros((6, 6)),
            np.zeros(2, dtype=np.int64),
            np.empty((0, 6, 6)),
            wheels,
            sources,
        )
    if not isinstance(estimator, OrbitEstimator):
        raise TypeError("orbit_estimator must be an OrbitEstimator")
    # The onboard receiver model fixes R. Sampling and masks use the plant.
    receivers = [s for s in sensors if type(s).__name__ == "GNSS"]
    if not receivers:
        raise ValueError("an orbit estimator requires at least one GNSS sensor")
    factors = np.asarray([s.noise_cholesky for s in receivers], dtype=np.float64)
    gnss_noise = factors @ factors.transpose(0, 2, 1)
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
        gnss_noise,
        wheels,
        sources,
    )


@njit(cache=True, nogil=True)
def orbit_record_width(runtime: OrbitRuntime) -> int:
    """Columns the orbit estimate adds at the end of the estimates array.

    The fine-sensor expected-reading columns, when recorded, sit just before
    them.
    """
    return ORBIT_RECORD_WIDTH if runtime.kind != ORBIT_NONE else 0


@njit(cache=True, nogil=True)
def gnss_measurements(
    reading_row: np.ndarray,
    sensor_config: SensorConfig,
    gnss_noise: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """GNSS readings of one tick in sensor order, with their 6x6 noise.

    Disabled or masked receivers have NaN readings and are kept as NaN rows,
    which the update skips.
    """
    code = sensor_config.code
    enabled = sensor_config.enabled
    offsets = sensor_config.offsets
    count = 0
    for i in range(code.size):
        if code[i] == GNSS_CODE:
            count += 1
    z = np.full((count, 6), np.nan)
    if gnss_noise is not None and gnss_noise.shape[0] != count:
        raise ValueError("the model and plant must have the same number of GNSS receivers")
    noise = np.empty((count, 6, 6)) if gnss_noise is None else gnss_noise
    k = 0
    for i in range(code.size):
        if code[i] != GNSS_CODE:
            continue
        if enabled[i]:
            z[k] = reading_row[offsets[i] : offsets[i] + 6]
        if gnss_noise is None:
            chol = sensor_config.chol[i]
            noise[k] = chol @ chol.T
        k += 1
    return z, noise


@njit(cache=True, nogil=True)
def orbit_tick(
    rt: OrbitRuntime,
    y: np.ndarray,
    julian_date: float,
    dt: float,
    reading_row: np.ndarray,
    sensor_config: SensorConfig,
    estimates_row: np.ndarray,
) -> np.ndarray:
    """Update the orbit estimate at a sensor tick and return the GNC orbit.

    The returned 6-vector is the estimated ``[r, v]`` when the estimate exists
    and ``use_estimated`` is set. With explicit estimated navigation, missing
    data yield NaNs. Ideal or legacy sources allow ``y[layout.ORBIT]``. A controller
    that needs an orbit must also check :func:`missing_goal_orbit` before
    using that vector. With an estimate the last 42 columns of ``estimates_row`` receive position,
    velocity and the row-major covariance.
    """
    if rt.kind == ORBIT_NONE:
        if rt.sources.selected and rt.use_estimated:
            return np.full(6, np.nan)
        return y[layout.ORBIT].copy()
    z, noise = gnss_measurements(reading_row, sensor_config, rt.gnss_noise)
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
    if rt.sources.selected and rt.use_estimated:
        return np.full(6, np.nan)
    return y[layout.ORBIT].copy()


def orbit_tick_py(
    rt: OrbitRuntime,
    y: np.ndarray,
    julian_date: float,
    dt: float,
    reading_row: np.ndarray,
    sensor_config: SensorConfig,
    estimates_row: np.ndarray,
) -> np.ndarray:
    """Python wrapper that skips compiling ``orbit_tick`` when no orbit filter exists."""
    if rt.kind == ORBIT_NONE:
        if rt.sources.selected and rt.use_estimated:
            return np.full(6, np.nan)
        return y[layout.ORBIT].copy()
    return orbit_tick(rt, y, julian_date, dt, reading_row, sensor_config, estimates_row)


@njit(cache=True, nogil=True, inline="always")
def missing_goal_orbit(rt: OrbitRuntime | None) -> bool:
    """Whether the selected navigation source has yet to supply any orbit."""
    return rt is not None and rt.use_estimated and rt.status[0] == 0


@njit(cache=True, nogil=True)
def goal_state(y: np.ndarray, orbit: np.ndarray) -> np.ndarray:
    """The state seen by goal evaluation: ``y`` with ``[7:13]`` set to ``orbit``."""
    out = y.copy()
    out[layout.ORBIT] = orbit
    return out
