"""Reference code for the fine sensor no-reading update tests.

Used by test_fine_sensor_no_reading_update.py next to this file and by the
differential test in tests/differential. The reference update
(``reference_update``) is written in numpy/scipy and does not use the GenADCS
estimator code; the package wrappers at the end run one filter step on one
backend.
"""

from __future__ import annotations

from functools import lru_cache
from importlib import import_module
from math import sqrt
from typing import Any, Callable

import numpy as np
from scipy.stats import truncnorm

IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])
BACKENDS = ("python", "cpp", "rust")
FILTERS = ("ukf", "srukf")
HALF = np.deg2rad(60.0)
FOV = (HALF, HALF)
SUN = np.array([0.0, 0.0, 1.0])
ORBIT_RATE = 2.0 * np.pi / 5400.0
EARTH_MOUNT = np.array([np.cos(np.pi / 4), 0.0, -np.sin(np.pi / 4), 0.0])  # sensor z = body +x
GYRO_NOISE, FINE_NOISE, FIELD_NOISE = 1e-4, 1e-3, 3e-7
RATE_VARIANCE = 1e-8
# Constants of the update under test, restated here.
EXACT_SIGMAS = 8.5
SURPRISE_SIGMAS = 3.0

Step = Callable[..., tuple[np.ndarray, np.ndarray, np.ndarray]]


# ---------------------------------------------------------------------------
# Independent numpy helpers
# ---------------------------------------------------------------------------


def _qmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.array(
        [
            a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
            a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
            a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
            a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
        ]
    )


def _qinv(q: np.ndarray) -> np.ndarray:
    return np.array([q[0], -q[1], -q[2], -q[3]])


def _qexp(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    angle = float(np.sqrt(v @ v))
    if angle < 1e-300:
        return IDENTITY.copy()
    return np.concatenate(([np.cos(0.5 * angle)], np.sin(0.5 * angle) / angle * v))


def _qlog(q: np.ndarray) -> np.ndarray:
    q = q / np.sqrt(q @ q)
    if q[0] < 0.0:
        q = -q
    norm = float(np.sqrt(q[1:] @ q[1:]))
    if norm < 1e-300:
        return np.zeros(3)
    return 2.0 * np.arctan2(norm, q[0]) / norm * q[1:]


def _left_jacobian(d: np.ndarray) -> np.ndarray:
    """Left Jacobian of SO(3): I + (1 - cos t)/t^2 [d x] + (t - sin t)/t^3 [d x]^2."""
    t = float(np.linalg.norm(d))
    k = np.array([[0.0, -d[2], d[1]], [d[2], 0.0, -d[0]], [-d[1], d[0], 0.0]])
    if t < 1e-8:
        return np.eye(3) + 0.5 * k
    return np.eye(3) + (1.0 - np.cos(t)) / t**2 * k + (t - np.sin(t)) / t**3 * k @ k


def _rotm(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q / np.sqrt(q @ q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def _rotate(errors: np.ndarray, vector: np.ndarray) -> np.ndarray:
    """``R(Exp(e)) @ vector`` for each row ``e`` of ``errors`` (Rodrigues)."""
    angle = np.linalg.norm(errors, axis=1)
    axis = errors / np.where(angle > 0.0, angle, 1.0)[:, None]
    return (
        vector * np.cos(angle)[:, None]
        + np.cross(axis, vector) * np.sin(angle)[:, None]
        + axis * (axis @ vector * (1.0 - np.cos(angle)))[:, None]
    )


def in_view(direction: np.ndarray, fov=FOV) -> np.ndarray:
    """The 3.0 fine sensor rule for target directions in the sensor frame."""
    d = np.atleast_2d(direction)
    return (np.abs(np.arctan2(d[:, 0], d[:, 2])) <= fov[0]) & (
        np.abs(np.arctan2(d[:, 1], d[:, 2])) <= fov[1]
    )


def outside_angle(direction: np.ndarray, fov=FOV) -> np.ndarray:
    """Angle from the nearest bounding plane of the FOV to the target, positive outside.

    The FOV is the set of directions on the inner side of four planes through
    the sensor, with inward normals ``(-+cos f0, 0, sin f0)`` and
    ``(0, -+cos f1, sin f1)``.
    """
    d = np.atleast_2d(direction)
    d = d / np.linalg.norm(d, axis=1)[:, None]
    outward = np.array(
        [
            [np.cos(fov[0]), 0.0, -np.sin(fov[0])],
            [-np.cos(fov[0]), 0.0, -np.sin(fov[0])],
            [0.0, np.cos(fov[1]), -np.sin(fov[1])],
            [0.0, -np.cos(fov[1]), -np.sin(fov[1])],
        ]
    )
    return np.arcsin(np.clip((d @ outward.T).max(axis=1), -1.0, 1.0))


def attitude_with_target(off_boresight: float, azimuth: float = 0.0) -> np.ndarray:
    """Attitude that puts the +z inertial target at this angle from the sensor axis.

    For an identity mount. ``azimuth`` 0 moves the target along sensor x, so
    it leaves a FOV with half-angle ``f`` when ``off_boresight`` passes ``f``.
    """
    axis = np.array([-np.sin(azimuth), np.cos(azimuth), 0.0])
    q = _qexp(off_boresight * axis)
    s = _rotm(q) @ SUN
    expected = [
        np.sin(off_boresight) * np.cos(azimuth),
        np.sin(off_boresight) * np.sin(azimuth),
        np.cos(off_boresight),
    ]
    assert np.allclose(s, expected, atol=1e-12)
    return q


def prior(sigma: float) -> np.ndarray:
    return np.diag([sigma**2] * 3 + [RATE_VARIANCE] * 3)


def reference_moments(mean: float, variance: float) -> tuple[float, float]:
    """Mean and variance of the angle after the silence, by ``scipy.stats.truncnorm``.

    The angle is known only to be positive. Further than ``SURPRISE_SIGMAS``
    inside, the standard deviation is first widened to ``-mean / SURPRISE_SIGMAS``;
    further than ``EXACT_SIGMAS`` outside, nothing changes.
    """
    scale = sqrt(variance)
    a = -mean / scale
    if a < -EXACT_SIGMAS:
        return mean, variance
    if a > SURPRISE_SIGMAS:
        scale = -mean / SURPRISE_SIGMAS
        a = SURPRISE_SIGMAS
    expected, spread = truncnorm.stats(a, np.inf, loc=mean, scale=scale, moments="mv")
    return float(expected), float(spread)


def reference_update(
    q: np.ndarray,
    covariance: np.ndarray,
    target: np.ndarray,
    mount: np.ndarray = IDENTITY,
    fov=FOV,
) -> tuple[np.ndarray, np.ndarray]:
    """A separate sigma-point implementation of the no-reading update.

    13 points at ``+/- sqrt(6)`` times the columns of the Cholesky factor
    (alpha 1, beta 2, kappa 0: mean weights 0 and 1/12, covariance weights 2
    and 1/12), left-multiplied onto the estimate.
    """
    factor = np.linalg.cholesky(covariance)
    offsets = np.vstack([np.zeros(6)] + [s * sqrt(6.0) * factor[:, i] for s in (1, -1) for i in range(6)])
    w_m = np.array([0.0] + [1.0 / 12.0] * 12)
    w_c = np.array([2.0] + [1.0 / 12.0] * 12)
    assert np.linalg.norm(offsets[:, :3], axis=1).max() < 2.0  # inside the filter's chart limit
    angle = np.array(
        [
            outside_angle(_rotm(mount) @ _rotm(_qmul(_qexp(o[:3]), q)) @ target, fov)[0]
            for o in offsets
        ]
    )
    mean = w_m @ angle
    deviation = angle - mean
    variance = w_c @ deviation**2
    cross = offsets.T @ (w_c * deviation)
    expected, spread = reference_moments(mean, variance)
    delta = cross * (expected - mean) / variance
    reset = np.eye(6)
    d = delta[:3]
    reset[:3, :3] = _left_jacobian(d)
    raw = covariance + np.outer(cross, cross) * (spread - variance) / variance**2
    return _qmul(_qexp(d), q), reset @ raw @ reset.T


# ---------------------------------------------------------------------------
# Package kernels
# ---------------------------------------------------------------------------

# (kind code, mount quaternion, noise standard deviation); codes as in the
# estimators: 0 gyroscope, 1 magnetometer, 4 fine Sun, 5 fine Earth.
ONE_EARTH = ((5, IDENTITY, FINE_NOISE),)
ONE_SUN = ((4, IDENTITY, FINE_NOISE),)
WIDTH = {0: 3, 1: 3, 4: 2, 5: 2}


def sensor_set(magnetometer: bool) -> tuple:
    sensors = [(0, IDENTITY, GYRO_NOISE)]
    if magnetometer:
        sensors.append((1, IDENTITY, FIELD_NOISE))
    return (*sensors, (4, IDENTITY, FINE_NOISE), (5, EARTH_MOUNT, FINE_NOISE))


def _config(sensors, fov, enabled):
    n = len(sensors)
    code = np.array([s[0] for s in sensors], dtype=np.int64)
    orientation = np.array([s[1] for s in sensors], dtype=float)
    misalignment = np.tile(IDENTITY, (n, 1))
    chol = np.zeros((n, 6, 6))
    fovs = np.zeros((n, 2))
    scalars = np.zeros((n, 3))
    counts = np.zeros(8, dtype=np.int64)
    offsets = np.zeros(n, dtype=np.int64)
    for i, (kind, _, noise) in enumerate(sensors):
        chol[i, : WIDTH[kind], : WIDTH[kind]] = np.eye(WIDTH[kind]) * noise
        if kind in (4, 5):
            fovs[i] = fov
        else:
            scalars[i, 0] = np.inf
        offsets[i] = counts[kind]
        counts[kind] += WIDTH[kind]
    starts = np.zeros(8, dtype=np.int64)
    starts[1:] = np.cumsum(counts[:-1])
    offsets += starts[code]
    return (
        code, orientation, misalignment, np.zeros((n, 6)), chol, np.zeros((n, 3)), fovs,
        scalars, np.array(enabled, dtype=np.bool_), offsets, counts, starts,
    )


# ``reference_update`` uses alpha = 1, beta = 2, kappa = 0, so the filters are run with
# that tuning (the default of the six-state filters; the augmented ones use 3 - n).
REFERENCE_TUNING = {"alpha": 1.0, "beta": 2.0, "kappa": 0.0}


def _native(backend: str) -> Any:
    base = f"GenADCS.backends.{backend}.hardware.ADCS_subsystem.estimator.attitude_estimator"
    return import_module(f"{base}._attitude_estimator" if backend == "cpp" else base)


def package_step(backend: str, kind: str, sensors=ONE_EARTH, fov=FOV, enabled=None) -> Step:
    """``f(q, w, P, dt, readings, references, on, sun_lit) -> (q, w, P)`` on one backend.

    ``references`` are the rows magnetic field, Sun and Earth (nadir) in the
    inertial frame. The acceleration PSD is ``1e-10``.
    """
    config = _config(sensors, fov, [True] * len(sensors) if enabled is None else enabled)
    psd = np.eye(3) * 1e-10
    if backend == "python":
        name = {"ukf": "sequential_ukf", "srukf": "sequential_srukf"}[kind]
        kernel = import_module(
            "GenADCS.backends.python.hardware.ADCS_subsystem.estimator.attitude_estimator."
            f"attitude_{name}"
        ).step

        def raw(q, w, p, dt, z, references, on, sun_lit):
            lit = np.array([[1.0 if sun_lit else 0.0, 0.0, 0.0]])
            return kernel(
                q, w, p, psd, dt, z, config, references=np.vstack((references, lit)),
                no_reading_update=on, sun_lit=sun_lit, **REFERENCE_TUNING,
            )
    elif backend == "rust":
        kernel = getattr(_native(backend), f"{kind}_step")

        def raw(q, w, p, dt, z, references, on, sun_lit):
            return kernel(
                q, w, p, psd, dt, z, config, references,
                no_reading_update=on, sun_lit=sun_lit, **REFERENCE_TUNING,
            )
    else:
        native = _native(backend)
        kernel = getattr(native, f"{kind}_step")
        devices = []
        for i in range(config[0].size):
            item = native.Sensor()
            item.code = int(config[0][i])
            item.offset = int(config[9][i])
            item.orientation = config[1][i]
            item.noise_cholesky = np.asarray(config[4][i][:3, :3])
            item.fov = config[6][i]
            item.saturation = float("inf")
            item.enabled = bool(config[8][i])
            devices.append(item)

        def raw(q, w, p, dt, z, references, on, sun_lit):
            for item in devices:
                if item.code in (1, 4, 5):
                    item.reference = references[{1: 0, 4: 1, 5: 2}[item.code]]
            return kernel(
                q, w, p, psd, dt, z, devices, no_reading_update=on, sun_lit=sun_lit,
                **REFERENCE_TUNING,
            )

    def step(q, w, p, dt, z, references, on=True, sun_lit=True):
        out = raw(q, w, p, dt, np.atleast_1d(np.asarray(z, dtype=float)), references, on, sun_lit)
        return tuple(np.asarray(x, dtype=float) for x in out)

    return step


def silent_update(step: Step, q: np.ndarray, sigma: float, sun: bool = False, **kwargs):
    """One tick with no reading from a single fine sensor whose target is +z inertial."""
    references = np.array([np.zeros(3), SUN if sun else np.zeros(3), np.zeros(3) if sun else SUN])
    return step(q, np.zeros(3), prior(sigma), 0.0, np.full(2, np.nan), references, **kwargs)
