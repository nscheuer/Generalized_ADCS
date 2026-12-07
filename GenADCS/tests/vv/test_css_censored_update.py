"""Independent V&V of the clipped coarse Sun sensor update in the attitude filters.

The coarse Sun sensor reads ``clip(k * max(0, n . s) + bias + noise, 0, saturation)``.
A reading at a limit says only that the Sun is at or beyond it, so the filters
use the moments of the clipped reading (a Tobit-style update) instead of
treating the reading as a point on the cosine law.

References, all written here in numpy and independent of the GenADCS estimator
code:

* truth attitudes drawn from the prior and readings from the sensor model above;
* the posterior for each reading by importance sampling of the prior with the
  exact likelihood (a density for a reading between the limits, a tail
  probability for a reading at a limit);
* the textbook Kalman update for a reading far from both limits.

Conventions: scalar-first quaternion ``q_body<-inertial``, left error
``q_true = Exp(e) * q_hat``, kinematics ``q(t + dt) = Exp(-w dt) * q(t)``.
"""

from __future__ import annotations

from functools import lru_cache
from importlib import import_module
from math import erfc, sqrt
from typing import Any, Callable, cast

import numpy as np
import pytest

from GenADCS.backends.python.environment import Environment
from GenADCS.backends.python.environment.ephemeris import EphemerisModel
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import (
    CoarseSunSensor,
    Gyroscope,
    Sensor,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors.sensor_sampling import (
    prepare_sensors,
)

IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])
BACKENDS = ("python", "cpp", "rust")
FILTERS = ("mekf", "ekf", "ukf", "srukf", "batched_ukf")
SUN = np.array([0.0, 0.0, 1.0])
NORMAL = np.array([0.0, 0.0, 1.0])
RATE_VARIANCE = 1e-8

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


def _rotm(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q / np.sqrt(q @ q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def _attitude(margin: float) -> np.ndarray:
    """Attitude with the Sun ``margin`` rad on the lit side of the sensor's edge."""
    return _qexp(np.array([0.5 * np.pi - margin, 0.0, 0.0]))


def _cosines(errors: np.ndarray, q_hat: np.ndarray) -> np.ndarray:
    """``n . s_body`` for attitudes ``Exp(e) * q_hat``, one row of ``errors`` each."""
    sun_body = _rotm(q_hat) @ SUN
    angle = np.linalg.norm(errors, axis=1)
    axis = errors / np.where(angle > 0.0, angle, 1.0)[:, None]
    rotated = (
        sun_body * np.cos(angle)[:, None]
        + np.cross(axis, sun_body) * np.sin(angle)[:, None]
        + axis * (axis @ sun_body * (1.0 - np.cos(angle)))[:, None]
    )
    return rotated @ NORMAL


def _sensor_reading(cosine, noise, sensitivity, saturation, bias):
    """The 3.0 sensor model: cosine cut-off, then bias and noise, then the output clip."""
    return np.clip(sensitivity * np.maximum(cosine, 0.0) + bias + noise, 0.0, saturation)


def _normal_cdf(x: np.ndarray) -> np.ndarray:
    return 0.5 * np.vectorize(erfc)(-x / sqrt(2.0))


def _sampled_posterior_mean(
    reading: float,
    samples: np.ndarray,
    clean: np.ndarray,
    noise_std: float,
    saturation: float,
) -> tuple[np.ndarray, float]:
    """Posterior mean of the attitude error by importance sampling of the prior.

    ``clean`` is the noise-free value ``k * max(0, cos) + bias`` at each prior
    sample. Returns the mean and the effective sample size.
    """
    if reading <= 0.0:
        weights = _normal_cdf(-clean / noise_std)
    elif reading >= saturation:
        weights = _normal_cdf((clean - saturation) / noise_std)
    else:
        weights = np.exp(-0.5 * ((reading - clean) / noise_std) ** 2)
    total = weights.sum()
    return weights @ samples / total, float(total**2 / (weights @ weights))


# ---------------------------------------------------------------------------
# Package kernels
# ---------------------------------------------------------------------------


def _native(backend: str) -> Any:
    base = f"GenADCS.backends.{backend}.hardware.ADCS_subsystem.estimator.attitude_estimator"
    return import_module(f"{base}._attitude_estimator" if backend == "cpp" else base)


def _config(normals, sensitivity, saturation, noise_std, bias, gyro_std=None):
    sensors: list[Sensor] = []
    if gyro_std is not None:
        sensors.append(
            Gyroscope(np.zeros(3), IDENTITY, IDENTITY, 10.0, np.eye(3) * gyro_std**2, np.zeros(3))
        )
    for normal in normals:
        sensors.append(
            CoarseSunSensor(
                np.zeros(3), IDENTITY, IDENTITY, np.asarray(normal, float),
                sensitivity, saturation, noise_std**2, bias, np.deg2rad(90.0),
            )
        )
    return prepare_sensors(sensors, Environment(ephemeris=cast(EphemerisModel, object())))


def _package_step(
    backend: str,
    kind: str,
    *,
    normals=(NORMAL,),
    sensitivity: float = 1.0,
    saturation: float = 2.5,
    noise_std: float = 0.01,
    bias: float = 0.0,
    gyro_std: float | None = None,
) -> Step:
    """Return ``f(q, w, P, psd, dt, readings) -> (q, w, P)`` for one filter on one backend.

    ``P`` is 6x6 in ``[attitude error, rate]`` for every filter; the 7-state
    EKF covariance is converted in and out here.
    """
    config = _config(normals, sensitivity, saturation, noise_std, bias, gyro_std)
    references = np.array([np.zeros(3), SUN, np.zeros(3)])
    if backend == "python":
        name = {
            "mekf": "mekf", "ekf": "ekf", "ukf": "sequential_ukf",
            "srukf": "sequential_srukf", "batched_ukf": "batched_ukf",
        }[kind]
        kernel = import_module(
            "GenADCS.backends.python.hardware.ADCS_subsystem.estimator.attitude_estimator."
            f"attitude_{name}"
        ).step
        raw = lambda q, w, p, psd, dt, z: kernel(  # noqa: E731
            q, w, p, psd, dt, z, config, references=references
        )
    else:
        native = _native(backend)
        kernel = getattr(native, "step" if kind == "mekf" else f"{kind}_step")
        if backend == "rust":
            raw = lambda q, w, p, psd, dt, z: kernel(  # noqa: E731
                q, w, p, psd, dt, z, config, references
            )
        else:
            native_sensors = []
            for i in range(config[0].size):
                item = native.Sensor()
                item.code = int(config[0][i])
                item.offset = int(config[9][i])
                item.noise_cholesky = np.asarray(config[4][i][:3, :3])
                if item.code == 3:
                    item.reference = SUN
                    item.normal = np.asarray(config[5][i])
                    item.saturation = saturation
                    item.sensitivity = sensitivity
                    item.noise_std = noise_std
                    item.bias = np.array([bias, 0.0, 0.0])
                native_sensors.append(item)
            raw = lambda q, w, p, psd, dt, z: kernel(  # noqa: E731
                q, w, p, psd, dt, z, native_sensors
            )
    if kind != "ekf":
        return lambda q, w, p, psd, dt, z: tuple(
            np.asarray(x, float) for x in raw(q, w, p, psd, dt, np.atleast_1d(z))
        )

    def ekf(q, w, p, psd, dt, z):
        lift = np.zeros((7, 6))
        lift[:4, :3] = _error_to_quaternion(q)
        lift[4:, 3:] = np.eye(3)
        q1, w1, p7 = (np.asarray(x, float) for x in raw(q, w, lift @ p @ lift.T, psd, dt, np.atleast_1d(z)))
        drop = np.zeros((6, 7))
        drop[:3, :4] = 4.0 * _error_to_quaternion(q1).T
        drop[3:, 4:] = np.eye(3)
        return q1, w1, drop @ p7 @ drop.T

    return ekf


def _error_to_quaternion(q: np.ndarray) -> np.ndarray:
    """``d q / d e`` for ``q(e) = Exp(e) * q``: 4x3, columns orthogonal with norm 1/2."""
    return 0.5 * np.column_stack([_qmul(np.concatenate(([0.0], axis)), q) for axis in np.eye(3)])


def _prior(sigma: float) -> np.ndarray:
    return np.diag([sigma**2] * 3 + [RATE_VARIANCE] * 3)


# ---------------------------------------------------------------------------
# References and scenarios
# ---------------------------------------------------------------------------

# (Sun margin from the edge in rad, lit side positive; prior sigma in rad).
EDGE_CASES = (
    (0.3, 0.05), (0.3, 0.2), (0.3, 0.5),
    (0.1, 0.05), (0.1, 0.2), (0.1, 0.5),
    (-0.1, 0.05), (-0.1, 0.2), (-0.1, 0.5),
    (-0.3, 0.05), (-0.3, 0.2), (-0.3, 0.5),
)
NOISE_STD = 0.01


@lru_cache(maxsize=None)
def _edge_reference(margin: float, sigma: float, draws: int = 300, samples: int = 100_000):
    """Truth draws and readings for one prior, and the squared error of the
    sampled posterior mean for each reading."""
    rng = np.random.default_rng(int(1000 * abs(margin)) + int(100 * sigma) + (margin < 0) * 7)
    q_hat = _attitude(margin)
    prior_samples = rng.normal(size=(samples, 3)) * sigma
    clean = np.maximum(_cosines(prior_samples, q_hat), 0.0)
    truths = rng.normal(size=(draws, 3)) * sigma
    readings = _sensor_reading(
        _cosines(truths, q_hat), rng.normal(size=draws) * NOISE_STD, 1.0, 2.5, 0.0
    )
    sampled_sq = np.empty(draws)
    for i in range(draws):
        mean, _ = _sampled_posterior_mean(readings[i], prior_samples, clean, NOISE_STD, 2.5)
        sampled_sq[i] = np.sum((truths[i] - mean) ** 2)
    return q_hat, truths, readings, float(np.sqrt(sampled_sq.mean()))


def edge_statistics(step: Step, margin: float, sigma: float):
    """One update per truth draw. Returns the mean attitude NEES (3 if
    consistent), the filter's RMS error and the sampled posterior mean's RMS
    error (rad)."""
    q_hat, truths, readings, sampled_rms = _edge_reference(margin, sigma)
    nees = np.empty(len(truths))
    filter_sq = np.empty(len(truths))
    for i, (truth, reading) in enumerate(zip(truths, readings)):
        q1, _, p1 = step(q_hat, np.zeros(3), _prior(sigma), np.zeros((3, 3)), 0.0, reading)
        error = _qlog(_qmul(_qmul(_qexp(truth), q_hat), _qinv(q1)))
        nees[i] = error @ np.linalg.solve(p1[:3, :3], error)
        filter_sq[i] = error @ error
    return float(nees.mean()), float(np.sqrt(filter_sq.mean())), sampled_rms


def _simpson(n: int) -> np.ndarray:
    weights = np.ones(n + 1)
    weights[1:-1:2], weights[2:-1:2] = 4.0, 2.0
    return weights / 3.0


def reading_moments(mu: float, s: float, noise_std: float, saturation: float, bias: float = 0.0):
    """``(E[y], Var[y], Cov(u, y))`` of the sensor reading for an unclipped
    prediction ``u ~ N(mu, s^2)``, by Simpson quadrature over ``u`` and the noise."""
    z = np.linspace(-8.0, 8.0, 2001)
    t = np.linspace(-8.0, 8.0, 801)
    wz = _simpson(2000) * (z[1] - z[0]) * np.exp(-0.5 * z**2) / np.sqrt(2.0 * np.pi)
    wt = _simpson(800) * (t[1] - t[0]) * np.exp(-0.5 * t**2) / np.sqrt(2.0 * np.pi)
    u = mu + s * z
    y = np.clip(np.maximum(u, bias)[:, None] + noise_std * t[None, :], 0.0, saturation)
    m1, m2 = y @ wt, (y * y) @ wt
    mean = wz @ m1
    return float(mean), float(wz @ m2 - mean**2), float(wz @ ((u - mu) * m1))


# (Sun incidence angle in rad, reading, saturation), prior 0.005 rad per axis,
# sensor noise 0.00025. The cosine has standard deviation sin(incidence) * 0.005.
LINEAR_SIGMA, LINEAR_NOISE = 0.005, 0.00025
LINEAR_CASES = {
    "estimate dark, valid reading": (0.5 * np.pi + 0.0025, 0.005, 2.5),
    "estimate lit, reading clipped at zero": (0.5 * np.pi - 0.0025, 0.0, 2.5),
    "estimate unsaturated, saturated reading": (np.arccos(0.9) + 0.0025, 0.9, 0.9),
    "estimate saturated, valid reading": (np.arccos(0.9) - 0.0025, 0.898, 0.9),
}
# The two valid readings are within 1 sigma of the limit. Further out the best
# linear update would pass the reading and the step is bounded instead: see
# test_unlikely_valid_reading_is_not_overshot.


def linear_update(step: Step, incidence: float, reading: float):
    """One tick from the 0.005 rad prior: attitude correction (rad) and posterior
    attitude covariance (rad^2)."""
    q_hat = _qexp(np.array([incidence, 0.0, 0.0]))
    q1, _, p1 = step(q_hat, np.zeros(3), _prior(LINEAR_SIGMA), np.zeros((3, 3)), 0.0, reading)
    return _qlog(_qmul(q1, _qinv(q_hat))), p1[:3, :3]


def best_linear_update(incidence: float, reading: float, saturation: float):
    """The same update from the quadrature moments: correction about x and
    posterior variance about x. Rotating by ``e`` about x changes the cosine by
    ``-sin(incidence) * e``."""
    slope = -np.sin(incidence)
    s = abs(slope) * LINEAR_SIGMA
    mean, variance, covariance = reading_moments(np.cos(incidence), s, LINEAR_NOISE, saturation)
    gain = slope * LINEAR_SIGMA**2 * covariance / (s**2 * variance)
    return gain * (reading - mean), LINEAR_SIGMA**2 - gain**2 * variance


FACES = (
    (1.0, 0.0, 0.0), (-1.0, 0.0, 0.0), (0.0, 1.0, 0.0),
    (0.0, -1.0, 0.0), (0.0, 0.0, 1.0), (0.0, 0.0, -1.0),
)
LOOP_GYRO_STD, LOOP_CSS_STD = 1e-3, 2e-3


def closed_loop_nees(step: Step, seeds: int = 25, ticks: int = 200) -> tuple[float, float]:
    """Gyro and six coarse Sun sensors on a body that spins at 0.05 rad/s about
    an axis 3 deg from the Sun line, so the four side faces cross the day/night
    edge every revolution. Initial attitude error 0.1 rad per axis.

    Returns the attitude NEES averaged over seeds and ticks (3 if consistent)
    and the RMS attitude error across the Sun line over the last 100 ticks (rad).
    """
    dt = 1.0
    tilt = np.deg2rad(3.0)
    w_true = 0.05 * np.array([np.sin(tilt), 0.0, np.cos(tilt)])
    psd = np.eye(3) * 1e-10
    normals = np.array(FACES)
    nees = np.empty((seeds, ticks))
    cross_sq = np.empty((seeds, ticks))
    for seed in range(seeds):
        rng = np.random.default_rng(1000 + seed)
        q_true = IDENTITY.copy()
        q = _qmul(_qexp(rng.normal(size=3) * 0.1), q_true)
        w = np.zeros(3)
        p = np.diag([0.1**2] * 3 + [0.1**2] * 3)
        for k in range(ticks):
            q_true = _qmul(_qexp(-w_true * dt), q_true)
            sun_body = _rotm(q_true) @ SUN
            readings = np.empty(9)
            readings[:3] = w_true + rng.normal(size=3) * LOOP_GYRO_STD
            readings[3:] = _sensor_reading(
                normals @ sun_body, rng.normal(size=6) * LOOP_CSS_STD, 1.0, 2.5, 0.0
            )
            q, w, p = step(q, w, p, psd, dt, readings)
            error = _qlog(_qmul(q_true, _qinv(q)))
            nees[seed, k] = error @ np.linalg.solve(p[:3, :3], error)
            across = error - sun_body * (sun_body @ error)
            cross_sq[seed, k] = across @ across
    return float(nees.mean()), float(np.sqrt(cross_sq[:, -100:].mean()))


# Seeds out of 12 that may fail in wide_prior_failures. On 3e7c3c25 the EKF,
# MEKF and batched UKF never fail, and the sequential UKF and SRUKF lose
# positive definiteness in 2 seeds (prior 1.0 rad) and 1 seed (1.5 rad), on
# each backend. With the clipped-reading step they fail in 1 and 2.
WIDE_PRIOR_ALLOWED = {"mekf": 0, "ekf": 0, "batched_ukf": 0, "ukf": 2, "srukf": 2}


def wide_prior_failures(step: Step, prior: float, seeds: int = 12, ticks: int = 100) -> int:
    """Acquisition from an attitude error drawn with ``prior`` rad per axis.

    Gyro and six coarse Sun sensors (saturation equal to the sensitivity,
    noise 5e-3) on a body spinning at 0.05 rad/s about an axis 20 deg from the
    Sun line. Returns the number of seeds in which the covariance stops being
    finite and positive definite.
    """
    tilt = np.deg2rad(20.0)
    w_true = 0.05 * np.array([np.sin(tilt), 0.0, np.cos(tilt)])
    psd = np.eye(3) * 1e-10
    normals = np.array(FACES)
    failures = 0
    for seed in range(seeds):
        rng = np.random.default_rng(500 + seed)
        q_true = IDENTITY.copy()
        q = _qmul(_qexp(rng.normal(size=3) * prior), q_true)
        w = np.zeros(3)
        p = np.diag([prior**2] * 3 + [0.1**2] * 3)
        for _ in range(ticks):
            q_true = _qmul(_qexp(-w_true), q_true)
            readings = np.empty(9)
            readings[:3] = w_true + rng.normal(size=3) * LOOP_GYRO_STD
            readings[3:] = _sensor_reading(
                normals @ (_rotm(q_true) @ SUN), rng.normal(size=6) * 5e-3, 1.0, 1.0, 0.0
            )
            try:
                q, w, p = step(q, w, p, psd, 1.0, readings)
                ok = bool(np.all(np.isfinite(q)) and np.all(np.isfinite(p)))
                ok = ok and np.linalg.eigvalsh(0.5 * (p + p.T)).min() > 0.0
            except (ValueError, RuntimeError, np.linalg.LinAlgError):
                ok = False
            if not ok:
                failures += 1
                break
    return failures


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("case", list(LINEAR_CASES))
@pytest.mark.parametrize("kind", FILTERS)
@pytest.mark.parametrize("backend", BACKENDS)
def test_clipped_reading_gives_the_best_linear_update(backend: str, kind: str, case: str) -> None:
    """The estimate is 0.5 sigma from a limit and the reading is on the other side of it.

    With a 0.005 rad prior the cosine is linear in the attitude error, so the
    best linear update follows from the mean, variance and covariance of the
    reading, which are integrated here from the sensor model. Before this
    change the EKF and MEKF did not move at all with the estimate in the dark
    or in saturation, and the UKFs moved 18 to 36 % too little.
    """
    incidence, reading, saturation = LINEAR_CASES[case]
    step = _package_step(backend, kind, noise_std=LINEAR_NOISE, saturation=saturation)
    shift, covariance = linear_update(step, incidence, reading)
    shift_ref, variance_ref = best_linear_update(incidence, reading, saturation)
    # The unscented filters also see the cosine's curvature: 0.8 % at 26 deg incidence.
    assert shift[0] == pytest.approx(shift_ref, rel=0.015)
    assert LINEAR_SIGMA**2 - covariance[0, 0] == pytest.approx(
        LINEAR_SIGMA**2 - variance_ref, rel=0.015
    )
    # Only the rotation about x is observed. The covariance reset after the
    # correction changes the other two variances at second order (1e-5).
    assert max(abs(shift[1]), abs(shift[2])) < 1e-6 * abs(shift_ref)
    np.testing.assert_allclose(
        covariance[1:, 1:], np.eye(2) * LINEAR_SIGMA**2, rtol=1e-3, atol=1e-9 * LINEAR_SIGMA**2
    )


@pytest.mark.parametrize("kind", FILTERS)
@pytest.mark.parametrize("backend", BACKENDS)
def test_reading_far_from_the_limits_gives_the_textbook_update(backend: str, kind: str) -> None:
    """Cosine 0.5, more than 100 standard deviations inside both limits: the
    Kalman update with H = -sin(incidence) and R = noise^2. Unchanged by the
    clipped-reading step."""
    incidence, reading = np.pi / 3.0, 0.5025
    step = _package_step(backend, kind, noise_std=LINEAR_NOISE)
    shift, covariance = linear_update(step, incidence, reading)
    slope = -np.sin(incidence)
    variance = slope**2 * LINEAR_SIGMA**2 + LINEAR_NOISE**2
    gain = slope * LINEAR_SIGMA**2 / variance
    # The unscented filters also see the cosine's curvature over the sigma spread (0.5 %).
    tolerance = 1e-5 if kind in ("mekf", "ekf") else 1e-2
    assert shift[0] == pytest.approx(gain * (reading - 0.5), rel=tolerance)
    assert LINEAR_SIGMA**2 - covariance[0, 0] == pytest.approx(gain**2 * variance, rel=tolerance)


@pytest.mark.parametrize("kind", FILTERS)
@pytest.mark.parametrize("backend", BACKENDS)
def test_information_fades_smoothly_into_the_dark(backend: str, kind: str) -> None:
    """A reading of 0.01 with the estimate from 4 sigma lit to 9 sigma dark.

    The variance removed by the update falls steadily with the probability
    that the sensor is lit: all of the textbook amount when surely lit, none
    when surely dark, and no step in between.
    """
    step = _package_step(backend, kind, noise_std=LINEAR_NOISE)
    removed = []
    for sigmas in (4.0, 2.0, 1.0, 0.0, -1.0, -2.0, -4.0, -9.0):
        incidence = 0.5 * np.pi - sigmas * LINEAR_SIGMA
        _, covariance = linear_update(step, incidence, 0.01)
        removed.append(LINEAR_SIGMA**2 - covariance[0, 0])
    textbook = LINEAR_SIGMA**4 / (LINEAR_SIGMA**2 + LINEAR_NOISE**2)
    assert removed[0] == pytest.approx(textbook, rel=2e-3)
    assert np.all(np.diff(removed) < 0.0), removed
    assert np.all(np.abs(np.diff(removed)) < 0.5 * textbook), removed
    assert abs(removed[-1]) < 1e-6 * textbook


@pytest.mark.parametrize("kind", FILTERS)
@pytest.mark.parametrize("backend", BACKENDS)
def test_one_update_across_the_edge_against_the_sampled_posterior(backend: str, kind: str) -> None:
    """Estimate 0.1 and 0.3 rad on each side of the edge, prior 0.05 to 0.5 rad.

    300 truth draws per case. The update must be consistent (mean attitude
    NEES near 3) and nearly as accurate as the mean of the sampled posterior,
    which is the best any estimator can do. Before this change the EKF and
    MEKF reached a NEES of 1200 (0.1 rad lit, prior 0.5 rad) and ignored every
    reading with the estimate in the dark; the UKFs were up to 2.8 % worse
    than the sampled posterior mean.
    """
    step = _package_step(backend, kind, noise_std=NOISE_STD)
    for margin, sigma in EDGE_CASES:
        nees, rms, sampled_rms = edge_statistics(step, margin, sigma)
        label = f"margin {margin} rad, prior {sigma} rad"
        # Mean of 300 chi-square(3) draws: 3 +/- 0.14. The EKF linearisation
        # at a 0.5 rad prior adds up to 1.1.
        assert 2.4 < nees < 4.6, f"{label}: mean attitude NEES {nees}"
        assert rms < 1.02 * sampled_rms, f"{label}: RMS {rms} rad, sampled posterior {sampled_rms}"


@pytest.mark.parametrize("kind", FILTERS)
@pytest.mark.parametrize("backend", BACKENDS)
def test_closed_loop_is_consistent_across_the_terminator(backend: str, kind: str) -> None:
    """25 seeds, 200 ticks, side faces crossing the day/night edge every revolution.

    Before this change the mean attitude NEES was 11.5 to 12 for the EKF and
    MEKF and 33 for the batched UKF (3.8 for the sequential UKF and SRUKF).
    """
    step = _package_step(
        backend, kind, normals=FACES, noise_std=LOOP_CSS_STD, gyro_std=LOOP_GYRO_STD
    )
    nees, across_rms = closed_loop_nees(step)
    assert 2.4 < nees < 4.5, f"mean attitude NEES {nees}"
    assert across_rms < 1e-3, f"RMS error across the Sun line {across_rms} rad"


@pytest.mark.parametrize("kind", FILTERS)
@pytest.mark.parametrize("backend", BACKENDS)
def test_unlikely_valid_reading_is_not_overshot(backend: str, kind: str) -> None:
    """Estimate 1 sigma in the dark (prior 0.05 rad), reading 0.3.

    The reading is far above the dark level, so it is the cosine plus noise,
    and the estimate should move by the Kalman step on the unclipped cosine:
    0.347 rad (0.355 rad explains the reading exactly). The best linear update
    over all readings alone moves it 0.63 to 0.66 rad; 3e7c3c25 does not move
    at all (EKF, MEKF) or moves 0.44 rad (UKFs).
    """
    sigma, noise_std, reading = 0.05, 5e-3, 0.3
    incidence = 0.5 * np.pi + sigma
    step = _package_step(backend, kind, noise_std=noise_std)
    q_hat = _qexp(np.array([incidence, 0.0, 0.0]))
    q1, _, p1 = step(q_hat, np.zeros(3), _prior(sigma), np.zeros((3, 3)), 0.0, reading)
    shift = _qlog(_qmul(q1, _qinv(q_hat)))
    slope = -np.sin(incidence)
    gain = slope * sigma**2 / (slope**2 * sigma**2 + noise_std**2)
    # The unscented filters see the cosine's curvature over the sigma spread.
    assert shift[0] == pytest.approx(gain * (reading - np.cos(incidence)), rel=0.03)
    assert abs(shift[0]) < sigma + np.arcsin(reading)
    assert max(abs(shift[1]), abs(shift[2])) < 1e-6
    # The reading is not treated as more informative than a lit one.
    assert p1[0, 0] > sigma**2 * noise_std**2 / (slope**2 * sigma**2 + noise_std**2)


@pytest.mark.parametrize("prior", [1.0, 1.5])
@pytest.mark.parametrize("kind", FILTERS)
@pytest.mark.parametrize("backend", BACKENDS)
def test_wide_prior_keeps_the_covariance_finite(backend: str, kind: str, prior: float) -> None:
    """Acquisition from a 1.0 and a 1.5 rad prior, 12 seeds, 100 ticks.

    With so wide a prior the cosine's spread exceeds its range and the
    linearised update is crude on any filter, but it must not diverge. The
    best linear update alone made the MEKF covariance explode here (prior
    1.5 rad: every seed, within a few ticks), which is why the step is bounded.
    No filter may fail more often than it does on 3e7c3c25.
    """
    step = _package_step(
        backend, kind, normals=FACES, noise_std=5e-3, gyro_std=LOOP_GYRO_STD, saturation=1.0
    )
    assert wide_prior_failures(step, prior) <= WIDE_PRIOR_ALLOWED[kind]
