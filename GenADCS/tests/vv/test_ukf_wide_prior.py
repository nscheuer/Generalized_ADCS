"""Independent V&V of the UKF sigma spread for attitude priors wider than 58.6 deg.

Sigma points more than 143.6 deg from the estimate fold back in the rotation
chart, so the filters shrink the sigma spread for wide attitude priors. These
tests check that the shrunk sigma set still represents the prior covariance.

Two references, both written here in numpy and independent of the GenADCS
estimator code:

* a scaled unscented transform on the 6-state error ``[delta_theta, delta_omega]``
  that shrinks gamma to ``limit / max_i |L[:3, i]|`` and recomputes the weights
  (the v0.2.2 rule), for one prediction;
* truth and readings for a cold start from a 1 rad per axis prior with a gyro, a
  magnetometer and a star tracker reading at the first tick only.

Conventions: scalar-first quaternion ``q_body<-inertial``, left error
``q_true = Exp(e) * q_hat``, kinematics ``q(t + dt) = Exp(-w dt) * q(t)``.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any, cast

import numpy as np
import pytest

from GenADCS.backends.python.environment import Environment
from GenADCS.backends.python.environment.ephemeris import EphemerisModel
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import (
    AutonomousStarTracker,
    Gyroscope,
    Magnetometer,
    Sensor,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors.sensor_sampling import (
    prepare_sensors,
)

IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])
CHART_LIMIT = 2.0 * np.arcsin(0.95)  # 143.6 deg
BACKENDS = ("python", "cpp", "rust")
FILTERS = ("ukf", "srukf", "batched_ukf")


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


def _rotation_mean(qs: list[np.ndarray], weights: np.ndarray) -> np.ndarray:
    mean = qs[0]
    for _ in range(200):
        r = np.zeros(3)
        for q, weight in zip(qs, weights):
            r += weight * _qlog(_qmul(q, _qinv(mean)))
        mean = _qmul(_qexp(r), mean)
        mean /= np.sqrt(mean @ mean)
        if np.sqrt(r @ r) < 1e-15:
            break
    return mean


def _reference_predict(q, w, p, psd, dt, alpha=1.0, beta=2.0, kappa=0.0):
    """One unscented prediction with the v0.2.2 sigma-spread rule."""
    n = 6
    root = np.linalg.cholesky(p)
    gamma = alpha * np.sqrt(n + kappa)
    largest = np.linalg.norm(root[:3], axis=0).max()
    gamma = min(gamma, CHART_LIMIT / largest)
    scale = gamma**2
    w_m = np.full(2 * n + 1, 0.5 / scale)
    w_m[0] = (scale - n) / scale
    w_c = w_m.copy()
    w_c[0] = w_m[0] + 1.0 - scale / (n + kappa) + beta
    qs, ws = [q], [w]
    for sign in (1.0, -1.0):
        for i in range(n):
            qs.append(_qmul(_qexp(sign * gamma * root[:3, i]), q))
            ws.append(w + sign * gamma * root[3:, i])
    q_prop = [_qmul(_qexp(-wk * dt), qk) for qk, wk in zip(qs, ws)]
    q_mean = _rotation_mean(q_prop, w_m)
    w_mean = w_m @ np.array(ws)
    dev = np.array(
        [np.concatenate((_qlog(_qmul(qk, _qinv(q_mean))), wk - w_mean)) for qk, wk in zip(q_prop, ws)]
    )
    noise = np.zeros((6, 6))
    noise[:3, :3] = psd * dt**3 / 3.0
    noise[:3, 3:] = noise[3:, :3] = -psd * dt**2 / 2.0
    noise[3:, 3:] = psd * dt
    p_pred = (dev.T * w_c) @ dev + noise
    return q_mean, w_mean, 0.5 * (p_pred + p_pred.T)


def _angle(qa: np.ndarray, qb: np.ndarray) -> float:
    return float(np.linalg.norm(_qlog(_qmul(np.asarray(qa), _qinv(np.asarray(qb))))))


# ---------------------------------------------------------------------------
# Package kernels
# ---------------------------------------------------------------------------


def _module(backend: str) -> Any:
    base = f"GenADCS.backends.{backend}.hardware.ADCS_subsystem.estimator.attitude_estimator"
    return import_module(f"{base}._attitude_estimator" if backend == "cpp" else base)


def _package_predict(backend: str, kind: str):
    if backend == "python":
        name = {"ukf": "sequential_ukf", "srukf": "sequential_srukf", "batched_ukf": "batched_ukf"}
        mod = import_module(
            "GenADCS.backends.python.hardware.ADCS_subsystem.estimator.attitude_estimator."
            f"attitude_{name[kind]}"
        )
        return mod.predict
    return getattr(_module(backend), f"{kind}_predict")


GYRO_STD, MAG_STD, TRACKER_STD = 1e-4, 1e-2, 1e-3
FIELD = np.array([0.3, -0.5, 0.8]) / np.linalg.norm([0.3, -0.5, 0.8])


def _package_step(backend: str, kind: str):
    """Return f(q, w, P, psd, dt, readings) -> (q, w, P): gyro 0:3, magnetometer 3:6, star tracker 6:10."""
    sensors: list[Sensor] = [
        Gyroscope(np.zeros(3), IDENTITY, IDENTITY, 10.0, np.eye(3) * GYRO_STD**2, np.zeros(3)),
        Magnetometer(np.zeros(3), IDENTITY, IDENTITY, 10.0, np.eye(3) * MAG_STD**2, np.zeros(3)),
        AutonomousStarTracker(
            np.zeros(3), IDENTITY, IDENTITY, 10.0, np.eye(3) * TRACKER_STD**2, np.zeros(3)
        ),
    ]
    config = prepare_sensors(
        sensors,
        Environment(
            ephemeris=cast(EphemerisModel, object()), magnetic_field=cast(Any, object())
        ),
    )
    references = np.array([FIELD, np.zeros(3), np.zeros(3)])
    if backend == "python":
        name = {"ukf": "sequential_ukf", "srukf": "sequential_srukf", "batched_ukf": "batched_ukf"}
        step = import_module(
            "GenADCS.backends.python.hardware.ADCS_subsystem.estimator.attitude_estimator."
            f"attitude_{name[kind]}"
        ).step
        return lambda q, w, p, psd, dt, z: step(q, w, p, psd, dt, z, config, references=references)
    native = _module(backend)
    step = getattr(native, f"{kind}_step")
    if backend == "rust":
        return lambda q, w, p, psd, dt, z: step(q, w, p, psd, dt, z, config, references)
    native_sensors = []
    for i, std in enumerate((GYRO_STD, MAG_STD, TRACKER_STD)):
        item = native.Sensor()
        item.code = int(config[0][i])
        item.offset = int(config[9][i])
        item.noise_cholesky = np.eye(3) * std
        if item.code == 1:
            item.reference = FIELD
            item.saturation = 10.0
        native_sensors.append(item)
    return lambda q, w, p, psd, dt, z: step(q, w, p, psd, dt, z, native_sensors)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kind", FILTERS)
@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("sigma", (0.3, 2.0))
def test_prediction_matches_numpy_unscented_reference(backend: str, kind: str, sigma: float) -> None:
    """One 1 s prediction while rotating, theta-omega correlated prior.

    At 0.3 rad the sigma spread is not limited and the reference is the textbook
    unscented transform. At 2 rad the spread is limited by the chart, the centre
    weight is about -3, and the package quaternion mean stops with a residual
    near 1e-6 (the reference iterates to 1e-15), which moves the mean by about
    1e-5 rad. The tolerance there is 1e-4; clipping only the attitude offsets
    instead gives errors of order 1.
    """
    predict = _package_predict(backend, kind)
    q0 = _qexp(np.array([0.3, -0.2, 0.5]))
    w0 = np.array([0.05, -0.02, 0.03])
    p0 = np.diag([sigma**2, 0.8 * sigma**2, 1.2 * sigma**2, 4e-4, 2e-4, 3e-4])
    p0[0, 3] = p0[3, 0] = 0.4 * sigma * 0.02
    p0[1, 2] = p0[2, 1] = 0.3 * sigma**2
    psd = np.diag([1e-6, 2e-6, 1.5e-6])
    tolerance = 1e-10 if sigma < 1.0 else 1e-4
    for alpha in (1.0, 0.5):
        q_ref, w_ref, p_ref = _reference_predict(q0, w0, p0, psd, 1.0, alpha=alpha)
        q1, w1, p1 = predict(q0, w0, p0, psd, 1.0, alpha, 2.0, 0.0)
        assert _angle(q1, q_ref) < tolerance
        np.testing.assert_allclose(w1, w_ref, atol=1e-12)
        np.testing.assert_allclose(p1, p_ref, atol=tolerance * np.abs(p_ref).max())


@pytest.mark.parametrize("kind", FILTERS)
@pytest.mark.parametrize("backend", BACKENDS)
def test_cold_start_keeps_the_star_tracker_fix(backend: str, kind: str) -> None:
    """20 seeds, 1 rad per axis prior, gyro + magnetometer every tick, star tracker at tick 0 only.

    The star tracker fix at tick 0 must survive the later magnetometer updates:
    the attitude error stays near the 1 mrad tracker noise and the filter's
    attitude covariance stays consistent with it.
    """
    step = _package_step(backend, kind)
    seeds, ticks, dt = 20, 40, 1.0
    psd = np.eye(3) * 1e-10
    w_true = np.array([0.01, -0.02, 0.005])
    errors = np.empty((seeds, ticks))
    nees = np.empty((seeds, ticks))
    for seed in range(seeds):
        rng = np.random.default_rng(seed)
        q_true = _qexp(rng.normal(size=3))
        q, w, p = IDENTITY.copy(), np.zeros(3), np.diag([1.0] * 3 + [1e-4] * 3)
        for k in range(ticks):
            q_true = _qmul(_qexp(-w_true * dt), q_true)
            readings = np.full(10, np.nan)
            readings[0:3] = w_true + rng.normal(size=3) * GYRO_STD
            readings[3:6] = _rotm(q_true) @ FIELD + rng.normal(size=3) * MAG_STD
            if k == 0:
                readings[6:10] = _qmul(_qexp(rng.normal(size=3) * TRACKER_STD), q_true)
            q, w, p = (np.asarray(x, float) for x in step(q, w, p, psd, dt, readings))
            error = _qlog(_qmul(q_true, _qinv(q)))
            errors[seed, k] = np.linalg.norm(error) / np.sqrt(3.0)
            nees[seed, k] = error @ np.linalg.solve(p[:3, :3], error)
    rms = np.sqrt(np.mean(errors**2, axis=0))
    assert rms.max() < 2e-3, f"RMS attitude error per tick: {rms}"
    # Mean attitude NEES over 20 seeds: 3 degrees of freedom, so the sum is
    # chi-square with 60. These are its 0.1% and 99.9% points, divided by 20.
    mean_nees = nees.mean(axis=0)
    assert np.all((1.58 < mean_nees) & (mean_nees < 4.98)), f"mean attitude NEES per tick: {mean_nees}"
