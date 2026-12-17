"""Cross-backend conformance tests for AttitudeBatchedUKF."""

from importlib import import_module
from typing import Any, cast

import numpy as np
import pytest

from GenADCS.backends.python.environment import Environment
from GenADCS.backends.python.environment.ephemeris import EphemerisModel
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import (
    AutonomousStarTracker,
    Gyroscope,
    Sensor,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors.sensor_sampling import (
    prepare_sensors,
)

IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])


def _backend_name(adcs_api: Any) -> str:
    return adcs_api.__name__.split(".")[2]


def _batched_ukf_kernels(adcs_api: Any) -> tuple[Any, Any, Any]:
    name = _backend_name(adcs_api)
    if name == "python":
        mod = import_module(
            "GenADCS.backends.python.hardware.ADCS_subsystem.estimator.attitude_estimator.attitude_batched_ukf"
        )
        return mod.predict, mod.step, None
    if name == "cpp":
        mod = import_module(
            "GenADCS.backends.cpp.hardware.ADCS_subsystem.estimator.attitude_estimator._attitude_estimator"
        )
        return mod.batched_ukf_predict, mod.batched_ukf_step, mod.Sensor
    mod = import_module(
        "GenADCS.backends.rust.hardware.ADCS_subsystem.estimator.attitude_estimator"
    )
    return mod.batched_ukf_predict, mod.batched_ukf_step, None


def _build_sensors(sensor_cls: Any) -> Any:
    gyro = Gyroscope(np.zeros(3), IDENTITY, IDENTITY, 10.0, np.eye(3) * 1e-6, np.zeros(3))
    tracker = AutonomousStarTracker(
        np.zeros(3), IDENTITY, IDENTITY, 10.0, np.eye(3) * 1e-6, np.zeros(3)
    )
    if sensor_cls is None:
        return prepare_sensors(
            cast(list[Sensor], [gyro, tracker]),
            Environment(ephemeris=cast(EphemerisModel, object())),
        )
    s_gyro = sensor_cls()
    s_gyro.code = 0
    s_gyro.offset = 0
    s_gyro.noise_cholesky = np.eye(3) * 1e-3
    s_tracker = sensor_cls()
    s_tracker.code = 2
    s_tracker.offset = 3
    s_tracker.noise_cholesky = np.eye(3) * 1e-3
    return [s_gyro, s_tracker]


def _star_trackers(sensor_cls: Any, sigmas: list[float]) -> Any:
    """One identity-mounted star tracker per noise sigma (rad)."""
    if sensor_cls is None:
        trackers = [
            AutonomousStarTracker(
                np.zeros(3), IDENTITY, IDENTITY, 10.0, np.eye(3) * s**2, np.zeros(3)
            )
            for s in sigmas
        ]
        return prepare_sensors(
            cast(list[Sensor], trackers),
            Environment(ephemeris=cast(EphemerisModel, object())),
        )
    out = []
    for i, s in enumerate(sigmas):
        tracker = sensor_cls()
        tracker.code = 2
        tracker.offset = 4 * i
        tracker.noise_cholesky = np.eye(3) * s
        out.append(tracker)
    return out


def _rotated_prior(d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Prior with attitude block U diag(d) U^T and rate block 1e-4 I, and U."""
    axis = np.array([1.0, 2.0, 3.0]) / np.sqrt(14.0)
    k = np.array(
        [[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]]
    )
    u = np.eye(3) + np.sin(0.7) * k + (1.0 - np.cos(0.7)) * k @ k
    p = np.eye(6) * 1e-4
    p[:3, :3] = u @ np.diag(d) @ u.T
    p[:3, :3] = 0.5 * (p[:3, :3] + p[:3, :3].T)
    return p, u


def test_batched_ukf_constructor_and_prepare_conformance(adcs_api: Any) -> None:
    record: Any = (
        {"estimated_rate"} if _backend_name(adcs_api) == "cpp" else ("estimated_rate",)
    )
    ukf = adcs_api.AttitudeBatchedUKF(
        np.array([2.0, 0.0, 0.0, 0.0]),
        np.array([0.1, -0.2, 0.3]),
        np.eye(6) * 0.1,
        1e-5,
        alpha=0.5,
        beta=2.0,
        kappa=0.0,
        record=record,
    )
    q, w, p, a = ukf.prepare()
    assert (q.shape, w.shape, p.shape, a.shape) == ((4,), (3,), (6, 6), (3, 3))
    np.testing.assert_allclose(q, IDENTITY, atol=1e-14)
    np.testing.assert_allclose(w, [0.1, -0.2, 0.3], atol=1e-14)
    np.testing.assert_allclose(p, np.eye(6) * 0.1, atol=1e-14)
    np.testing.assert_allclose(a, np.eye(3) * 1e-5, atol=1e-14)
    np.testing.assert_allclose(ukf.ukf_params, [0.5, 2.0, 0.0], atol=1e-14)


def test_batched_ukf_invalid_inputs_raise_errors(adcs_api: Any) -> None:
    w = np.zeros(3)
    p = np.eye(6) * 0.1
    psd = np.eye(3) * 1e-5

    with pytest.raises((ValueError, TypeError)):
        adcs_api.AttitudeBatchedUKF(IDENTITY, w, np.eye(7), psd)
    bad_asym = np.eye(6) * 0.1
    bad_asym[0, 1] = 0.05
    with pytest.raises(ValueError):
        adcs_api.AttitudeBatchedUKF(IDENTITY, w, bad_asym, psd)
    bad_neg = np.eye(6) * 0.1
    bad_neg[0, 0] = -1.0
    with pytest.raises(ValueError):
        adcs_api.AttitudeBatchedUKF(IDENTITY, w, bad_neg, psd)


def test_batched_ukf_predict_and_step_conformance(adcs_api: Any) -> None:
    predict_fn, step_fn, sensor_cls = _batched_ukf_kernels(adcs_api)
    q0 = np.array([0.9984379, 0.04997396, -0.02498698, 0.00999479])
    q0 /= np.linalg.norm(q0)
    w0 = np.array([0.15, -0.08, 0.04])
    p0 = np.eye(6) * 0.05
    psd = np.diag([1e-5, 2e-5, 1.5e-5])

    q1, w1, p1 = predict_fn(q0, w0, p0, psd, 0.25)
    np.testing.assert_allclose(np.linalg.norm(q1), 1.0, atol=1e-14)
    np.testing.assert_allclose(w1, w0, atol=1e-14)
    np.testing.assert_allclose(p1, p1.T, atol=1e-13)
    assert np.linalg.eigvalsh(p1).min() >= -1e-12

    sensors = _build_sensors(sensor_cls)
    readings = np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0])
    q2, w2, p2 = step_fn(q1, w1, p1, psd, 0.1, readings, sensors)
    assert np.linalg.norm(w2) < np.linalg.norm(w1)
    assert np.linalg.norm(q2[1:]) < np.linalg.norm(q1[1:])
    assert np.linalg.eigvalsh(p2).min() >= -1e-12


def test_batched_ukf_star_tracker_update_on_ill_conditioned_prior(
    adcs_api: Any,
) -> None:
    """P_zz = P_a + R with cond 7e8. The star tracker sees the attitude error
    directly and the reading equals the estimate, so the unscented update must
    give the information-form posterior U diag(d r / (d + r)) U^T."""
    _, step_fn, sensor_cls = _batched_ukf_kernels(adcs_api)
    d = np.array([7e-3, 1e-6, 9e-12])
    r = 1e-12
    p0, u = _rotated_prior(d)
    _, _, p1 = step_fn(
        IDENTITY,
        np.zeros(3),
        p0,
        np.zeros((3, 3)),
        0.0,
        IDENTITY.copy(),
        _star_trackers(sensor_cls, [np.sqrt(r)]),
    )
    exact = u @ np.diag(d * r / (d + r)) @ u.T
    np.testing.assert_allclose(
        p1[:3, :3], exact, rtol=0.0, atol=1e-4 * np.abs(exact).max()
    )
    np.testing.assert_allclose(p1[3:, 3:], np.eye(3) * 1e-4, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(p1[:3, 3:], 0.0, rtol=0.0, atol=1e-12)


@pytest.mark.parametrize("sigma", [1e-5, 2e-6])
def test_batched_ukf_two_star_trackers_match_information_form(
    adcs_api: Any, sigma: float
) -> None:
    """Stacked P_zz = [[P+R, P], [P, P+R]] has cond 2p/r (5e7 and 1.25e9). The
    posterior attitude variance must be (1/p + 2/r)^-1 on every axis."""
    _, step_fn, sensor_cls = _batched_ukf_kernels(adcs_api)
    p_att = 0.05**2
    r = sigma**2
    p0 = np.eye(6) * 1e-4
    p0[:3, :3] = np.eye(3) * p_att
    _, _, p1 = step_fn(
        IDENTITY,
        np.zeros(3),
        p0,
        np.zeros((3, 3)),
        0.0,
        np.concatenate([IDENTITY, IDENTITY]),
        _star_trackers(sensor_cls, [sigma, sigma]),
    )
    exact = p_att * r / (r + 2.0 * p_att)
    np.testing.assert_allclose(
        p1[:3, :3], np.eye(3) * exact, rtol=0.0, atol=1e-4 * exact
    )
    np.testing.assert_allclose(p1[3:, 3:], np.eye(3) * 1e-4, rtol=0.0, atol=1e-12)


@pytest.mark.parametrize("count", [3, 86], ids=["9-rows", "258-rows"])
def test_batched_and_sequential_gyro_posteriors(adcs_api: Any, count: int) -> None:
    """Independent rate readings give an exact linear posterior in both filters."""
    from .test_attitude_sequential_ukf import _ukf_kernels

    _, batched, sensor_cls = _batched_ukf_kernels(adcs_api)
    _, sequential, _ = _ukf_kernels(adcs_api)
    noise = 0.25
    if sensor_cls is None:
        gyros: list[Sensor] = [
            Gyroscope(np.zeros(3), IDENTITY, IDENTITY, 10.0, np.eye(3) * noise, np.zeros(3))
            for _ in range(count)
        ]
        sensors = prepare_sensors(
            gyros, Environment(ephemeris=cast(EphemerisModel, object()))
        )
    else:
        sensors = []
        for i in range(count):
            sensor = sensor_cls()
            sensor.code = 0
            sensor.offset = 3 * i
            sensor.noise_cholesky = np.eye(3) * np.sqrt(noise)
            sensors.append(sensor)

    readings = np.zeros(3 * count)
    readings[-3:] = [0.25, -0.5, 1.0]
    variance = 1.0 / (1.0 / 0.1 + count / noise)
    expected_rate = variance * readings[-3:] / noise
    for update in (batched, sequential):
        _, rate, covariance = update(
            IDENTITY, np.zeros(3), np.eye(6) * 0.1, np.zeros((3, 3)), 0.0, readings, sensors
        )
        np.testing.assert_allclose(rate, expected_rate, rtol=0.0, atol=1e-12)
        np.testing.assert_allclose(
            covariance[3:, 3:], np.eye(3) * variance, rtol=0.0, atol=1e-12
        )
