"""Tracker availability and quaternion scaling with an independent gyro update."""

from importlib import import_module
from types import ModuleType

import numpy as np
import pytest

from GenADCS.tests.conformance.hardware.ADCS_subsystem.estimators.test_augmented_attitude_ukf import (
    _build_sensors,
)
from GenADCS.tests.conformance.hardware.ADCS_subsystem.test_attitude_batched_ukf import (
    _batched_ukf_kernels,
)
from GenADCS.tests.conformance.hardware.ADCS_subsystem.test_attitude_ekf import (
    _ekf_kernels,
)
from GenADCS.tests.conformance.hardware.ADCS_subsystem.test_attitude_sequential_srukf import (
    _srukf_kernels,
)
from GenADCS.tests.conformance.hardware.ADCS_subsystem.test_attitude_sequential_ukf import (
    _ukf_kernels,
)

FILTERS = ("MEKF", "EKF", "UKF", "SRUKF", "batched", "augMEKF", "augUKF", "augSRUKF")
IDENTITY = np.array([1.0, 0, 0, 0])
ZERO = np.zeros(3)
GYRO_READING = np.array([0.005, -0.001, 0.003])
TRACKER_READING = np.array([np.cos(0.05), np.sin(0.05), 0.0, 0.0])


def _step(api: ModuleType, name: str, reading: np.ndarray) -> tuple[np.ndarray, ...]:
    backend = api.__name__.split(".")[2]
    mod = import_module(f"{api.__name__}.estimator.attitude_estimator")
    sensors, cfg = _build_sensors(api)
    observed = np.concatenate((GYRO_READING, reading))
    if name in ("MEKF", "EKF", "UKF", "SRUKF", "batched"):
        step = {
            "MEKF": mod.step,
            "EKF": _ekf_kernels(api)[2],
            "UKF": _ukf_kernels(api)[1],
            "SRUKF": _srukf_kernels(api)[1],
            "batched": _batched_ukf_kernels(api)[1],
        }[name]
        p = (
            np.eye(6) * 1e-3
            if name != "EKF"
            else np.diag([0.0] + [2.5e-4] * 3 + [1e-3] * 3)
        )
        return step(IDENTITY, ZERO, p, np.zeros((3, 3)), 0.0, observed, cfg)
    kind = name[3:]
    est = getattr(api, "AugmentedAttitude" + kind)(
        IDENTITY, ZERO, np.eye(9) * 1e-3, 0.0, sensor_bias_psd=1e-7, inertia=np.eye(3)
    )
    aug, noise, meta, bias, inertia = est.build_augmented_config(sensors=sensors)
    step = getattr(
        mod, "step_augmented" + ("" if kind == "MEKF" else "_" + kind.lower())
    )
    kw = {"references": np.eye(3)} if backend == "python" else {}
    return step(
        IDENTITY,
        ZERO,
        aug,
        np.eye(9) * 1e-3,
        np.zeros((3, 3)),
        noise,
        meta,
        bias,
        inertia,
        np.zeros(3),
        np.zeros(3),
        0.0,
        observed,
        cfg,
        **kw,
    )


def _check_gyro_only(kind: str, result: tuple[np.ndarray, ...]) -> None:
    """The gyro measures rate, plus unknown bias only in an augmented filter."""
    variance = 1e-3
    noise = 1e-6
    augmented = kind.startswith("aug")
    n = 7 if kind == "EKF" else (9 if augmented else 6)
    prior = variance * np.eye(n)
    if kind == "EKF":
        # Tangent rotation maps to twice the vector part of a quaternion.
        prior[0, 0] = 0.0
        prior[1:4, 1:4] *= 0.25
    h = np.zeros((3, n))
    offset = 4 if kind == "EKF" else 3
    h[:, offset : offset + 3] = np.eye(3)
    if augmented:
        h[:, 6:9] = np.eye(3)
    gain = prior @ h.T / ((2 if augmented else 1) * variance + noise)
    expected = prior - gain @ h @ prior
    estimate = gain @ GYRO_READING
    actual = np.concatenate(result[1:-1])
    np.testing.assert_allclose(result[0], IDENTITY, rtol=0, atol=1e-13)
    np.testing.assert_allclose(actual, estimate[offset:], rtol=0, atol=1e-13)
    np.testing.assert_allclose(result[-1], expected, rtol=0, atol=1e-14)


@pytest.mark.parametrize("kind", FILTERS)
def test_unavailable_tracker_leaves_gyro_update(
    adcs_api: ModuleType, kind: str
) -> None:
    for reading in (
        np.full(4, np.nan),
        np.array([1.0, np.nan, 0.0, 0.0]),
        np.array([1.0, np.inf, 0.0, 0.0]),
    ):
        _check_gyro_only(kind, _step(adcs_api, kind, reading))


@pytest.mark.parametrize("kind", FILTERS)
def test_scaled_tracker_quaternion(adcs_api: ModuleType, kind: str) -> None:
    # On a single axis the measurement is a 0.1 rad correction in the
    # tangent frame. The direct EKF adds half of it before normalization.
    half = 0.05 * 1e-3 / (1e-3 + 1e-6)
    expected = np.array([np.cos(half), np.sin(half), 0.0, 0.0])
    if kind == "EKF":
        expected = np.array([1.0, half, 0.0, 0.0]) / np.hypot(1.0, half)
    index = 1 if kind == "EKF" else 0
    for factor in (1.0, -2.0, 1e-14):
        result = _step(adcs_api, kind, factor * TRACKER_READING)
        np.testing.assert_allclose(result[0], expected, rtol=0, atol=1e-10)
        assert np.isfinite(result[-1]).all()
        # The observed axis gains information. A valid identity reading
        # also reduces its uncertainty despite the absence of a rotation.
        assert 0.0 < result[-1][index, index] < 1.1e-6
    identity = _step(adcs_api, kind, IDENTITY)
    np.testing.assert_allclose(identity[0], IDENTITY, rtol=0, atol=1e-13)
    assert 0.0 < identity[-1][index, index] < 1.1e-6


@pytest.mark.parametrize("kind", FILTERS)
def test_zero_tracker_contributes_no_information(
    adcs_api: ModuleType, kind: str
) -> None:
    # A four-zero quaternion encodes no attitude. The simultaneous gyro
    # update must survive, with its entire posterior covariance intact.
    _check_gyro_only(kind, _step(adcs_api, kind, np.zeros(4)))
