"""Python conversion of the native AttitudeEstimate and EstimateHandoffReport."""

import pickle
from importlib import import_module
from typing import Any

import numpy as np
import pytest

from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import Gyroscope

IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])


def _estimate(backend: Any) -> Any:
    p = np.eye(9) * 1e-3
    p[0, 6] = p[6, 0] = 1e-4
    mean = np.r_[0.0, 0.0, 0.0, 0.1, 0.2, 0.3, 1.0, 2.0, 3.0]
    return backend.AttitudeEstimate([2.0, 0.0, 0.0, 0.0], [("attitude", 3), ("rate", 3), ("residual_dipole", 3)], mean, p)


def test_estimate_properties_are_numpy(subsystem_backend: Any) -> None:
    e = _estimate(subsystem_backend)
    np.testing.assert_array_equal(e.quaternion, IDENTITY)
    assert e.quaternion.dtype == np.float64 and e.quaternion.shape == (4,)
    assert e.covariance.shape == (9, 9) and e.mean.shape == (9,)
    assert tuple(e.blocks) == (("attitude", 3), ("rate", 3), ("residual_dipole", 3))
    assert tuple(e.names) == ("attitude", "rate", "residual_dipole")
    for name, value in (("kinds", [0, 1, 4]), ("ids", [-1, -1, -1]), ("sizes", [3, 3, 3]), ("offsets", [0, 3, 6])):
        array = getattr(e, name)
        assert array.dtype == np.int64
        np.testing.assert_array_equal(array, value)
    assert e.dimension == 9
    assert e.slice("residual_dipole") == slice(6, 9, 1)
    mean, cov = e.block("residual_dipole")
    np.testing.assert_array_equal(mean, [1.0, 2.0, 3.0])
    np.testing.assert_array_equal(cov, np.eye(3) * 1e-3)
    with pytest.raises(KeyError):
        e.block("inertia")
    assert "residual_dipole" in repr(e)


def test_estimate_pickles(subsystem_backend: Any) -> None:
    e = _estimate(subsystem_backend)
    back = pickle.loads(pickle.dumps(e))
    assert type(back) is type(e)
    np.testing.assert_array_equal(back.covariance, e.covariance)
    assert tuple(back.blocks) == tuple(e.blocks)


def test_bad_input_raises_value_error(subsystem_backend: Any) -> None:
    b = subsystem_backend
    with pytest.raises(ValueError, match="pairs"):
        b.AttitudeEstimate(IDENTITY, ["attitude", "rate"], np.zeros(6), np.eye(6))
    with pytest.raises(ValueError, match="unknown"):
        b.AttitudeEstimate(IDENTITY, [("attitude", 3), ("orbit", 3)], np.zeros(6), np.eye(6))
    with pytest.raises(ValueError):
        b.AttitudeEstimate(IDENTITY, [("attitude", 3), ("rate", 3)], np.zeros(5), np.eye(6))


def test_report_and_sensor_conversion(subsystem_backend: Any, subsystem_backend_name: str) -> None:
    gyro = Gyroscope(np.zeros(3), IDENTITY, IDENTITY, 10.0, np.eye(3) * 1e-6, np.zeros(3), estimate_bias=True)
    target = subsystem_backend.AugmentedAttitudeMEKF(
        IDENTITY, np.zeros(3), np.eye(12) * 0.5, 1e-6, estimate_residual_dipole=True,
        record=set() if subsystem_backend_name == "cpp" else (),
    )
    estimate = target.export_estimate([gyro])
    assert tuple(estimate.names) == ("attitude", "rate", "sensor_bias:0", "residual_dipole")
    _, report = target.import_estimate(_estimate(subsystem_backend), sensors=[gyro])
    assert type(report).__name__ == "EstimateHandoffReport"
    assert report.copied == ("attitude", "rate", "residual_dipole")
    assert report.kept == ("sensor_bias:0",)
    assert report.dropped == ()
    assert "kept" in repr(report)
    with pytest.raises(ValueError):
        target.export_estimate()


def test_cpp_accepts_native_sensor_records() -> None:
    mod = import_module("GenADCS.backends.cpp.hardware.ADCS_subsystem.estimator.attitude_estimator")
    sensor = mod.Sensor()
    sensor.code = 4
    sensor.estimate_bias = True
    target = mod.AugmentedAttitudeMEKF(IDENTITY, np.zeros(3), np.eye(8), 1e-6, record=set())
    assert tuple(target.export_estimate([sensor]).names) == ("attitude", "rate", "sensor_bias:0")
