"""Python-facing binding tests for the C++ and Rust orbit estimators.

Conversion, attribute access, error mapping and the ADCSSubsystem field are
checked here; numerical behaviour is covered by each backend's native tests.
Expected values are closed forms (point-mass acceleration, a Kalman gain with
diagonal matrices) or the inputs themselves.
"""

from importlib import import_module
from typing import Any

import numpy as np
import pytest

from GenADCS.backends.python.hardware.ADCS_subsystem import OrbitEKF as PyOrbitEKF
from GenADCS.backends.python.hardware.ADCS_subsystem import OrbitGNSS as PyOrbitGNSS

MU = 3.986004418e14
R0 = np.array([6.878e6, 1.0e5, -2.0e5])
V0 = np.array([10.0, 7.5e3, 100.0])
P0 = np.diag([1e6] * 3 + [1.0] * 3)
NOISE = np.diag([100.0] * 3 + [0.01] * 3)
FIELDS = ("estimated_position", "estimated_velocity", "estimated_orbit_covariance")


def _orbit_module(backend_name: str) -> Any:
    return import_module(
        f"GenADCS.backends.{backend_name}.hardware.ADCS_subsystem.estimator.orbit_estimator"
    )


def _record(backend_name: str, names=FIELDS) -> Any:
    return set(names) if backend_name == "cpp" else tuple(names)


def test_classes_are_exported_like_the_attitude_estimators(subsystem_backend: Any) -> None:
    for name in ("OrbitEKF", "OrbitGNSS", "OrbitEstimator", "OrbitEstimate"):
        assert hasattr(subsystem_backend, name)
    assert issubclass(subsystem_backend.OrbitEKF, subsystem_backend.OrbitEstimator)
    assert issubclass(subsystem_backend.OrbitGNSS, subsystem_backend.OrbitEstimator)


def test_ekf_numpy_roundtrip_and_update(subsystem_backend: Any, subsystem_backend_name: str) -> None:
    ekf = subsystem_backend.OrbitEKF(
        list(R0), V0.astype(np.float32), P0, np.zeros((6, 6)),
        gravity_degree=0, measurement_noise_frame="sensor",
        record=_record(subsystem_backend_name),
    )
    np.testing.assert_array_equal(ekf.position, R0)
    np.testing.assert_allclose(ekf.velocity, V0.astype(np.float32))
    np.testing.assert_array_equal(ekf.covariance, P0)
    assert ekf.gravity_degree == 0
    assert ekf.measurement_noise_frame == "sensor"
    assert set(ekf.record) == set(FIELDS)
    estimate = ekf.prepare()
    assert estimate.valid and not estimate.predicted
    z = np.concatenate((R0, ekf.velocity)) + np.array([30.0, -20.0, 10.0, 0.3, -0.1, 0.2])
    updated = ekf.update(estimate, [z], [NOISE], 0.0, 2461000.5)
    gain = np.diag(P0) / (np.diag(P0) + np.diag(NOISE))
    x0 = np.concatenate((R0, ekf.velocity))
    np.testing.assert_allclose(
        np.concatenate((updated.position, updated.velocity)), x0 + gain * (z - x0), rtol=0, atol=1e-8
    )
    assert updated.predicted
    block = updated.to_dict()
    assert set(block) == {"position", "velocity", "covariance", "julian_date"}
    assert block["julian_date"] == 2461000.5
    assert np.asarray(block["covariance"]).shape == (6, 6)


def test_gnss_pass_through_binding(subsystem_backend: Any) -> None:
    gnss = subsystem_backend.OrbitGNSS()
    estimate = gnss.prepare()
    assert not estimate.valid
    assert np.all(np.isnan(estimate.position))
    z = np.concatenate((R0, V0))
    updated = gnss.update(estimate, [np.full(6, np.nan), z], [NOISE, 2 * NOISE], 1.0, 2461000.5)
    np.testing.assert_array_equal(updated.position, R0)
    np.testing.assert_array_equal(updated.covariance, 2 * NOISE)
    assert subsystem_backend.OrbitGNSS(measurement_noise_frame="ecef").measurement_noise_frame == "ecef"


def test_kernels_match_closed_forms(subsystem_backend_name: str) -> None:
    module = _orbit_module(subsystem_backend_name)
    x = np.concatenate((R0, V0))
    derivative = np.asarray(module.two_body_derivative(x, 0))
    np.testing.assert_allclose(derivative[3:], -MU * R0 / np.linalg.norm(R0) ** 3, rtol=1e-14)
    gradient = np.asarray(module.two_body_gradient(R0, 0))
    r = np.linalg.norm(R0)
    expected = MU / r**3 * (3.0 * np.outer(R0, R0) / r**2 - np.eye(3))
    np.testing.assert_allclose(gradient, expected, rtol=1e-13, atol=1e-22)
    x_next, phi = module.rk4_state_and_stm(x, 1.0, 2)
    assert np.asarray(x_next).shape == (6,)
    assert np.asarray(phi).shape == (6, 6)
    np.testing.assert_array_equal(np.asarray(module.measurement_covariance(NOISE, False, 2461000.5)), NOISE)


@pytest.mark.parametrize(
    "kwargs,message",
    (
        ({"covariance": np.eye(5)}, "6"),
        ({"process_noise": -np.eye(6)}, "positive semidefinite"),
        ({"gravity_degree": 3}, "gravity_degree"),
        ({"measurement_noise_frame": "itrs"}, "measurement_noise_frame"),
        ({"record": ("estimated_attitude",)}, "diagnostic"),
    ),
)
def test_invalid_arguments_raise_value_error(
    subsystem_backend: Any, subsystem_backend_name: str, kwargs: dict, message: str
) -> None:
    args = {"covariance": P0, "process_noise": np.zeros((6, 6))}
    args.update(kwargs)
    if "record" in args:
        args["record"] = _record(subsystem_backend_name, args["record"])
    with pytest.raises(ValueError, match=message):
        subsystem_backend.OrbitEKF(R0, V0, args.pop("covariance"), args.pop("process_noise"), **args)


def test_update_rejects_mismatched_lists(subsystem_backend: Any) -> None:
    gnss = subsystem_backend.OrbitGNSS()
    with pytest.raises(ValueError, match="same length"):
        gnss.update(gnss.prepare(), [np.zeros(6)], [NOISE, NOISE], 1.0, 2461000.5)


def test_adcs_subsystem_holds_the_orbit_estimator(
    subsystem_backend: Any, subsystem_backend_name: str
) -> None:
    sensors = import_module(
        f"GenADCS.backends.{subsystem_backend_name}.hardware.ADCS_subsystem.sensors"
    )
    sensor = sensors.GNSS(NOISE, np.zeros(6))
    ekf = subsystem_backend.OrbitEKF(R0, V0, P0, np.zeros((6, 6)))
    adcs = subsystem_backend.ADCSSubsystem(sensors=[sensor], orbit_estimator=ekf, use_estimated_orbit=False)
    assert adcs.orbit_estimator is ekf
    assert adcs.use_estimated_orbit is False
    adcs.use_estimated_orbit = True
    assert adcs.use_estimated_orbit is True
    default = subsystem_backend.ADCSSubsystem()
    assert default.orbit_estimator is None
    assert default.use_estimated_orbit is True
    with pytest.raises(ValueError, match="GNSS"):
        subsystem_backend.ADCSSubsystem(sensors=[], orbit_estimator=ekf)
    with pytest.raises(TypeError, match="OrbitEstimator"):
        subsystem_backend.ADCSSubsystem(sensors=[sensor], orbit_estimator=object())


def test_cpp_simulate_converts_python_orbit_estimators() -> None:
    from GenADCS.backends.cpp.simulate import _to_cpp_orbit_estimator

    module = _orbit_module("cpp")
    converted = _to_cpp_orbit_estimator(
        PyOrbitEKF(R0, V0, P0, np.eye(6), gravity_degree=0, measurement_noise_frame="ecef", record=FIELDS),
        module,
    )
    assert isinstance(converted, module.OrbitEKF)
    np.testing.assert_array_equal(converted.position, R0)
    np.testing.assert_array_equal(converted.process_noise, np.eye(6))
    assert converted.gravity_degree == 0
    assert converted.measurement_noise_frame == "ecef"
    assert set(converted.record) == set(FIELDS)
    gnss = _to_cpp_orbit_estimator(PyOrbitGNSS(record=("estimated_position",)), module)
    assert isinstance(gnss, module.OrbitGNSS)
    assert set(gnss.record) == {"estimated_position"}
