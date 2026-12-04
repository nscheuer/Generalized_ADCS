"""Cross-backend differential regression tests for CoarseSunSensor (Issue #11)."""

from __future__ import annotations

import numpy as np
import pytest

from GenADCS.backends.cpp.hardware.ADCS_subsystem.sensors import (
    CoarseSunSensor as CppCoarseSunSensor,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import (
    CoarseSunSensor as PyCoarseSunSensor,
)
from GenADCS.backends.rust.hardware.ADCS_subsystem.sensors import (
    CoarseSunSensor as RustCoarseSunSensor,
)


def _make_sensors(sensitivity: float = 1.0):
    identity = np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
    pos = np.zeros(3, dtype=float)
    normal = np.array([0.0, 0.0, 1.0], dtype=float)
    sat = 2.0
    var = 0.01**2
    bias = 0.0
    fov = np.deg2rad(90.0)
    return (
        PyCoarseSunSensor(pos, identity, identity, normal, sensitivity, sat, var, bias, fov),
        CppCoarseSunSensor(pos, identity, identity, normal, sensitivity, sat, var, bias, fov),
        RustCoarseSunSensor(pos, identity, identity, normal, sensitivity, sat, var, bias, fov),
    )


@pytest.mark.parametrize("sun_scale", [1.0, 1.495978707e11])
def test_coarse_sun_sensor_unit_direction_and_sensitivity(sun_scale: float) -> None:
    """CoarseSunSensor normalizes sun_inertial and scales by sensitivity."""
    sensitivity = 1.25
    py_s, cpp_s, rust_s = _make_sensors(sensitivity=sensitivity)
    attitude = np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
    # 30 deg off normal (+z) in the x-z plane
    sun_unit = np.array([0.5, 0.0, np.sqrt(3.0) / 2.0], dtype=float)
    sun = sun_scale * sun_unit
    expected = sensitivity * sun_unit[2]

    for sensor in (py_s, cpp_s, rust_s):
        val = sensor.noiseless_biasfree_measurement(sun, attitude)
        assert np.isclose(val, expected, rtol=1e-12, atol=1e-12)
        assert sensor.availability(sun, attitude, True) is True


def test_coarse_sun_sensor_jacobians_cross_backend() -> None:
    """Attitude Jacobians match across Python, C++, and Rust for 1 AU Sun vectors."""
    py_s, cpp_s, rust_s = _make_sensors(sensitivity=1.0)
    attitude = np.array([0.92387953, 0.0, 0.38268343, 0.0], dtype=float)
    sun = 1.495978707e11 * np.array([0.3, -0.4, 0.8660254], dtype=float)
    dq = np.array([0.999, 0.01, -0.02, 0.03], dtype=float)
    dq /= np.linalg.norm(dq)
    dmrp = np.array([0.01, -0.02, 0.03], dtype=float)
    dvec = np.array([0.01, -0.02, 0.03], dtype=float)

    for method, arg in (
        ("jacobian_relative_quaternion", dq),
        ("jacobian_relative_mrp", dmrp),
        ("jacobian_relative_angle_vector", dvec),
    ):
        py_j = np.asarray(getattr(py_s, method)(sun, attitude, arg))
        cpp_j = np.asarray(getattr(cpp_s, method)(sun, attitude, arg))
        rust_j = np.asarray(getattr(rust_s, method)(sun, attitude, arg))
        np.testing.assert_allclose(cpp_j, py_j, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(rust_j, py_j, rtol=1e-12, atol=1e-12)
