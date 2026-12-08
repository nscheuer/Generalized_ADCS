"""Cross-backend differential checks for the coarse Sun sensor pair.

A regression check only: agreement between backends is not the reference. The
hand-worked expectations live in the conformance and backend tests.
"""

from __future__ import annotations

import numpy as np
import pytest

import GenADCS
from GenADCS.backends.cpp.hardware.ADCS_subsystem.sensors import (
    CoarseSunSensorPair as CppPair,
)
from GenADCS.backends.python.hardware.ADCS_subsystem import AttitudeMEKF
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import (
    CoarseSunSensorPair as PyPair,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import Gyroscope
from GenADCS.backends.rust.hardware.ADCS_subsystem.sensors import (
    CoarseSunSensorPair as RustPair,
)

IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])
ATTITUDE = np.array([0.92387953, 0.0, 0.38268343, 0.0])
MISALIGNMENT = np.array([np.cos(0.05), np.sin(0.05), 0.0, 0.0])


def _pairs():
    args = (np.zeros(3), IDENTITY, MISALIGNMENT, np.array([0.2, -0.3, 0.9]), (0.3, 0.2), 1e-6, 0.01)
    return PyPair(*args), CppPair(*args), RustPair(*args)


@pytest.mark.parametrize(
    "sun", [np.array([0.3, -0.4, 0.8660254]), np.array([-0.3, 0.4, -0.8660254])]
)
def test_readings_and_jacobians_agree(sun: np.ndarray) -> None:
    sun = 1.495978707e11 * sun
    py_s, cpp_s, rust_s = _pairs()
    for method in ("noiseless_biasfree_measurement", "noiseless_biased_measurement"):
        values = [getattr(s, method)(sun, ATTITUDE) for s in (py_s, cpp_s, rust_s)]
        np.testing.assert_allclose(values[1:], values[0], rtol=1e-12, atol=1e-14)
    for method, arg in (
        ("jacobian_relative_quaternion", np.array([0.999, 0.01, -0.02, 0.03]) / np.linalg.norm([0.999, 0.01, -0.02, 0.03])),
        ("jacobian_relative_mrp", np.array([0.01, -0.02, 0.03])),
        ("jacobian_relative_angle_vector", np.array([0.01, -0.02, 0.03])),
    ):
        values = [np.asarray(getattr(s, method)(sun, ATTITUDE, arg)) for s in (py_s, cpp_s, rust_s)]
        np.testing.assert_allclose(values[1], values[0], rtol=1e-12, atol=1e-14)
        np.testing.assert_allclose(values[2], values[0], rtol=1e-12, atol=1e-14)
    information = [np.asarray(s.fisher_information_matrix(sun, ATTITUDE)) for s in (py_s, cpp_s, rust_s)]
    np.testing.assert_allclose(information[1], information[0], rtol=1e-12)
    np.testing.assert_allclose(information[2], information[0], rtol=1e-12)


def test_simulated_readings_and_estimates_agree() -> None:
    """Same seed: clean readings agree everywhere; noisy readings agree between
    Python and Rust, which share noise streams, and to the noise level with
    C++, which draws its own. The MEKF estimates end at the same attitude."""
    sun = np.array([-0.5215, -0.7829, -0.3394])
    sun /= np.linalg.norm(sun)
    radius = 6_878_137.0
    fields = {}
    for backend in ("Python", "C", "Rust"):
        env = GenADCS.Environment(planetary_body=GenADCS.Earth(), ephemeris=GenADCS.DE421())
        speed = float(np.sqrt(env.planetary_body.gravitational_parameter / radius))
        velocity = np.cross(sun, [0.0, 0.0, 1.0])
        velocity *= speed / np.linalg.norm(velocity)
        sensors = [Gyroscope(np.zeros(3), IDENTITY, IDENTITY, 10.0, 1e-10 * np.eye(3), np.zeros(3))]
        sensors += [PyPair(np.zeros(3), IDENTITY, IDENTITY, a, (0.3, 0.2), 1e-6, 0.0) for a in np.eye(3)]
        estimator = AttitudeMEKF(ATTITUDE, np.zeros(3), np.diag([1e-2] * 3 + [1e-6] * 3), 1e-12)
        sat = GenADCS.Satellite(
            GenADCS.SatelliteGeometry(4.0, np.diag([0.0333, 0.0333, 0.00667])),
            adcs=GenADCS.ADCSSubsystem(N=1, sensors=sensors, estimator=estimator),
        )
        state = GenADCS.State(
            GenADCS.AttitudeState(list(ATTITUDE), [0.0, 0.0, 0.0]),
            GenADCS.OrbitalState.from_cartesian(list(radius * sun), list(velocity), 2461000.5),
        )
        fmt = GenADCS.ResultsFormat(
            coarse_sun_sensor_pair_clean=True,
            coarse_sun_sensor_pair_reading=True,
            estimated_attitude=True,
        )
        result = GenADCS.simulate(
            sat, env, GenADCS.DynamicsConfig(forces=[], torques=[]), state,
            GenADCS.CoupledSolver(GenADCS.CoupledRK4Propagator(1.0), tf=30.0, progress=False),
            backend=backend, resultsformat=fmt, seed=11,
        )
        fields[backend] = {k: np.asarray(v) for k, v in result.satellites["sat_000"].fields.items()}
    py, cpp, rust = fields["Python"], fields["C"], fields["Rust"]
    for other in (cpp, rust):
        np.testing.assert_allclose(other["coarse_sun_sensor_pair_clean"], py["coarse_sun_sensor_pair_clean"], atol=1e-12)
    np.testing.assert_allclose(rust["coarse_sun_sensor_pair_reading"], py["coarse_sun_sensor_pair_reading"], atol=1e-12)
    # The filters differ in round-off (finite-difference Jacobians), far below
    # the 3 mrad reading noise.
    np.testing.assert_allclose(rust["estimated_attitude"], py["estimated_attitude"], atol=1e-4)
    np.testing.assert_allclose(cpp["coarse_sun_sensor_pair_reading"], py["coarse_sun_sensor_pair_reading"], atol=1e-2)
    final_dot = abs(cpp["estimated_attitude"][-1] @ py["estimated_attitude"][-1])
    assert final_dot == pytest.approx(1.0, abs=1e-5)  # within 0.5 deg
