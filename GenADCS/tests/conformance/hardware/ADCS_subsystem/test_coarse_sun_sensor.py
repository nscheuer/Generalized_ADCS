"""Coarse Sun sensor conformance: every backend reads k * max(0, cos(theta)).

Simulations hand the sensor and the filters the satellite-to-Sun vector in
metres, so only its direction may enter the cosine law. Expected values are
worked by hand, with NumPy from the recorded Sun vector, or taken from the
simulated truth attitude, never from a backend. Rotations of 180 degrees have
the matrix 2 a a^T - I in either quaternion convention, so these cases do not
depend on one.
"""

from importlib import import_module
from typing import Any

import numpy as np
import pytest

import GenADCS
from GenADCS.backends.python.hardware.ADCS_subsystem import (
    AttitudeBatchedUKF,
    AttitudeEKF,
    AttitudeMEKF,
    AttitudeSequentialSRUKF,
    AttitudeSequentialUKF,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import (
    CoarseSunSensor as PythonCoarseSunSensor,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import Gyroscope
from GenADCS.backends.shared.backend_names import BACKENDS

AU = 1.495978707e11  # IAU 2012 Resolution B2, metres
HALF = np.sqrt(0.5)
IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])
TURN_XY = np.array([0.0, HALF, HALF, 0.0])  # 180 deg about (1, 1, 0)
TURN_XY_MATRIX = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
SUN = np.array([0.6, 0.0, 0.8])


def _css(
    adcs_api: Any,
    normal: Any,
    *,
    saturation: float = 10.0,
    bias: float = 0.0,
) -> Any:
    return import_module(f"{adcs_api.__name__}.sensors").CoarseSunSensor(
        np.zeros(3),
        IDENTITY.copy(),
        IDENTITY.copy(),
        np.asarray(normal, dtype=float),
        2.0,
        saturation,
        0.01,
        bias,
        np.pi / 2.0,
    )


def test_bias_saturation_and_zero_vector(adcs_api: Any) -> None:
    sun_m = AU * SUN
    biased = _css(adcs_api, (0, 0, 1), bias=0.1)
    np.testing.assert_allclose(
        biased.noiseless_biased_measurement(sun_m, IDENTITY), 1.7, atol=1e-12
    )
    clipped = _css(adcs_api, (0, 0, 1), saturation=1.5)
    np.testing.assert_allclose(
        clipped.noiseless_biasfree_measurement(sun_m, IDENTITY), 1.5, atol=0.0
    )
    # No Sun vector at all gives no signal rather than NaN.
    assert clipped.noiseless_biasfree_measurement(np.zeros(3), IDENTITY) == 0.0


# simulate(): CSS readings against the recorded Sun vector, worked with NumPy.
JD = 2461000.5
# Approximate GCRF Sun direction at JD (DE421), used only to place the orbit.
SUN_DIRECTION_APPROX = np.array([-0.5215, -0.7829, -0.3394])
SUN_DIRECTION_APPROX /= np.linalg.norm(SUN_DIRECTION_APPROX)
RADIUS = 6_878_137.0
# All three faces are lit under TURN_XY.
FACES = np.array([[-1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]])


def _simulate(
    backend: str,
    position: np.ndarray,
    sensors: list[Any],
    attitude: np.ndarray,
    fmt: Any,
    *,
    estimator: Any = None,
    tf: float = 2.0,
) -> Any:
    env = GenADCS.Environment(planetary_body=GenADCS.Earth(), ephemeris=GenADCS.DE421())
    speed = float(np.sqrt(env.planetary_body.gravitational_parameter / RADIUS))
    velocity = speed * np.cross(SUN_DIRECTION_APPROX, [0.0, 0.0, 1.0])
    velocity *= speed / np.linalg.norm(velocity)
    sat = GenADCS.Satellite(
        GenADCS.SatelliteGeometry(4.0, np.diag([0.0333, 0.0333, 0.00667])),
        adcs=GenADCS.ADCSSubsystem(N=1, sensors=sensors, estimator=estimator),
    )
    state = GenADCS.State(
        GenADCS.AttitudeState(list(attitude), [0.0, 0.0, 0.0]),
        GenADCS.OrbitalState.from_cartesian(list(position), list(velocity), JD),
    )
    solver = GenADCS.CoupledSolver(
        GenADCS.CoupledRK4Propagator(1.0), tf=tf, progress=False
    )
    result = GenADCS.simulate(
        sat,
        env,
        GenADCS.DynamicsConfig(forces=[], torques=[]),
        state,
        solver,
        backend=backend,
        resultsformat=fmt,
        seed=7,
        onboard_inputs=GenADCS.OnboardInputs(orbit="ideal"),
    )
    return result.satellites["sat_000"].fields


def _simulate_css(backend: str, position: np.ndarray) -> Any:
    sensors = [
        PythonCoarseSunSensor(
            np.zeros(3), IDENTITY, IDENTITY, face, 1.0, 1.5, 1e-12, 0.0, np.pi / 2.0
        )
        for face in FACES
    ]
    fmt = GenADCS.ResultsFormat(
        relative_sun_vector=True,
        eclipse_state=True,
        coarse_sun_sensor_clean=True,
        coarse_sun_sensor_reading=True,
    )
    return _simulate(backend, position, sensors, TURN_XY, fmt)


@pytest.mark.parametrize("backend", BACKENDS)
def test_simulate_readings_follow_the_sun_direction(backend: str) -> None:
    fields = _simulate_css(backend, RADIUS * SUN_DIRECTION_APPROX)
    assert np.all(np.asarray(fields["eclipse_state"]) > 0.0)
    sun = np.asarray(fields["relative_sun_vector"])
    # The Sun vector is in metres, as the sensor receives it.
    assert np.all(np.linalg.norm(sun, axis=1) > 1e11)
    expected = (
        TURN_XY_MATRIX @ (sun / np.linalg.norm(sun, axis=1, keepdims=True)).T
    ).T @ FACES.T
    assert np.all(expected > 0.3)  # every face lit, none saturated (saturation 1.5)
    np.testing.assert_allclose(
        np.asarray(fields["coarse_sun_sensor_clean"]), expected, atol=1e-9
    )
    np.testing.assert_allclose(
        np.asarray(fields["coarse_sun_sensor_reading"]), expected, atol=1e-4
    )


@pytest.mark.parametrize("backend", BACKENDS)
def test_simulate_dark_face_has_a_reading(backend: str) -> None:
    # At this epoch the Sun is below body +Z. Its direct signal clips to
    # zero, but the electronics still contribute bias and noise in sunlight.
    sensors = [
        PythonCoarseSunSensor(
            np.zeros(3), IDENTITY, IDENTITY, face, 1.0, 1.5, 1e-16, 0.125, np.pi / 2.0
        )
        for face in (FACES[2], -FACES[2])
    ]
    sensors[1].enabled = False
    fmt = GenADCS.ResultsFormat(
        eclipse_state=True,
        relative_sun_vector=True,
        coarse_sun_sensor_clean=True,
        coarse_sun_sensor_reading=True,
    )
    fields = _simulate(backend, RADIUS * SUN_DIRECTION_APPROX, sensors, IDENTITY, fmt)
    assert np.all(np.asarray(fields["eclipse_state"]) > 0.0)
    assert np.all(np.asarray(fields["relative_sun_vector"])[:, 2] < 0.0)
    clean = np.asarray(fields["coarse_sun_sensor_clean"])
    reading = np.asarray(fields["coarse_sun_sensor_reading"])
    np.testing.assert_array_equal(clean[:, 0], 0.0)
    np.testing.assert_allclose(reading[:, 0], 0.125, rtol=0.0, atol=1e-7)
    assert np.isnan(clean[:, 1]).all()
    assert np.isnan(reading[:, 1]).all()


@pytest.mark.parametrize("backend", BACKENDS)
def test_simulate_readings_are_missing_in_eclipse(backend: str) -> None:
    fields = _simulate_css(backend, -RADIUS * SUN_DIRECTION_APPROX)
    assert np.all(np.asarray(fields["eclipse_state"]) == 0.0)
    assert np.all(np.isnan(np.asarray(fields["coarse_sun_sensor_clean"])))
    assert np.all(np.isnan(np.asarray(fields["coarse_sun_sensor_reading"])))


# simulate(): each filter must use the CSS to correct its attitude. The truth is
# inertially fixed at identity; the estimate starts 5 deg off about an axis
# perpendicular to the Sun line, which a gyro cannot see but the CSS can. The
# reference is the simulated truth: the angle between the Sun direction in body
# axes under the truth and under the estimate.
_START_AXIS = np.cross(SUN_DIRECTION_APPROX, [0.0, 0.0, 1.0])
_START_AXIS /= np.linalg.norm(_START_AXIS)
_START = np.r_[np.cos(np.deg2rad(2.5)), np.sin(np.deg2rad(2.5)) * _START_AXIS]
_P6 = np.diag([np.deg2rad(10.0) ** 2] * 3 + [1e-6] * 3)
_P7 = np.diag([np.deg2rad(5.0) ** 2] * 4 + [1e-6] * 3)
FILTERS = {
    "MEKF": lambda: AttitudeMEKF(_START, np.zeros(3), _P6, 1e-12),
    "EKF": lambda: AttitudeEKF(_START, np.zeros(3), _P7, 1e-12),
    "SequentialUKF": lambda: AttitudeSequentialUKF(_START, np.zeros(3), _P6, 1e-12),
    "BatchedUKF": lambda: AttitudeBatchedUKF(_START, np.zeros(3), _P6, 1e-12),
    "SequentialSRUKF": lambda: AttitudeSequentialSRUKF(_START, np.zeros(3), _P6, 1e-12),
}


def _sun_in_body(q: np.ndarray) -> np.ndarray:
    # R(q)^T s for a scalar-first unit q. The truth stays at identity, so the
    # angle between the truth and estimate results does not depend on whether q
    # maps body to inertial or the reverse.
    w, v = q[0], q[1:]
    s = SUN_DIRECTION_APPROX
    return s - 2.0 * w * np.cross(v, s) + 2.0 * np.cross(v, np.cross(v, s))


@pytest.mark.parametrize("name", FILTERS)
@pytest.mark.parametrize("backend", BACKENDS)
def test_simulate_filters_use_coarse_sun_sensors(backend: str, name: str) -> None:
    sensors = [
        Gyroscope(np.zeros(3), IDENTITY, IDENTITY, 10.0, 1e-10 * np.eye(3), np.zeros(3))
    ]
    sensors += [
        PythonCoarseSunSensor(
            np.zeros(3), IDENTITY, IDENTITY, n, 1.0, 1.5, 1e-4, 0.0, np.pi / 2.0
        )
        for n in np.vstack((np.eye(3), -np.eye(3)))
    ]
    fmt = GenADCS.ResultsFormat(satellite_attitude=True, estimated_attitude=True)
    fields = _simulate(
        backend,
        RADIUS * SUN_DIRECTION_APPROX,
        sensors,
        IDENTITY,
        fmt,
        estimator=FILTERS[name](),
        tf=20.0,
    )
    truth = np.asarray(fields["satellite_attitude"])
    estimate = np.asarray(fields["estimated_attitude"])
    errors = [
        np.rad2deg(np.arccos(np.clip(_sun_in_body(t) @ _sun_in_body(e), -1.0, 1.0)))
        for t, e in zip(truth, estimate)
    ]
    assert np.allclose(truth, IDENTITY, atol=1e-6)
    assert errors[-1] < 0.5, f"Sun-direction error {errors[-1]:.3f} deg (start 5 deg)"
