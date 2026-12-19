"""A photodiode's baffle limits optical signals before electronic bias and noise."""

from importlib import import_module
from types import ModuleType

import numpy as np
import pytest

import GenADCS as g
from GenADCS.backends.shared.backend_names import BACKENDS

IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])


def _direction(degrees: float) -> np.ndarray:
    angle = np.deg2rad(degrees)
    return np.array([np.cos(angle), np.sin(angle), 0.0])


@pytest.mark.parametrize("half_angle, signal", [(30.0, 0.0), (75.0, 0.5)])
def test_direct_light_and_bias(adcs_api: ModuleType, half_angle: float, signal: float) -> None:
    sensor = import_module(f"{adcs_api.__name__}.sensors").CoarseSunSensor(
        np.zeros(3),
        IDENTITY,
        IDENTITY,
        _direction(0),
        1.0,
        2.0,
        1e-8,
        0.125,
        np.deg2rad(half_angle),
    )
    sun = _direction(60)
    assert sensor.availability(sun, IDENTITY) == (signal > 0.0)
    assert sensor.noiseless_biasfree_measurement(sun, IDENTITY) == pytest.approx(signal)
    assert sensor.noiseless_biased_measurement(sun, IDENTITY) == pytest.approx(signal + 0.125)
    if signal == 0.0:
        row = sensor.jacobian_relative_angle_vector(sun, IDENTITY, np.zeros(3))
        np.testing.assert_array_equal(row, np.zeros(3))


@pytest.mark.parametrize("mount, sees_earth", [(105.0, False), (135.0, True)])
def test_cone_selects_direct_and_reflected_light_independently(
    adcs_api: ModuleType, mount: float, sees_earth: bool
) -> None:
    # The Sun is at 60 degrees and nadir at 180. One ray strikes at 45
    # degrees, the other at 75. Both have positive incidence cosines.
    sensor = import_module(f"{adcs_api.__name__}.sensors").CoarseSunSensor(
        np.zeros(3),
        IDENTITY,
        IDENTITY,
        _direction(mount),
        1.0,
        2.0,
        1e-8,
        0.0,
        np.pi / 3,
        albedo=0.3,
    )
    position = np.array([7e6, 0.0, 0.0])
    sun = 1.5e11 * _direction(60) - position
    reflected = 0.3 * (6378137.0 / 7e6) ** 2 * 0.5 * np.sqrt(0.5) if sees_earth else 0.0
    direct = 0.0 if sees_earth else _direction(mount) @ sun / np.linalg.norm(sun)
    assert sensor.earthshine_measurement(sun, IDENTITY, position) == pytest.approx(reflected)
    assert sensor.noiseless_biasfree_measurement(sun, IDENTITY, position) == pytest.approx(
        direct + reflected
    )


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("half_angle", [30.0, 75.0])
def test_mekf_uses_only_light_inside_the_cone(backend: str, half_angle: float) -> None:
    # At this epoch the Sun is about 59 degrees from -X. An initial
    # one-degree error leaves the Sun on the same side of both cone edges.
    normal = np.array([-1.0, 0.0, 0.0])
    sensor = g.CoarseSunSensor(
        np.zeros(3), IDENTITY, IDENTITY, normal, 1.0, 2.0, 1e-8, 0.0, np.deg2rad(half_angle)
    )
    angle = np.deg2rad(0.5)
    prior = np.array([np.cos(angle), 0.0, 0.0, np.sin(angle)])
    covariance = np.diag([0.02**2] * 3 + [1e-6] * 3)
    estimator = g.AttitudeMEKF(prior.copy(), np.zeros(3), covariance.copy(), 0.0)
    satellite = g.Satellite(
        g.SatelliteGeometry(5.0, 0.05 * np.eye(3)),
        adcs=g.ADCSSubsystem(N=1, sensors=[sensor], estimator=estimator),
    )
    state = g.State(
        g.AttitudeState(IDENTITY, np.zeros(3)),
        g.OrbitalState.from_cartesian([-7e6, 0.0, 0.0], [0.0, 7500.0, 0.0], 2461000.5),
    )
    result = g.simulate(
        satellite,
        g.Environment(ephemeris=g.DE421()),
        g.DynamicsConfig(forces=[], torques=[]),
        state,
        g.CoupledSolver(g.CoupledRK4Propagator(1.0), tf=1.0, progress=False),
        backend=backend,
        seed=7,
        onboard_inputs=g.OnboardInputs(orbit="ideal"),
        resultsformat=g.ResultsFormat(
            relative_sun_vector=True,
            coarse_sun_sensor_clean=True,
            estimated_attitude=True,
            estimated_attitude_covariance=True,
        ),
    )
    fields = result.satellites["sat_000"].fields
    sun = np.asarray(fields["relative_sun_vector"][0], dtype=float)
    cosine = normal @ sun / np.linalg.norm(sun)
    assert 0.45 < cosine < 0.60
    clean = fields["coarse_sun_sensor_clean"][0, 0]
    attitude = fields["estimated_attitude"][0]
    posterior = fields["estimated_attitude_covariance"][0].reshape(3, 3)
    if half_angle == 30.0:
        assert clean == 0.0
        np.testing.assert_allclose(attitude, prior, atol=1e-12, rtol=0.0)
        np.testing.assert_allclose(posterior, covariance[:3, :3], atol=1e-14, rtol=0.0)
    else:
        assert clean == pytest.approx(cosine)
        assert abs(attitude[3]) < 0.5 * abs(prior[3])
        assert posterior[2, 2] < 0.5 * covariance[2, 2]
