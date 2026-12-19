"""First attitude fix and uncertainty when only one tilted photodiode is lit."""

from typing import Any

import numpy as np
import pytest

import GenADCS as g
from GenADCS.backends.python.helpers.math.time import utc_jd_to_tdb_jd
from GenADCS.backends.shared.backend_names import BACKENDS


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("kind", (g.AttitudeQUEST, g.AttitudeTRIAD, g.AttitudeREQUEST))
@pytest.mark.parametrize("noise", (1e-3, 1e-9))
def test_tilted_face_at_normal_incidence(backend: str, kind: Any, noise: float) -> None:
    epoch = 2461000.5
    ephemeris = g.DE421()
    sun = ephemeris.sun_position_eci(utc_jd_to_tdb_jd(epoch))
    sun = sun / np.linalg.norm(sun)
    tangent = np.cross([0.0, 0.0, 1.0], sun)
    orbit = g.OrbitalState.from_cartesian(
        7e6 * sun, 7500.0 * tangent / np.linalg.norm(tangent), epoch
    )
    # At local noon the spacecraft-to-Sun direction is also sun. Choose the
    # inertial-to-body quaternion carrying it exactly onto the first normal.
    normal = np.array([3.0, 4.0, 5.0]) / np.sqrt(50.0)
    q = np.concatenate(([1.0 + sun @ normal], np.cross(sun, normal)))
    q /= np.linalg.norm(q)
    identity = np.array([1.0, 0.0, 0.0, 0.0])
    mount = (np.zeros(3), identity, identity)
    magnetometer = g.Magnetometer(*mount, 1.0, 1e-30 * np.eye(3), np.zeros(3))
    faces = [
        g.CoarseSunSensor(*mount, axis, 1.0, 10.0, noise**2, 0.0, np.pi / 2)
        for axis in (normal, -normal)
    ]
    satellite = g.Satellite(
        g.SatelliteGeometry(5.0, 0.125 * np.eye(3), []),
        g.ADCSSubsystem(N=1, sensors=[magnetometer, *faces], estimator=kind()),
    )
    result = (
        g.simulate(
            satellite,
            g.Environment(magnetic_field=g.IGRF14(), ephemeris=ephemeris),
            g.DynamicsConfig(forces=[], torques=[]),
            g.State(g.AttitudeState(q, np.zeros(3)), orbit),
            g.CoupledSolver(g.CoupledRK4Propagator(0.25), tf=0.25, progress=False),
            onboard_inputs=g.OnboardInputs(orbit="ideal"),
            model_satellite=satellite,
            backend=backend,
            seed=3101,
            resultsformat=g.ResultsFormat(
                N=1,
                estimated_attitude=True,
                estimated_covariance=True,
                magnetometer_reading=True,
                coarse_sun_sensor_reading=True,
            ),
        )
        .satellites["sat_000"]
        .fields
    )

    lit, dark = result["coarse_sun_sensor_reading"][0]
    assert abs(lit - 1.0) < 3 * noise
    assert np.isnan(dark) or dark <= 3 * noise
    # One row's minimum-norm solution is parallel to its normal. With the
    # precise, nonparallel magnetic direction the first fix must recover q.
    field = np.asarray(result["magnetometer_reading"][0], dtype=float)
    b = field / np.linalg.norm(field)
    cosine = b @ normal
    assert abs(cosine) < 0.8
    estimate = np.asarray(result["estimated_attitude"][0], dtype=float)
    assert min(np.linalg.norm(estimate - q), np.linalg.norm(estimate + q)) < 1e-6

    # A rotation about b moves the Sun by sin(separation) times the angle.
    # The field's own tilt contributes in proportion to cos(separation).
    # The two unseen Sun axes have the 3-sigma gate width divided by the
    # fitted length. Both directional sigmas have a 1 microradian floor.
    length = min(lit, 1.0) / (1.0 + 1e-8)
    sun_sigma = max(3.0 * noise / length, 1e-6)
    expected = (sun_sigma**2 + (cosine * 1e-6) ** 2) / (1.0 - cosine**2)
    covariance = result["estimated_covariance"][0].reshape(6, 6)[:3, :3]
    assert b @ covariance @ b == pytest.approx(expected, rel=1e-4, abs=0.0)
