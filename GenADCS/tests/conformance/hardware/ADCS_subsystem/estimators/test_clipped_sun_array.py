"""A saturated photodiode bounds the incidence cosine in all three determination methods."""

from typing import Any

import numpy as np
import pytest

import GenADCS as g
from GenADCS.backends.python.helpers.math.time import utc_jd_to_tdb_jd
from GenADCS.backends.shared.backend_names import BACKENDS


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("kind", (g.AttitudeQUEST, g.AttitudeTRIAD, g.AttitudeREQUEST))
@pytest.mark.parametrize("case", ("redundant", "positive", "negative", "ambiguous", "all_clipped"))
def test_sun_array_at_upper_limit(backend: str, kind: Any, case: str) -> None:
    epoch = 2461000.5
    ephemeris = g.DE421()
    sun = ephemeris.sun_position_eci(utc_jd_to_tdb_jd(epoch))
    sun = sun / np.linalg.norm(sun)
    tangent = np.cross([0.0, 0.0, 1.0], sun)
    orbit = g.OrbitalState.from_cartesian(
        7e6 * sun, 7500.0 * tangent / np.linalg.norm(tangent), epoch
    )
    # At local noon the spacecraft-to-Sun direction is also sun. The first
    # two exact cosines leave z = +/-sqrt(1 - 0.80**2 - 0.48**2) = +/-0.36.
    z_sign = -1.0 if case == "negative" else 1.0
    direction = np.array([0.8, 0.48, z_sign * 0.36])
    x, y, z = np.eye(3)
    q = np.concatenate(([1.0 + sun @ direction], np.cross(sun, direction)))
    q /= np.linalg.norm(q)
    identity = np.array([1.0, 0.0, 0.0, 0.0])
    mount = (np.zeros(3), identity, identity)
    magnetometer = g.Magnetometer(*mount, 1.0, 1e-30 * np.eye(3), np.zeros(3))
    clean = [x, y]
    if case == "redundant":
        clean.append(z)
    elif case == "all_clipped":
        clean = []
    faces = [g.CoarseSunSensor(*mount, axis, 1.0, 2.0, 1e-18, 0.0, np.pi / 2) for axis in clean]
    # The last diode reads 0.60 including bias. Subtracting the bias before
    # testing the upper limit would mistake this for an exact cosine of 0.25.
    last = x if case in ("redundant", "ambiguous") else z_sign * z
    faces.append(g.CoarseSunSensor(*mount, last, 2.0, 0.60, 1e-18, 0.10, np.pi / 2))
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

    assert result["coarse_sun_sensor_reading"][0][-1] == pytest.approx(0.60)
    covariance = result["estimated_covariance"][0].reshape(6, 6)[:3, :3]
    if case in ("ambiguous", "all_clipped"):
        # A duplicate x bound cannot distinguish the two signs. A single
        # clipped reading leaves even more directions feasible.
        assert not np.isfinite(covariance).all()
        return
    estimate = result["estimated_attitude"][0]
    assert np.isfinite(covariance).all()
    assert abs(estimate @ q) == pytest.approx(1.0, abs=1e-11, rel=0.0)
    if case in ("positive", "negative"):
        # Both planar readings have a 1 microradian noise floor. Completing
        # z adds (x² + y²)/z² times one component variance. A rotation
        # about the known magnetic direction b moves the Sun by sin(angle).
        field = np.asarray(result["magnetometer_reading"][0], dtype=float)
        b = field / np.linalg.norm(field)
        cosine = b @ direction
        variance = 0.5e-12 * (2.0 + (0.8**2 + 0.48**2) / 0.36**2)
        expected = (variance + (cosine * 1e-6) ** 2) / (1.0 - cosine**2)
        assert b @ covariance @ b == pytest.approx(expected, rel=1e-4, abs=0.0)
