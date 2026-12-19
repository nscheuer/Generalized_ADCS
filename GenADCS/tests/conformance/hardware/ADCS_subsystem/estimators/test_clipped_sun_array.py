"""A saturated photodiode bounds the incidence cosine in all three determination methods."""

from typing import Any

import numpy as np
import pytest

import GenADCS as g
from GenADCS.backends.python.hardware.ADCS_subsystem.estimator.attitude_estimator.attitude_determination import (
    coarse_sun_direction,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors.sensor_sampling import prepare_sensors
from GenADCS.backends.python.helpers.math.time import utc_jd_to_tdb_jd
from GenADCS.backends.shared.backend_names import BACKENDS


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("kind", (g.AttitudeQUEST, g.AttitudeTRIAD, g.AttitudeREQUEST))
@pytest.mark.parametrize(
    "case",
    ("redundant", "positive", "negative", "ambiguous", "all_clipped", "tilted", "rim", "noisy"),
)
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
    if case == "tilted":
        # The third face sees 0.58 or 0.70. Both signs saturate at 0.578.
        direction = np.array([0.8, np.sqrt(0.35), -0.1])
    elif case == "rim":
        direction = np.array([0.8 * np.sqrt(0.9991), 0.6 * np.sqrt(0.9991), -0.03])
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
    variance = 1e-6 if case in ("tilted", "rim", "noisy") else 1e-18
    faces = [g.CoarseSunSensor(*mount, axis, 1.0, 2.0, variance, 0.0, np.pi / 2) for axis in clean]
    # The default cap of 0.60 includes bias. Subtracting the bias before
    # testing the upper limit would mistake this for an exact cosine of 0.25.
    last = x if case in ("redundant", "ambiguous") else z_sign * z
    if case == "tilted":
        last = 0.8 * x + 0.6 * z
    elif case == "rim":
        last = x
    cap = 0.578 if case == "tilted" else 0.60
    sensitivity, bias = (1.0, 0.0) if case == "tilted" else (2.0, 0.10)
    faces.append(g.CoarseSunSensor(*mount, last, sensitivity, cap, variance, bias, np.pi / 2))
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
            seed=35 if case == "tilted" else 3101,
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

    reading = result["coarse_sun_sensor_reading"][0]
    assert reading[-1] == pytest.approx(cap)
    covariance = result["estimated_covariance"][0].reshape(6, 6)[:3, :3]
    if case == "tilted":
        # Treating X and Y as exact would rule out the true negative sign,
        # even though the clean readings are within two sigma of truth.
        assert np.linalg.norm(reading[:2] - direction[:2]) < 0.002
        h = np.sqrt(1.0 - reading[:2] @ reading[:2])
        assert 0.8 * reading[0] - 0.6 * h < cap - 0.003
        assert np.isnan(covariance).all()
        return
    if case == "rim":
        # Noise pushes the clean readings outside the disk. Normalizing
        # onto its rim would incorrectly report a precise z = 0.
        assert reading[:2] @ reading[:2] > 1.0
        assert np.isnan(covariance).all()
        return
    if case in ("ambiguous", "all_clipped"):
        # A duplicate x bound cannot distinguish the two signs. A single
        # clipped reading leaves even more directions feasible.
        assert not np.isfinite(covariance).all()
        return
    estimate = result["estimated_attitude"][0]
    assert np.isfinite(covariance).all()
    if case == "noisy":
        # The clipped +Z face still resolves the sign with noisy X and Y.
        assert abs(estimate @ q) > np.cos(np.deg2rad(1.0) / 2)
        return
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


def test_uninformative_clipped_bound_is_never_an_equality() -> None:
    # An over-range sample is still censored if the three-sigma allowance
    # leaves a nonpositive lower bound.
    identity = np.array([1.0, 0.0, 0.0, 0.0])
    face = g.CoarseSunSensor(
        np.zeros(3), identity, identity, np.eye(3)[0], 1.0, 0.002, 1e-6, 0.0, np.pi / 2
    )
    config = prepare_sensors([face], g.Environment(ephemeris=g.DE421()))
    found, _, _ = coarse_sun_direction(np.ones(1), config, np.empty(0))
    assert not found
