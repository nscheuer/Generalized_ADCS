"""QUEST, TRIAD and REQUEST skip a clipped magnetometer on every backend (issue #1038).

A magnetometer reading with an axis at its saturation limit is no longer
parallel to the field, so it must not be used as a direction. The cases use a
noise-free magnetometer and a cube of noise-free coarse Sun sensors, and
check the first estimate against the true attitude:

- clipped and alone with the Sun: no fix (the attitude is held and its
  covariance is NaN);
- a limit just above the largest axis, or no limit: a fix;
- beside an unclipped magnetometer: the clipped one is skipped, so the fix is
  exact; using it would turn the attitude by tens of degrees.
"""

import math
from typing import Any

import numpy as np
import pytest

import GenADCS as g

IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])
JD0 = 2_461_000.5
Q0 = np.array([0.8, 0.3, -0.4, 0.33]) / np.linalg.norm([0.8, 0.3, -0.4, 0.33])
CUBE = ([1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1])
ESTIMATORS = (g.AttitudeQUEST, g.AttitudeTRIAD, g.AttitudeREQUEST)


def _magnetometer(limit: float) -> g.Magnetometer:
    return g.Magnetometer(np.zeros(3), IDENTITY, IDENTITY, limit, 1e-30 * np.eye(3), np.zeros(3))


def _cube() -> list[Any]:
    return [
        g.CoarseSunSensor(
            np.zeros(3), IDENTITY, IDENTITY, np.asarray(n, float), 1.0, 10.0, 1e-30, 0.0, np.pi / 2
        )
        for n in CUBE
    ]


def _first(
    backend: str, kind: Any, limits: list[float]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """First magnetometer readings, attitude and attitude covariance of a sunlit pass."""
    radius = 6_878_137.0
    # Put the satellite on the sunward side of the Earth.
    sun = np.array([0.18, -0.9, -0.39])
    position = radius * sun / np.linalg.norm(sun)
    velocity = math.sqrt(3.986004418e14 / radius) * np.cross([0.0, 0.0, 1.0], position)
    velocity /= np.linalg.norm(np.cross([0.0, 0.0, 1.0], position))
    sat = g.Satellite(
        g.SatelliteGeometry(4.0, np.diag([0.035, 0.035, 0.008]), []),
        g.ADCSSubsystem(
            sensors=[*(_magnetometer(limit) for limit in limits), *_cube()], estimator=kind()
        ),
    )
    fields = (
        g.simulate(
            sat,
            g.Environment(planetary_body=g.Earth(), magnetic_field=g.IGRF14(), ephemeris=g.DE421()),
            g.DynamicsConfig(forces=[], torques=[]),
            g.State(
                g.AttitudeState(Q0, np.zeros(3)),
                g.OrbitalState.from_cartesian(tuple(position), tuple(velocity), JD0),
            ),
            g.CoupledSolver(g.CoupledRK4Propagator(1.0), tf=1.0, progress=False),
            onboard_inputs=g.OnboardInputs(orbit="ideal"),
            backend=backend,
            seed=3,
            resultsformat=g.ResultsFormat(
                N=1,
                magnetometer_reading=True,
                estimated_attitude=True,
                estimated_covariance=True,
                coarse_sun_sensor_reading=True,
            ),
        )
        .satellites["sat_000"]
        .fields
    )
    # The Sun must be seen, or the magnetometer would be the only direction.
    assert np.nanmax(fields["coarse_sun_sensor_reading"][0]) > 0.1
    attitude_covariance = fields["estimated_covariance"][0].reshape(6, 6)[:3, :3]
    return fields["magnetometer_reading"][0], fields["estimated_attitude"][0], attitude_covariance


def _error(q: np.ndarray) -> float:
    return 2.0 * math.acos(min(1.0, abs(float(np.dot(q, Q0)))))


@pytest.mark.parametrize("backend", ["Python", "C", "Rust"])
@pytest.mark.parametrize("kind", ESTIMATORS)
def test_clipped_magnetometer_is_not_a_direction(backend: str, kind: Any) -> None:
    field, q, p = _first(backend, kind, [math.inf])
    largest = float(np.max(np.abs(field)))
    assert _error(q) < 1e-6 and np.isfinite(p).all()

    # Just above the largest axis the reading is still used.
    field, q, p = _first(backend, kind, [largest * (1.0 + 1e-6)])
    assert np.max(np.abs(field)) < largest * (1.0 + 1e-6)
    assert _error(q) < 1e-6 and np.isfinite(p).all()

    # Clipped and alone with the Sun: one direction, so no fix.
    for limit in (largest, 0.5 * largest):
        field, q, p = _first(backend, kind, [limit])
        assert np.max(np.abs(field)) == limit
        assert np.isnan(p).all()
        assert _error(q) > 0.1  # the prior (identity) is held

    # Beside an unlimited magnetometer the clipped one is skipped.
    field, q, p = _first(backend, kind, [math.inf, 0.5 * largest])
    assert np.max(np.abs(field[3:])) == 0.5 * largest
    assert _error(q) < 1e-6 and np.isfinite(p).all()
