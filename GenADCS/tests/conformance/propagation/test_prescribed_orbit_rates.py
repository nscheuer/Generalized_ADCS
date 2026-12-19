"""Prescribed body rates and clean gyro samples follow the recorded attitude."""

import numpy as np
import pytest
from numpy.typing import NDArray

import GenADCS as g
from GenADCS.backends.python.propagation import ReferenceAttitudePropagator
from GenADCS.backends.shared.backend_names import BACKENDS


def _body_rates(q: NDArray[np.float64], step: float) -> NDArray[np.float64]:
    # Pick a continuous representative on this short arc. Differentiate the
    # quaternions, including a one-sided fourth-order stencil at each endpoint.
    q = np.where(q @ q[0] < 0.0, -1.0, 1.0)[:, None] * q
    dq = np.empty_like(q)
    dq[2:-2] = q[:-4] - 8 * q[1:-3] + 8 * q[3:-1] - q[4:]
    edge = np.array([[-25, 48, -36, 16, -3], [-3, -10, 18, -6, 1]])
    dq[:2] = edge @ q[:5]
    dq[:-3:-1] = -edge @ q[:-6:-1]
    dq /= 12 * step
    # Body-from-inertial kinematics give omega = -2 vec(q_dot * conjugate(q)).
    return -2 * (q[:, :1] * dq[:, 1:] - dq[:, :1] * q[:, 1:] + np.cross(q[:, 1:], dq[:, 1:]))


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("mode", ["nadir", "along-track", "sun"])
@pytest.mark.parametrize("sgp4", [True, False])
def test_prescribed_orbit_rates(backend: str, mode: str, sgp4: bool) -> None:
    step = 5.0
    identity = np.array([1.0, 0.0, 0.0, 0.0])
    zero = np.zeros(3)
    gyro = g.Gyroscope(zero, identity, identity, 1.0, 1e-20 * np.eye(3), zero)
    satellite = g.Satellite(
        g.SatelliteGeometry(4.0, np.eye(3), []),
        g.ADCSSubsystem(sensors=[gyro]),
    )
    # A tilted orbit away from the equator and nodes makes precession visible.
    position = 7e6 * np.array([0.6, 0.0, 0.8])
    velocity = 7500.0 * np.array([-0.48, 0.8, 0.36])
    state = g.State(
        g.AttitudeState(identity, zero),
        g.OrbitalState.from_cartesian(position, velocity, 2461000.5),
    )
    orbit = (
        g.SGP4OrbitalPropagator(dt=step, bstar=0.0)
        if sgp4
        else g.KeplerianOrbitalPropagator(dt=step)
    )
    solver = g.Solver(
        orbital=g.OrbitalSolver(orbit),
        attitude=g.AttitudeSolver(ReferenceAttitudePropagator(step, mode)),
        tf=100.0,
        progress=False,
    )
    result = g.simulate(
        satellite,
        g.Environment(ephemeris=g.DE421()),
        g.DynamicsConfig(forces=[], torques=[]),
        state,
        solver,
        backend=backend,
        seed=967,
        resultsformat=g.ResultsFormat(
            N=1, satellite_attitude=True, satellite_rate=True, gyroscope_clean=True
        ),
    ).satellites["sat_000"]
    assert result.satellite_attitude is not None
    expected = _body_rates(np.asarray(result.satellite_attitude, dtype=float), step)
    for field in (result.satellite_rate, result.gyroscope_clean):
        assert field is not None
        np.testing.assert_allclose(field, expected, rtol=0.0, atol=2e-9)
