"""Project the initial wheel momentum before recording or sampling any member."""

import numpy as np
import pytest

import GenADCS as g
from GenADCS.backends.python.propagation import ReferenceAttitudePropagator


@pytest.mark.parametrize(
    "backend,solver_kind,fleet",
    [
        (backend, kind, fleet)
        for backend in ("Python", "C", "Rust")
        for kind in ("coupled", "split", "reference")
        for fleet in (False, True)
        # Python supports only coupled RK4 constellations before #619.
        if not (backend == "Python" and fleet and kind != "coupled")
    ],
)
def test_initial_wheel_momentum(backend, solver_kind, fleet):
    env = g.Environment()
    radius = 7_000_000.0
    speed = np.sqrt(env.planetary_body.gravitational_parameter / radius)
    initial = np.array([0.04, -0.04, 0.01])
    clipped = np.array([0.02, -0.02, 0.01])
    state = g.State(
        g.AttitudeState([1.0, 0.0, 0.0, 0.0], np.zeros(3)),
        g.OrbitalState.from_cartesian(
            [radius, 0.0, 0.0], [0.0, speed, 0.0], 2_461_000.5
        ),
        g.WheelMomentumState(wheel_momentum=initial.copy()),
    )
    wheels = [
        g.ReactionWheel((0.0, 0.0, 0.0), tuple(axis), 1e-4, 0.1, 0.02)
        for axis in np.eye(3)
    ]
    satellite = g.Satellite(
        g.SatelliteGeometry(3.0, np.eye(3) * 0.1),
        g.ADCSSubsystem(reaction_wheels=wheels),
    )
    if solver_kind == "coupled":
        solver = g.CoupledSolver(g.CoupledRK4Propagator(0.25), tf=0.25, progress=False)
    else:
        attitude = (
            ReferenceAttitudePropagator(0.25, "nadir")
            if solver_kind == "reference"
            else g.RK4AttitudePropagator(0.25)
        )
        solver = g.Solver(
            orbital=g.OrbitalSolver(g.KeplerianOrbitalPropagator(0.25)),
            attitude=g.AttitudeSolver(attitude), tf=0.25, progress=False,
        )
    run = g.simulate_constellation if fleet else g.simulate
    result = run(
        satellite, env, g.DynamicsConfig(), [state, state] if fleet else state, solver,
        backend=backend,
        resultsformat=g.ResultsFormat(satellite_rate=True, satellite_wheel_momenta=True),
    )
    # Free attitude absorbs the excess momentum. A prescribed attitude instead
    # imposes the circular nadir rate after limiting the wheel momenta.
    rate = (
        np.array([0.0, -speed / radius, 0.0])
        if solver_kind == "reference"
        else (initial - clipped) / 0.1
    )
    assert len(result.satellites) == (2 if fleet else 1)
    for member in result.satellites.values():
        np.testing.assert_array_equal(member.satellite_wheel_momenta[0], clipped)
        np.testing.assert_allclose(member.satellite_rate[0], rate, rtol=0.0, atol=1e-14)
    np.testing.assert_array_equal(state.internal.wheel_momentum, initial)
