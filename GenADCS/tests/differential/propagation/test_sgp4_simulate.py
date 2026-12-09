"""The three backends agree on one SGP4 split-solver run (supplementary).

The independent checks are in the conformance suite
(tests/conformance/propagation); this only guards backend parity of the
fitted TLE and the rows.
"""

import numpy as np
import pytest

from GenADCS import (
    AttitudeSolver,
    AttitudeState,
    DynamicsConfig,
    Environment,
    OrbitalSolver,
    OrbitalState,
    RK4AttitudePropagator,
    ResultsFormat,
    Satellite,
    SatelliteGeometry,
    SGP4OrbitalPropagator,
    Solver,
    State,
    simulate,
)


def _run(backend: str):
    mu, radius = 3.986004418e14, 6.9e6
    speed = np.sqrt(mu / radius)
    state = State(
        AttitudeState([1.0, 0.0, 0.0, 0.0], [0.01, 0.0, 0.02]),
        OrbitalState.from_cartesian(
            [radius, 0.0, 0.0], [0.0, speed * np.cos(0.9), speed * np.sin(0.9)], 2461016.25
        ),
    )
    propagator = SGP4OrbitalPropagator(20.0, bstar=2e-4)
    solver = Solver(
        orbital=OrbitalSolver(propagator),
        attitude=AttitudeSolver(RK4AttitudePropagator(20.0)),
        tf=3000.0,
    )
    result = simulate(
        Satellite(SatelliteGeometry(8.0, np.diag([0.1, 0.2, 0.15]))),
        Environment(), DynamicsConfig(), state, solver, backend=backend,
        resultsformat=ResultsFormat(N=15, satellite_position=True),
    )
    fields = result.satellites["sat_000"].fields
    return propagator.tle, fields["satellite_position"], fields["satellite_attitude"]


def test_backends_agree_on_fitted_tle_and_rows() -> None:
    tle, position, attitude = _run("Python")
    for backend in ("C", "Rust"):
        other_tle, other_position, other_attitude = _run(backend)
        assert other_tle == tle
        np.testing.assert_allclose(other_position, position, rtol=0, atol=1e-6)
        np.testing.assert_allclose(other_attitude, attitude, rtol=0, atol=1e-9)
