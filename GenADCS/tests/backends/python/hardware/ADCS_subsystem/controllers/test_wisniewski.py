"""Tests for the Wisniewski sliding-mode magnetorquer-only attitude controller."""

import numpy as np
import pytest

from GenADCS.backends.python.config import DynamicsConfig
from GenADCS.backends.python.environment import Earth, Environment, IGRF14
from GenADCS.backends.python.hardware import (
    ADCSSubsystem,
    Controller,
    Magnetorquer,
    Satellite,
    SatelliteGeometry,
    Wisniewski,
)
from GenADCS.backends.python.propagation import (
    KeplerianOrbitalPropagator,
    RK4AttitudePropagator,
)
from GenADCS.backends.python.simulate import simulate
from GenADCS.backends.python.solver import AttitudeSolver, OrbitalSolver, Solver
from GenADCS.backends.python.state import AttitudeState, OrbitalState, State


def _make_mtqs() -> list[Magnetorquer]:
    return [
        Magnetorquer((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), 1.0),
        Magnetorquer((0.0, 0.0, 0.0), (0.0, 1.0, 0.0), 1.0),
        Magnetorquer((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 1.0),
    ]


def test_wisniewski_validation_and_requires_magnetometer() -> None:
    assert issubclass(Wisniewski, Controller)
    with pytest.raises(ValueError):
        Wisniewski(lambda_s=np.nan, lambda_q=1.0)
    with pytest.raises(ValueError):
        Wisniewski(lambda_s=1.0, lambda_q=np.inf)
    with pytest.raises(TypeError, match="WisniewskiPD"):
        Wisniewski(kp=0.03, kd=30.0)

    geometry = SatelliteGeometry(mass=10.0, inertia=np.diag((0.1, 0.1, 0.1)), panels=[])
    env = Environment(planetary_body=Earth(), magnetic_field=IGRF14())
    state = State(
        attitude=AttitudeState((1.0, 0.0, 0.0, 0.0), (0.01, 0.0, 0.0)),
        orbit=OrbitalState.from_cartesian((6_878_137.0, 0.0, 0.0), (0.0, 7_612.6, 0.0), 2_461_000.5),
    )
    solver = Solver(
        orbital=OrbitalSolver(KeplerianOrbitalPropagator(0.5)),
        attitude=AttitudeSolver(RK4AttitudePropagator(0.5)),
        tf=1.0,
        progress=False,
    )
    sat_no_mag = Satellite(
        geometry=geometry,
        adcs=ADCSSubsystem(magnetorquers=_make_mtqs(), sensors=[], controller=Wisniewski(100.0, 500.0)),
    )
    with pytest.raises(ValueError, match="Magnetometer"):
        simulate(sat_no_mag, env, DynamicsConfig([], []), state, solver)
