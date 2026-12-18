"""Tests for Lovera magnetorquer-only attitude controller."""

import numpy as np
import pytest

from GenADCS import OnboardInputs
from GenADCS.backends.python.config import DynamicsConfig
from GenADCS.backends.python.environment import Earth, Environment, IGRF14
from GenADCS.backends.python.hardware import (
    ADCSMode,
    ADCSStateMachine,
    ADCSSubsystem,
    Controller,
    Lovera,
    Magnetorquer,
    Satellite,
    SatelliteGeometry,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.goals import QuaternionGoal
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import Magnetometer
from GenADCS.backends.python.propagation import (
    KeplerianOrbitalPropagator,
    RK4AttitudePropagator,
)
from GenADCS.backends.python.simulate import ResultsFormat, simulate
from GenADCS.backends.python.solver import AttitudeSolver, OrbitalSolver, Solver
from GenADCS.backends.python.state import AttitudeState, OrbitalState, State


def _make_mag() -> Magnetometer:
    return Magnetometer(
        position=np.zeros(3),
        orientation=np.array([1.0, 0.0, 0.0, 0.0]),
        misalignment=np.array([1.0, 0.0, 0.0, 0.0]),
        saturation_value=1.0,
        noise=1e-18 * np.eye(3),
        bias=np.zeros(3),
    )


def _make_mtqs() -> list[Magnetorquer]:
    return [
        Magnetorquer((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), 1.0),
        Magnetorquer((0.0, 0.0, 0.0), (0.0, 1.0, 0.0), 1.0),
        Magnetorquer((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 1.0),
    ]


def test_lovera_validation_and_requires_magnetometer() -> None:
    assert issubclass(Lovera, Controller)
    with pytest.raises(ValueError):
        Lovera(kp=np.nan, kd=1.0)
    with pytest.raises(ValueError):
        Lovera(kp=1.0, kd=np.inf)
    with pytest.raises(ValueError):
        Lovera(kp=1.0, kd=1.0, epsilon=0.0)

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
        adcs=ADCSSubsystem(magnetorquers=_make_mtqs(), sensors=[], controller=Lovera(0.05, 0.2)),
    )
    with pytest.raises(ValueError, match="Magnetometer"):
        simulate(
            sat_no_mag,
            env,
            DynamicsConfig([], []),
            state,
            solver,
            onboard_inputs=OnboardInputs(angular_rate="ideal"),
        )


def test_lovera_reduces_attitude_error_in_inclined_orbit() -> None:
    geometry = SatelliteGeometry(mass=12.0, inertia=np.diag((0.15, 0.12, 0.08)), panels=[])
    env = Environment(planetary_body=Earth(), magnetic_field=IGRF14())
    q0 = np.array([np.cos(0.25), np.sin(0.25), 0.0, 0.0])
    state = State(
        attitude=AttitudeState(q0, (0.0005, -0.0005, 0.0005)),
        orbit=OrbitalState.from_cartesian(
            (6_878_137.0, 0.0, 0.0),
            (0.0, 5_382.9, 5_382.9),
            2_461_000.5,
        ),
    )
    adcs = ADCSSubsystem(
        magnetorquers=_make_mtqs(),
        sensors=[_make_mag()],
        N=4,
        state_machine=ADCSStateMachine(
            initial="pointing",
            modes=[
                ADCSMode(
                    "pointing",
                    goal=QuaternionGoal((1.0, 0.0, 0.0, 0.0)),
                    controller=Lovera(kp=4e-4, kd=2e-2, epsilon=0.05),
                )
            ],
        ),
    )
    sat = Satellite(geometry=geometry, adcs=adcs)
    solver = Solver(
        orbital=OrbitalSolver(KeplerianOrbitalPropagator(0.5)),
        attitude=AttitudeSolver(RK4AttitudePropagator(0.5)),
        tf=3600.0,
        progress=False,
    )
    res = simulate(
        sat,
        env,
        DynamicsConfig([], []),
        state,
        solver,
        resultsformat=ResultsFormat(N=20, satellite_attitude=True, commanded_magnetic_dipole=True),
        onboard_inputs=OnboardInputs(attitude="ideal", angular_rate="ideal"),
    ).satellites["sat_000"]
    assert np.any(np.abs(res.commanded_magnetic_dipole) > 0.0)
    err0 = 2.0 * np.arccos(np.clip(abs(res.satellite_attitude[0, 0]), 0.0, 1.0))
    err1 = 2.0 * np.arccos(np.clip(abs(res.satellite_attitude[-1, 0]), 0.0, 1.0))
    assert err1 < err0
