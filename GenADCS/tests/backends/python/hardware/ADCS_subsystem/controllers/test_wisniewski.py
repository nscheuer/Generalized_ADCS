"""Tests for the Wisniewski sliding-mode magnetorquer-only attitude controller."""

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
    Magnetorquer,
    Satellite,
    SatelliteGeometry,
    Wisniewski,
    WisniewskiPD,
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
        simulate(
            sat_no_mag,
            env,
            DynamicsConfig([], []),
            state,
            solver,
            onboard_inputs=OnboardInputs(angular_rate="ideal"),
        )


def test_wisniewski_reduces_attitude_error_in_inclined_orbit() -> None:
    geometry = SatelliteGeometry(mass=12.0, inertia=np.diag((0.15, 0.12, 0.08)), panels=[])
    env = Environment(planetary_body=Earth(), magnetic_field=IGRF14())
    q0 = np.array([np.cos(0.25), np.sin(0.25), 0.0, 0.0])
    state = State(
        attitude=AttitudeState(q0, np.array((0.0005, -0.0005, 0.0005))),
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
                    controller=WisniewskiPD(kp=0.03, kd=30.0),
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
    dipole = res.commanded_magnetic_dipole
    assert dipole is not None
    assert np.any(np.abs(dipole) > 0.0)
    attitude = res.satellite_attitude
    assert attitude is not None
    err0 = 2.0 * np.arccos(np.clip(abs(attitude[0, 0]), 0.0, 1.0))
    err1 = 2.0 * np.arccos(np.clip(abs(attitude[-1, 0]), 0.0, 1.0))
    assert err1 < err0
