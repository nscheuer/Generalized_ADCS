"""Tests for WisniewskiPD magnetorquer-only attitude controller."""

import numpy as np
import pytest

from GenADCS import OnboardInputs
from GenADCS.backends.python.config import DynamicsConfig
from GenADCS.backends.python.environment import IGRF14, Earth, Environment
from GenADCS.backends.python.hardware import (
    ADCSMode,
    ADCSStateMachine,
    ADCSSubsystem,
    Controller,
    Magnetorquer,
    Satellite,
    SatelliteGeometry,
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


def test_wisniewski_pd_validation_and_requires_magnetometer() -> None:
    assert issubclass(WisniewskiPD, Controller)
    with pytest.raises(ValueError):
        WisniewskiPD(kp=np.nan, kd=1.0)
    with pytest.raises(ValueError):
        WisniewskiPD(kp=1.0, kd=np.inf)

    geometry = SatelliteGeometry(mass=10.0, inertia=np.diag((0.1, 0.1, 0.1)), panels=[])
    env = Environment(planetary_body=Earth(), magnetic_field=IGRF14())
    state = State(
        attitude=AttitudeState(np.array([1.0, 0.0, 0.0, 0.0]), np.array([0.01, 0.0, 0.0])),
        orbit=OrbitalState.from_cartesian(
            (6_878_137.0, 0.0, 0.0), (0.0, 7_612.6, 0.0), 2_461_000.5
        ),
    )
    solver = Solver(
        orbital=OrbitalSolver(KeplerianOrbitalPropagator(0.5)),
        attitude=AttitudeSolver(RK4AttitudePropagator(0.5)),
        tf=1.0,
        progress=False,
    )
    sat_no_mag = Satellite(
        geometry=geometry,
        adcs=ADCSSubsystem(
            magnetorquers=_make_mtqs(), sensors=[], controller=WisniewskiPD(100.0, 500.0)
        ),
    )
    with pytest.raises(ValueError, match="Magnetometer"):
        simulate(
            sat_no_mag,
            env,
            DynamicsConfig([], []),
            state,
            solver,
            onboard_inputs=OnboardInputs(attitude="ideal", angular_rate="ideal"),
        )


def test_wisniewski_pd_reduces_attitude_error_in_inclined_orbit() -> None:
    geometry = SatelliteGeometry(mass=12.0, inertia=np.diag((0.15, 0.12, 0.08)), panels=[])
    env = Environment(planetary_body=Earth(), magnetic_field=IGRF14())
    q0 = np.array([np.cos(0.25), np.sin(0.25), 0.0, 0.0])
    state = State(
        attitude=AttitudeState(q0, np.array([0.0005, -0.0005, 0.0005])),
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
    dipole = np.asarray(res.fields["commanded_magnetic_dipole"], dtype=np.float64)
    attitude = np.asarray(res.fields["satellite_attitude"], dtype=np.float64)
    assert np.any(np.abs(dipole) > 0.0)
    err0 = 2.0 * np.arccos(np.clip(abs(attitude[0, 0]), 0.0, 1.0))
    err1 = 2.0 * np.arccos(np.clip(abs(attitude[-1, 0]), 0.0, 1.0))
    assert err1 < err0
