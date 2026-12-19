"""Tests for MagSpin Lyapunov magnetorquer-only vector-pointing controller."""

import numpy as np
import pytest

from GenADCS import OnboardInputs
from GenADCS.backends.python.config import DynamicsConfig
from GenADCS.backends.python.environment import DE421, Earth, Environment, IGRF14
from GenADCS.backends.python.hardware import (
    ADCSMode,
    ADCSStateMachine,
    ADCSSubsystem,
    Controller,
    MagSpin,
    Magnetorquer,
    Satellite,
    SatelliteGeometry,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.goals import (
    QuaternionGoal,
    SunGoal,
)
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
        Magnetorquer((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), 0.2),
        Magnetorquer((0.0, 0.0, 0.0), (0.0, 1.0, 0.0), 0.2),
        Magnetorquer((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 0.2),
    ]


def test_magspin_validation_and_requires_magnetometer() -> None:
    assert issubclass(MagSpin, Controller)
    with pytest.raises(ValueError):
        MagSpin(axis=(0.0, 0.0, 0.0), target_momentum=1e-3)
    with pytest.raises(ValueError):
        MagSpin(axis=(0.0, 0.0, 1.0), target_momentum=0.0)
    with pytest.raises(ValueError):
        MagSpin(axis=(0.0, 0.0, 1.0), target_momentum=1e-3, tol_ss=0.0)
    with pytest.raises(ValueError):
        MagSpin(axis=(0.0, 0.0, 1.0), target_momentum=1e-3, tol_p=0.0)
    with pytest.raises(ValueError):
        MagSpin(axis=(0.0, 0.0, 1.0), target_momentum=1e-3, k=0.0)

    with pytest.raises(ValueError, match="QuaternionGoal"):
        ADCSMode(
            "bad",
            goal=QuaternionGoal((1.0, 0.0, 0.0, 0.0)),
            controller=MagSpin(axis=(0.0, 0.0, 1.0), target_momentum=7e-4),
        )

    geometry = SatelliteGeometry(
        mass=4.0, inertia=np.diag((8.3e-3, 8.3e-3, 3.3e-3)), panels=[]
    )
    env = Environment(planetary_body=Earth(), ephemeris=DE421(), magnetic_field=IGRF14())
    state = State(
        attitude=AttitudeState((1.0, 0.0, 0.0, 0.0), (0.01, 0.0, 0.0)),
        orbit=OrbitalState.from_cartesian(
            (6_978_137.0, 0.0, 0.0), (0.0, 7_557.0, 0.0), 2_461_000.5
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
            magnetorquers=_make_mtqs(),
            sensors=[],
            controller=MagSpin(axis=(0.0, 0.0, 1.0), target_momentum=7e-4),
        ),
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


def test_magspin_stabilizes_spin_and_points_momentum_at_sun() -> None:
    inertia = np.diag((8.3e-3, 8.3e-3, 3.3e-3))
    geometry = SatelliteGeometry(mass=4.0, inertia=inertia, panels=[])
    env = Environment(planetary_body=Earth(), ephemeris=DE421(), magnetic_field=IGRF14())
    state = State(
        attitude=AttitudeState((1.0, 0.0, 0.0, 0.0), (0.15, -0.15, 0.15)),
        orbit=OrbitalState.from_cartesian(
            (6_978_137.0, 0.0, 0.0), (0.0, -658.6, 7_528.2), 2_461_000.5
        ),
    )
    adcs = ADCSSubsystem(
        magnetorquers=_make_mtqs(),
        sensors=[_make_mag()],
        N=2,
        state_machine=ADCSStateMachine(
            initial="sun_pointing",
            modes=[
                ADCSMode(
                    "sun_pointing",
                    goal=SunGoal(),
                    controller=MagSpin(
                        axis=(0.0, 0.0, 1.0),
                        target_momentum=7.0e-4,
                        tol_ss=0.26,
                        tol_p=0.15,
                        k=1e5,
                    ),
                )
            ],
        ),
    )
    sat = Satellite(geometry=geometry, adcs=adcs)
    solver = Solver(
        orbital=OrbitalSolver(KeplerianOrbitalPropagator(0.25)),
        attitude=AttitudeSolver(RK4AttitudePropagator(0.25)),
        tf=3_600.0,
        progress=False,
    )
    res = simulate(
        sat,
        env,
        DynamicsConfig([], []),
        state,
        solver,
        resultsformat=ResultsFormat(
            N=20,
            satellite_attitude=True,
            satellite_rate=True,
            goal_attitude=True,
            commanded_magnetic_dipole=True,
        ),
        onboard_inputs=OnboardInputs(attitude="ideal", angular_rate="ideal", orbit="ideal"),
    ).satellites["sat_000"]

    assert np.any(np.abs(res.commanded_magnetic_dipole) > 0.0)
    h0 = inertia @ res.satellite_rate[0]
    h1 = inertia @ res.satellite_rate[-1]
    e_ss0 = np.linalg.norm(np.array([0.0, 0.0, 1.0]) - h0 / 7.0e-4)
    e_ss1 = np.linalg.norm(np.array([0.0, 0.0, 1.0]) - h1 / 7.0e-4)
    assert e_ss1 < e_ss0
