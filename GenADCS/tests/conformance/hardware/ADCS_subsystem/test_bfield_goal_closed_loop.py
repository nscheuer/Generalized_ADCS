"""Closed-loop pointing with BFieldGoal, AntiBFieldGoal and PerpBFieldGoal.

A 3U cubesat with three reaction wheels and a feedback-linearized MRP
controller (natural frequency 0.05 rad/s, critically damped) tracks each goal
for 1500 s on a 400 km, 51.6 deg circular orbit with IGRF-14. The pointing
error is the angle between body +Z and the goal direction built here from the
recorded field (``B_hat``, ``-B_hat`` or ``unit(B_hat x v_hat)``).

The goals use the default ``constrain_roll=False`` (shortest-arc reference).
Measured after 600 s, identical in every backend: max 0.057 / 0.059 / 0.035
deg (along / against / perpendicular), RMS 0.045 / 0.046 / 0.024 deg. With
the reference rate forced to zero (the 0.2.2 behaviour, measured with the
roll-fixed reference) the run lags by about 3.6 deg RMS (along, against) and
1.7 deg RMS (perpendicular); that run is not part of this test.

A MagSpin smoke run checks that the goals also drive the magnetorquer-only
vector-pointing controller.
"""

from __future__ import annotations

import numpy as np
import pytest

from GenADCS import OnboardInputs
from GenADCS import (
    ADCSSubsystem,
    AttitudeState,
    CoupledRK4Propagator,
    CoupledSolver,
    DynamicsConfig,
    Earth,
    Environment,
    OrbitalState,
    ReactionWheel,
    ResultsFormat,
    Satellite,
    SatelliteGeometry,
    State,
    simulate,
)
from GenADCS.backends.python.environment import IGRF14
from GenADCS.backends.python.hardware import (
    ADCSMode,
    ADCSStateMachine,
    AttitudeController,
    L2Allocator,
    MagSpin,
    Magnetorquer,
    MRPFeedbackLinearized,
    Passthrough,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.goals import (
    AntiBFieldGoal,
    BFieldGoal,
    PerpBFieldGoal,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import Magnetometer
from GenADCS.backends.python.state import WheelMomentumState

MU = 3.986004418e14
BACKENDS = ("Python", "C", "Rust")
GOALS = {"along": BFieldGoal, "against": AntiBFieldGoal, "perpendicular": PerpBFieldGoal}
MAX_ERROR_DEG = 0.1


def _body_z(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([2 * (x * z - w * y), 2 * (y * z + w * x), w * w - x * x - y * y + z * z])


def _state(rates=(0.0, 0.0, 0.0), wheels: int = 3) -> State:
    r0 = 6_778_137.0
    v0 = np.sqrt(MU / r0)
    inc = np.radians(51.6)
    return State(
        attitude=AttitudeState(orientation=(1.0, 0.0, 0.0, 0.0), rates=rates),
        orbit=OrbitalState.from_cartesian(
            (r0, 0.0, 0.0), (0.0, v0 * np.cos(inc), v0 * np.sin(inc)), julian_date=2_461_000.5
        ),
        internal=WheelMomentumState(wheel_momentum=np.zeros(wheels)),
    )


def _pointing_errors(goal_name: str, backend: str) -> tuple[np.ndarray, np.ndarray]:
    wheels = [
        ReactionWheel((0.0, 0.0, 0.0), axis, 2e-5, 2e-3, 0.02)
        for axis in ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
    ]
    ctrl = AttitudeController(
        feedback=MRPFeedbackLinearized(kp=np.diag((2.5e-3,) * 3), kd=np.diag((0.1,) * 3)),
        feedforward=Passthrough(),
        allocator=L2Allocator(),
    )
    sm = ADCSStateMachine(
        modes=(ADCSMode(name="point", goal=GOALS[goal_name](), controller=ctrl),),
        initial="point",
    )
    adcs = ADCSSubsystem(sensors=[], reaction_wheels=wheels, magnetorquers=[], thrusters=[], state_machine=sm)
    sat = Satellite(
        geometry=SatelliteGeometry(mass=4.0, inertia=np.diag((0.033, 0.033, 0.0067)), panels=[]),
        adcs=adcs,
    )
    env = Environment(planetary_body=Earth(), magnetic_field=IGRF14())
    rf = ResultsFormat(
        N=10, satellite_attitude=True, satellite_velocity=True, magnetic_field=True
    )
    res = simulate(
        sat,
        env,
        DynamicsConfig(forces=[], torques=[]),
        _state(),
        CoupledSolver(CoupledRK4Propagator(dt=0.5), tf=1500.0),
        backend=backend,
        resultsformat=rf,
        onboard_inputs=OnboardInputs(
            attitude="ideal", angular_rate="ideal", orbit="ideal", wheel_momentum="ideal"
        ),
    ).satellites["sat_000"]
    errors = []
    for q, b, v in zip(res.satellite_attitude, res.magnetic_field, res.satellite_velocity):
        b_hat = b / np.linalg.norm(b)
        if goal_name == "along":
            target = b_hat
        elif goal_name == "against":
            target = -b_hat
        else:
            perp = np.cross(b_hat, v / np.linalg.norm(v))
            target = perp / np.linalg.norm(perp)
        errors.append(np.degrees(np.arccos(np.clip(_body_z(q) @ target, -1.0, 1.0))))
    return np.asarray(res.times_s), np.asarray(errors)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("goal_name", list(GOALS))
def test_reaction_wheels_track_field_goal(goal_name: str, backend: str) -> None:
    times, errors = _pointing_errors(goal_name, backend)
    # Starts far from the goal, then settles.
    assert errors[0] > 10.0
    settled = errors[times >= 600.0]
    assert settled.max() < MAX_ERROR_DEG
    assert np.sqrt(np.mean(settled**2)) < 0.5 * MAX_ERROR_DEG


@pytest.mark.parametrize("backend", BACKENDS)
def test_magspin_runs_with_field_goal(backend: str) -> None:
    mtqs = [
        Magnetorquer((0.0, 0.0, 0.0), axis, 0.2)
        for axis in ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
    ]
    mag = Magnetometer(
        position=np.zeros(3),
        orientation=np.array([1.0, 0.0, 0.0, 0.0]),
        misalignment=np.array([1.0, 0.0, 0.0, 0.0]),
        saturation_value=1.0,
        noise=1e-18 * np.eye(3),
        bias=np.zeros(3),
    )
    sm = ADCSStateMachine(
        initial="spin",
        modes=[
            ADCSMode(
                "spin",
                goal=PerpBFieldGoal(),
                controller=MagSpin(axis=(0.0, 0.0, 1.0), target_momentum=7e-4, k=1e5),
            )
        ],
    )
    sat = Satellite(
        geometry=SatelliteGeometry(mass=4.0, inertia=np.diag((8.3e-3, 8.3e-3, 3.3e-3)), panels=[]),
        adcs=ADCSSubsystem(magnetorquers=mtqs, sensors=[mag], N=2, state_machine=sm),
    )
    env = Environment(planetary_body=Earth(), magnetic_field=IGRF14())
    res = simulate(
        sat,
        env,
        DynamicsConfig(forces=[], torques=[]),
        _state(rates=(0.05, -0.05, 0.05), wheels=0),
        CoupledSolver(CoupledRK4Propagator(dt=0.25), tf=60.0),
        backend=backend,
        resultsformat=ResultsFormat(
            N=8, goal_attitude=True, goal_rate=True, commanded_magnetic_dipole=True
        ),
        onboard_inputs=OnboardInputs(
            attitude="ideal", angular_rate="ideal", orbit="ideal", wheel_momentum="ideal"
        ),
    ).satellites["sat_000"]
    assert np.all(np.isfinite(res.goal_attitude[1:]))
    assert np.all(np.isfinite(res.goal_rate[1:]))
    assert np.any(np.abs(res.commanded_magnetic_dipole) > 0.0)
