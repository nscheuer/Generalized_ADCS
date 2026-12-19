"""Permuting three independent, oblique actuators must preserve the body command."""

from importlib import import_module

import numpy as np
import pytest

from GenADCS import OnboardInputs
from GenADCS import ADCSSubsystem, ResultsFormat
from GenADCS.backends.python.hardware import ADCSMode, ADCSStateMachine

g = import_module("GenADCS")

# The axis Gram matrix has diagonal 1 and off-diagonal -2/5. Two singular
# values coincide, and the condition number is only sqrt(7).
ROWS = ((-4.0, 10.0, 27.0), (27.0, 4.0, -10.0), (-10.0, -27.0, -4.0))
ORIGIN = (0.0, 0.0, 0.0)
Q = np.array([1.0, 0.0, 0.0, 0.0])
RATE = np.array([0.06, -0.05, 0.04])
DT = 0.5


def _run(backend: str, adcs: ADCSSubsystem, record: ResultsFormat) -> dict[str, np.ndarray]:
    sat = g.Satellite(g.SatelliteGeometry(6.0, 0.1 * np.eye(3)), adcs=adcs)
    state = g.State(
        g.AttitudeState(Q, RATE),
        g.OrbitalState.from_cartesian((6.9e6, 0.0, 0.0), (0.0, 7500.0, 0.0), 2461000.5),
        g.InternalState(wheel_momentum=np.zeros(len(adcs.reaction_wheels))),
    )
    result = g.simulate(
        sat,
        g.Environment(magnetic_field=g.IGRF14()),
        g.DynamicsConfig(forces=[], torques=[]),
        state,
        g.CoupledSolver(g.CoupledRK4Propagator(DT), tf=DT, progress=False),
        backend=backend,
        resultsformat=record,
        onboard_inputs=OnboardInputs(
            attitude="ideal", angular_rate="ideal", wheel_momentum="ideal"
        ),
    )
    return result.satellites["sat_000"].fields


@pytest.mark.parametrize("backend", ["Python", "C", "Rust"])
@pytest.mark.parametrize("order", [(0, 1, 2), (0, 2, 1)])
def test_three_oblique_wheels(backend: str, order: tuple[int, ...]) -> None:
    wheels = [g.ReactionWheel(ORIGIN, ROWS[i], 1e-5, 0.01, 0.05) for i in order]
    controller = g.AttitudeController(g.QuaternionPD(kp=0.01, kd=0.01), allocator=g.L2Allocator())
    mode = ADCSMode("track", goal=g.QuaternionGoal(Q), controller=controller)
    adcs = ADCSSubsystem(
        reaction_wheels=wheels, state_machine=ADCSStateMachine(initial="track", modes=[mode])
    )
    data = _run(
        backend,
        adcs,
        ResultsFormat(
            reference_torque=True, commanded_wheel_torque=True, reaction_wheel_torque=True
        ),
    )
    # At t=0 the attitude error and wheel momentum vanish. With J proportional
    # to the identity the gyroscopic term vanishes too, leaving only rate damping.
    expected = -0.01 * RATE
    assert np.max(np.abs(data["commanded_wheel_torque"][0])) < 0.01
    np.testing.assert_allclose(data["reference_torque"][0], expected, rtol=0, atol=1e-14)
    np.testing.assert_allclose(data["reaction_wheel_torque"][0], expected, rtol=0, atol=1e-14)


@pytest.mark.parametrize("backend", ["Python", "C", "Rust"])
@pytest.mark.parametrize("order", [(0, 1, 2), (0, 2, 1)])
def test_three_oblique_magnetorquers(backend: str, order: tuple[int, ...]) -> None:
    rods = [g.Magnetorquer(ORIGIN, ROWS[i], 0.3) for i in order]
    sensor = g.Magnetometer(np.zeros(3), Q, Q, 1.0, 1e-18 * np.eye(3), np.zeros(3))
    adcs = ADCSSubsystem(magnetorquers=rods, sensors=[sensor], controller=g.BDot(gain=3e4))
    data = _run(
        backend, adcs, ResultsFormat(commanded_magnetic_dipole=True, magnetometer_reading=True)
    )
    # Body-aligned sensor. B-dot first has a finite difference at sample 1.
    field = data["magnetometer_reading"].reshape(2, 3)
    expected = -3e4 * (field[1] - field[0]) / DT
    commands = data["commanded_magnetic_dipole"][1]
    assert np.max(np.abs(commands)) < 0.3
    assert np.max(np.abs(expected)) > 0.01
    axes = np.array([ROWS[i] for i in order]).T / np.sqrt(845.0)
    np.testing.assert_allclose(axes @ commands, expected, rtol=0, atol=1e-12)
