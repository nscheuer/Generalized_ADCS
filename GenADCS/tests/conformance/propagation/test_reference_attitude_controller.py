"""Prescribed attitude still runs the controller at ADCS ticks."""

import numpy as np
import pytest

import GenADCS as g
from GenADCS import OnboardInputs
from GenADCS.backends.python.hardware import ADCSMode, ADCSStateMachine
from GenADCS.backends.python.hardware.ADCS_subsystem.goals import AngularRateGoal
from GenADCS.backends.python.propagation import ReferenceAttitudePropagator


@pytest.mark.parametrize("backend", ["Python", "C", "Rust"])
def test_reference_attitude_records_commands_without_actuating(backend):
    env = g.Environment()
    radius = 7_000_000.0
    speed = np.sqrt(env.planetary_body.gravitational_parameter / radius)
    state = g.State(
        g.AttitudeState([1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0]),
        g.OrbitalState.from_cartesian(
            [radius, 0.0, 0.0], [0.0, speed, 0.0], 2_461_000.5
        ),
        g.WheelMomentumState(wheel_momentum=np.zeros(3)),
    )
    wheels = [
        g.ReactionWheel((0.0, 0.0, 0.0), tuple(axis), 1e-4, 0.1, 1.0)
        for axis in np.eye(3)
    ]
    kd = 0.05

    def mode(name, rate):
        return ADCSMode(
            name,
            goal=AngularRateGoal([0.0, 0.0, rate]),
            controller=g.AttitudeController(feedback=g.QuaternionPD(kp=0.01, kd=kd)),
        )

    machine = ADCSStateMachine(
        initial="a",
        modes=[mode("a", 0.02), mode("b", -0.03)],
        timeline=[(1.0, "b")],
    )
    satellite = g.Satellite(
        g.SatelliteGeometry(3.0, np.eye(3) * 0.1),
        g.ADCSSubsystem(reaction_wheels=wheels, N=2, state_machine=machine),
    )
    solver = g.Solver(
        orbital=g.OrbitalSolver(g.KeplerianOrbitalPropagator(0.25)),
        attitude=g.AttitudeSolver(ReferenceAttitudePropagator(0.25, "nadir")),
        tf=1.5,
        progress=False,
    )
    fields = g.ResultsFormat(
        adcs_mode=True,
        reference_torque=True,
        commanded_wheel_torque=True,
        satellite_wheel_momenta=True,
    )
    result = g.simulate(
        satellite,
        env,
        g.DynamicsConfig(),
        state,
        solver,
        backend=backend,
        resultsformat=fields,
        onboard_inputs=OnboardInputs(angular_rate="ideal", wheel_momentum="ideal"),
    ).satellites["sat_000"]

    # Circular nadir tracking gives a constant rate about -y. For a spherical
    # body and three orthogonal wheels the rate-only command is kd * (goal - rate).
    rate = np.tile([0.0, -speed / radius, 0.0], (7, 1))
    goal = np.zeros_like(rate)
    goal[:4, 2] = 0.02
    goal[4:, 2] = -0.03
    expected = kd * (goal - rate)
    np.testing.assert_array_equal(result.adcs_mode[:, 0], [0, 0, 0, 0, 1, 1, 1])
    np.testing.assert_allclose(result.reference_torque, expected, atol=1e-14)
    np.testing.assert_allclose(result.commanded_wheel_torque, expected, atol=1e-14)
    np.testing.assert_allclose(result.satellite_rate, rate, atol=1e-14)
    np.testing.assert_array_equal(result.satellite_wheel_momenta, np.zeros_like(rate))
