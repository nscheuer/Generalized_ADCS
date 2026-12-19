"""Analytic rate commands with and without an attitude reference."""

from typing import Any

import numpy as np
import pytest

import GenADCS as g
from GenADCS.backends.python import hardware as hw
from GenADCS.backends.python.hardware.ADCS_subsystem.goals import QuaternionGoal

ATTITUDE = np.array([0.28, 0.96, 0.0, 0.0])
X = np.array([1.0, 0.0, 0.0])


def _run(backend: str, policy: str, goal: Any, *, coupled_axes: bool = False) -> Any:
    inertia = np.diag([0.125, 0.13, 0.15])
    wheels = [
        g.ReactionWheel((0.0, 0.0, 0.0), axis, 0.001, 0.02, 0.05)
        for axis in ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
    ]
    gain = 0.02 * np.eye(3)
    momenta = np.zeros(3)
    if coupled_axes:
        gain[1, 0] = 0.03
        momenta[1] = 0.003
    law = hw.AttitudeController(feedback=hw.MRPFeedbackLinearized(kp=0.01, kd=gain))
    mode = hw.ADCSMode("track", controller=law, **({} if goal is None else {"goal": goal}))
    system = g.ADCSSubsystem(
        reaction_wheels=wheels,
        N=1,
        state_machine=hw.ADCSStateMachine(initial="track", modes=[mode]),
    )
    state = g.State(
        g.AttitudeState(ATTITUDE.copy(), 0.1 * X),
        g.OrbitalState.from_cartesian(
            np.array([7e6, 0.0, 0.0]), np.array([0.0, 7200.0, 2100.0]), 2461000.5
        ),
        g.InternalState(wheel_momentum=momenta),
    )
    inputs = g.OnboardInputs(
        attitude="ideal" if policy == "ideal" else "estimated",
        angular_rate="ideal",
        wheel_momentum="ideal",
        on_missing="inhibit" if policy == "inhibit" else "raise",
    )
    return g.simulate(
        g.Satellite(g.SatelliteGeometry(5.0, inertia, []), adcs=system),
        g.Environment(),
        g.DynamicsConfig(forces=[], torques=[]),
        state,
        g.CoupledSolver(g.CoupledRK4Propagator(0.25), tf=0.5),
        onboard_inputs=inputs,
        backend=backend,
        resultsformat=g.ResultsFormat(
            N=1,
            feedforward_attitude=True,
            reference_torque=True,
            commanded_wheel_torque=True,
            satellite_rate=True,
        ),
    ).satellites["sat_000"]


@pytest.mark.parametrize("backend", ["Python", "C", "Rust"])
@pytest.mark.parametrize("policy", ["ideal", "raise", "inhibit"])
@pytest.mark.parametrize("target", ["rate", "none", "omitted"])
def test_rate_only_mrp(backend: str, policy: str, target: str) -> None:
    goal = {"rate": g.AngularRateGoal(0.01 * X), "none": g.NoGoal(), "omitted": None}[target]
    run = _run(backend, policy, goal)
    assert np.isnan(run.feedforward_attitude).all()
    desired = 0.01 if target == "rate" else 0.0
    # With a single-axis spin, the gyroscopic term is zero.
    torque = (0.125 - 0.001) * 0.02 * (desired - run.satellite_rate[:, 0])
    assert np.all(torque < 0.0)
    np.testing.assert_allclose(run.reference_torque, torque[:, None] * X, atol=1e-14)
    np.testing.assert_allclose(run.commanded_wheel_torque, torque[:, None] * X, atol=1e-14)


@pytest.mark.parametrize("backend", ["Python", "C", "Rust"])
def test_mrp_rate_gain_precedes_inertia_and_includes_rotor_momentum(backend: str) -> None:
    run = _run(backend, "raise", g.AngularRateGoal(0.01 * X), coupled_axes=True)
    # The y gain acts on the x error. The y wheel's spin contributes a z torque.
    expected = [-0.09 * 0.02 * 0.124, -0.09 * 0.03 * 0.129, 0.1 * 0.003]
    np.testing.assert_allclose(run.reference_torque[0], expected, atol=1e-14, rtol=0)


@pytest.mark.parametrize("backend", ["Python", "C", "Rust"])
def test_equal_attitude_still_tracks_a_quaternion(backend: str) -> None:
    goal = QuaternionGoal(ATTITUDE.copy())
    run = _run(backend, "ideal", goal)
    # sigma_x = -0.96 / (1 + 0.28). The attitude trajectory retains the MRP drift.
    acceleration = -0.1 * (0.02 - 0.75 * 0.1 / 2)
    np.testing.assert_allclose(run.reference_torque[0], 0.124 * acceleration * X, atol=1e-14)
    np.testing.assert_allclose(run.feedforward_attitude[0], ATTITUDE)
    with pytest.raises(ValueError, match="needs attitude"):
        _run(backend, "raise", goal)
    np.testing.assert_array_equal(_run(backend, "inhibit", goal).commanded_wheel_torque, 0.0)
