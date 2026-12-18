"""Terminal estimator failure survives a visit to an estimator-free mode."""

import numpy as np
import pytest

import GenADCS as g
from GenADCS.backends.python.hardware import (
    ADCSMode,
    ADCSStateMachine,
    AttitudeController,
    QuaternionPD,
)
from GenADCS.backends.python.hardware import OBC_subsystem as obc


@pytest.mark.parametrize("backend", ["Python", "C", "Rust"])
@pytest.mark.parametrize("resume", ["original", "alias", "reset", "backup"])
@pytest.mark.parametrize("policy", ["zero", "hold"])
def test_failure_survives_disabled_mode(backend: str, resume: str, policy: str) -> None:
    q = np.array([1.0, 0.0, 0.0, 0.0])
    zero = np.zeros(3)
    z = np.array([0.0, 0.0, 1.0])
    # P_zz * t**2 overflows at 8 s. A fresh prior would yield a finite
    # solution and a real wheel command before the next failure.
    covariance = 1e-8 * np.eye(6)
    covariance[5, 5] = 4e306
    primary = g.AttitudeMEKF(q, 0.02 * z, covariance, 0.0, propagation="constant_rate")
    backup = g.AttitudeMEKF(q, -0.01 * z, 1e-8 * np.eye(6), 0.0, propagation="constant_rate")
    controller = AttitudeController(feedback=QuaternionPD(kp=0.01, kd=0.01))
    goal = g.AngularRateGoal(0.04 * z)
    modes = [
        ADCSMode(
            name,
            goal=goal,
            controller=controller,
            estimator=estimator,
            reset_estimator=name == "reset",
        )
        for name, estimator in [
            ("original", primary),
            ("off", None),
            ("alias", primary),
            ("reset", primary),
            ("backup", backup),
        ]
    ]
    adcs = g.ADCSSubsystem(
        N=8,
        state_machine=ADCSStateMachine(initial="original", modes=modes),
        reaction_wheels=[g.ReactionWheel((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 0.001, 0.001, 0.5)],
    )
    bindings = [("run", "original"), ("idle", "off"), ("retry", resume), ("valid", resume)]
    cpu = obc.OBCSubsystem(
        N=8,
        estimator_failure=policy,
        estimator_hold_ticks=int(policy == "hold"),
        state_machine=obc.StateMachine(
            initial="run",
            modes=[obc.Mode(name, bindings={"adcs": mode}) for name, mode in bindings],
            transitions=[
                obc.Transition("run", "idle", obc.EstimatorFailed()),
                obc.Transition("idle", "retry", obc.After(4.0)),
                obc.Transition("retry", "valid", obc.EstimatorValid() & ~obc.EstimatorFailed()),
            ],
        ),
    )
    state = g.State(
        g.AttitudeState(q, zero),
        g.OrbitalState.from_cartesian((7e6, 0.0, 0.0), (0.0, 7500.0, 0.0), 2461000.5),
        g.WheelMomentumState(wheel_momentum=[0.0]),
    )
    with np.errstate(over="ignore", invalid="ignore"):
        sat = g.simulate(
            g.Satellite(g.SatelliteGeometry(5.0, 0.125 * np.eye(3)), adcs, obc=cpu),
            g.Environment(),
            g.DynamicsConfig(forces=[], torques=[]),
            state,
            g.CoupledSolver(g.CoupledRK4Propagator(0.5), tf=20.0, progress=False),
            backend=backend,
            onboard_inputs=g.OnboardInputs(wheel_momentum="ideal"),
            resultsformat=g.ResultsFormat(
                estimated_rate=True, commanded_wheel_torque=True, obc_mode=True
            ),
        ).satellites["sat_000"]
    # The OBC polls before estimation. It sees the 8 s failure at 12 s
    # and the outcome of the 16 s retry at 20 s.
    authorized = resume in ("reset", "backup")
    fields = sat.fields
    np.testing.assert_array_equal(
        fields["obc_mode"][::8, 0], [0, 0, 0, 1, 2, 3 if authorized else 2]
    )
    assert np.isnan(fields["estimated_rate"][16:32]).all()
    assert np.isfinite(fields["estimated_rate"][32]).all() == authorized
    torque = fields["commanded_wheel_torque"][:, 0]
    assert torque[0] == pytest.approx(0.0002)
    np.testing.assert_array_equal(torque[24:32], 0.0)
    # Kd * (goal - prior rate) when the estimator is allowed to restart.
    expected = {"reset": 0.0002, "backup": 0.0005}.get(resume, 0.0)
    np.testing.assert_allclose(torque[32:40], expected, atol=1e-14, rtol=0)
