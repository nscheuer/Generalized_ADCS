"""Every backend's CoupledDOP853 runs a slew that drives its wheels into their limit.

A controller keeps commanding torque into saturated wheels, so each wheel is
held at its limit for most of the run. Expected values are physical laws, not
another backend's output. Conventions: ``J`` is the total inertia including
the rotors, ``h`` is each wheel's momentum along its unit axis ``a``,
``H_b = J w + sum a h`` and the inertial angular momentum is ``C(q)^T H_b``
with ``C(q)`` the inertial-to-body DCM of the scalar-first quaternion. The body
starts at rest with idle wheels and no external torque acts, so ``H = 0``
throughout; with every wheel held at ``+-limit`` along a body axis, the body
rate about that axis is ``-h / J_ii``.
"""

from importlib import import_module
from types import SimpleNamespace

import numpy as np
import pytest
from GenADCS import OnboardInputs


def _dcm(q: np.ndarray) -> np.ndarray:
    """Inertial-to-body DCM of a scalar-first quaternion q_body<-inertial."""
    q = q / np.linalg.norm(q)
    w, v = q[0], q[1:]
    skew = np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])
    return (w * w - v @ v) * np.eye(3) + 2.0 * np.outer(v, v) + 2.0 * w * skew


@pytest.mark.parametrize(("wheels", "dt"), [("z", 1.0), ("xyz", 0.125), ("xyz", 0.5)])
def test_dop853_slew_into_wheel_saturation(
    propagation_backend: SimpleNamespace, wheels: str, dt: float
) -> None:
    name = propagation_backend.name
    hw, st = propagation_backend.hardware, propagation_backend.state
    goals = import_module(f"GenADCS.backends.{name}.hardware.ADCS_subsystem.goals")
    solver = import_module(f"GenADCS.backends.{name}.solver")
    simulate = import_module(f"GenADCS.backends.{name}.simulate").simulate
    if wheels == "z":
        inertia = np.diag((0.03, 0.03, 0.01))
        axes = np.array([[0.0, 0.0, 1.0]])
        slew_axis = np.array([0.0, 0.0, 1.0])
    else:
        inertia = np.diag((0.04, 0.035, 0.02))
        axes = np.eye(3)
        slew_axis = np.ones(3) / np.sqrt(3.0)
    limit = 2e-4
    controller = hw.AttitudeController(
        feedback=hw.MRPFeedbackLinearized(kp=0.02, kd=0.2),
        feedforward=hw.Passthrough(),
        allocator=hw.L2Allocator(),
    )
    target = (np.cos(np.pi / 4), *(np.sin(np.pi / 4) * slew_axis))
    adcs = hw.ADCSSubsystem(
        reaction_wheels=[
            hw.ReactionWheel((0.0, 0.0, 0.0), tuple(a), 1e-5, 5e-5, limit) for a in axes
        ],
        N=1,
        state_machine=hw.ADCSStateMachine(
            initial="slew",
            modes=[
                hw.ADCSMode(
                    "slew", goal=goals.QuaternionGoal(target), controller=controller
                )
            ],
        ),
    )
    state = st.State(
        st.AttitudeState([1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0]),
        st.OrbitalState.from_cartesian(
            [7_000_000.0, 0.0, 0.0], [0.0, 7_546.0, 0.0], 2_461_000.5
        ),
        st.WheelMomentumState(wheel_momentum=[0.0] * len(axes)),
    )

    result = simulate(
        hw.Satellite(hw.SatelliteGeometry(4.0, inertia), adcs=adcs),
        propagation_backend.environment.Environment(),
        propagation_backend.config.DynamicsConfig(forces=[], torques=[]),
        state,
        solver.CoupledSolver(
            propagation_backend.propagation.CoupledDOP853Propagator(dt),
            tf=60.0,
            progress=False,
        ),
        onboard_inputs=OnboardInputs(
            attitude="ideal", angular_rate="ideal", wheel_momentum="ideal"
        ),
    )

    fields = result.satellites["sat_000"].fields
    q = np.asarray(fields["satellite_attitude"])
    rate = np.asarray(fields["satellite_rate"])
    momentum = np.asarray(fields["satellite_wheel_momenta"])
    assert q.shape[0] == round(60.0 / dt) + 1
    inertial = np.array(
        [
            _dcm(q[k]).T @ (inertia @ rate[k] + axes.T @ momentum[k])
            for k in range(len(q))
        ]
    )
    assert np.linalg.norm(inertial, axis=1).max() <= 1e-12 * limit
    assert np.abs(momentum).max() <= limit
    held = np.all(np.abs(momentum) == limit, axis=1)
    assert held.mean() > 0.9
    np.testing.assert_allclose(
        rate[held] * np.diag(inertia) @ axes.T, -momentum[held], rtol=1e-9, atol=0
    )
