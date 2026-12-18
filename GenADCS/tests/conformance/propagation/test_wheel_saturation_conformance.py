"""Every backend conserves angular momentum when a reaction wheel saturates.

Expected values are physical laws, not another backend's output. Conventions:
``J`` is the total inertia including the rotors, ``h`` is each wheel's
momentum along its unit axis ``a``, ``H_b = J w + sum a h`` and the inertial
angular momentum is ``H_i = C(q)^T H_b`` with ``C(q)`` the inertial-to-body DCM
of the scalar-first quaternion. No disturbance torques act, so ``H_i`` must
stay at its initial value.
"""

from collections.abc import Mapping
from importlib import import_module
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from GenADCS import OnboardInputs


def _dcm(q: np.ndarray) -> np.ndarray:
    """Inertial-to-body DCM of a scalar-first quaternion q_body<-inertial."""
    q = q / np.linalg.norm(q)
    w, v = q[0], q[1:]
    skew = np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])
    return (w * w - v @ v) * np.eye(3) + 2.0 * np.outer(v, v) + 2.0 * w * skew


def _inertial_momentum(
    fields: Mapping[str, Any], inertia: np.ndarray, axes: np.ndarray
) -> np.ndarray:
    q = np.asarray(fields["satellite_attitude"])
    rate = np.asarray(fields["satellite_rate"])
    momentum = np.asarray(fields["satellite_wheel_momenta"])
    return np.array(
        [
            _dcm(q[k]).T @ (inertia @ rate[k] + axes.T @ momentum[k])
            for k in range(q.shape[0])
        ]
    )


@pytest.fixture
def backend(propagation_backend: SimpleNamespace) -> SimpleNamespace:
    name = propagation_backend.name
    simulate = import_module(f"GenADCS.backends.{name}.simulate")
    return SimpleNamespace(
        **vars(propagation_backend),
        simulate=simulate.simulate,
        ResultsFormat=simulate.ResultsFormat,
        solver=import_module(f"GenADCS.backends.{name}.solver"),
        goals=import_module(f"GenADCS.backends.{name}.hardware.ADCS_subsystem.goals"),
    )


@pytest.mark.parametrize("solver_kind", ["coupled_rk4", "coupled_dop853", "split_rk4"])
def test_idle_wheel_at_limit_conserves_momentum(
    backend: SimpleNamespace, solver_kind: str
) -> None:
    """A tumbling body whose idle wheel sits at its momentum limit."""
    inertia = np.array(
        [[0.13, 0.01, -0.005], [0.01, 0.10, 0.003], [-0.005, 0.003, 0.12]]
    )
    axes = np.array([[0.6, 0.0, 0.8]])
    limit = 0.02
    hw, st, prop, sol = backend.hardware, backend.state, backend.propagation, backend.solver
    wheel = hw.ReactionWheel((0.0, 0.0, 0.0), tuple(axes[0]), 1e-3, 1e-2, limit)
    satellite = hw.Satellite(
        hw.SatelliteGeometry(12.0, inertia), adcs=hw.ADCSSubsystem(reaction_wheels=[wheel])
    )
    environment = backend.environment.Environment()
    mu = environment.planetary_body.gravitational_parameter
    speed = float(np.sqrt(mu / 6_878_137.0))
    q0 = np.array([0.9, 0.1, -0.3, 0.2]) / np.linalg.norm([0.9, 0.1, -0.3, 0.2])
    state = st.State(
        st.AttitudeState(list(q0), [0.3, -0.4, 0.5]),
        st.OrbitalState.from_cartesian(
            [6_878_137.0, 0.0, 0.0], [0.0, 0.9 * speed, 0.436 * speed], 2461000.5
        ),
        st.WheelMomentumState(wheel_momentum=[limit]),
    )
    tf = 100.0
    if solver_kind == "coupled_rk4":
        solver = sol.CoupledSolver(prop.CoupledRK4Propagator(0.05), tf=tf, progress=False)
    elif solver_kind == "coupled_dop853":
        solver = sol.CoupledSolver(prop.CoupledDOP853Propagator(1.0), tf=tf, progress=False)
    else:
        solver = sol.Solver(
            orbital=sol.OrbitalSolver(prop.KeplerianOrbitalPropagator(0.05)),
            attitude=sol.AttitudeSolver(prop.RK4AttitudePropagator(0.05)),
            tf=tf,
            progress=False,
        )

    result = backend.simulate(
        satellite,
        environment,
        backend.config.DynamicsConfig(),
        state,
        solver,
        onboard_inputs=OnboardInputs(
            attitude="ideal", angular_rate="ideal", wheel_momentum="ideal"
        ),
    )

    fields = result.satellites["sat_000"].fields
    momentum = _inertial_momentum(fields, inertia, axes)
    change = np.linalg.norm(momentum - momentum[0], axis=1).max()
    assert change <= 1e-7 * np.linalg.norm(momentum[0])
    wheel_momentum = np.asarray(fields["satellite_wheel_momenta"])[:, 0]
    assert np.abs(wheel_momentum).max() <= limit
    # The wheel leaves its limit and comes back to it during the run.
    left = int(np.argmax(wheel_momentum < limit))
    assert left > 0 and np.any(wheel_momentum[left:] == limit)


def test_controller_cannot_push_saturated_wheel_further(backend: SimpleNamespace) -> None:
    """A controller keeps commanding torque into a saturated wheel.

    One wheel on z, body at rest, so H = 0 and all motion is about z:
    J_zz w_z + h = 0 at all times, which caps the body rate at limit / J_zz.
    """
    inertia = np.diag((0.0333, 0.0333, 0.00667))
    axes = np.array([[0.0, 0.0, 1.0]])
    limit = 2e-4
    hw, st = backend.hardware, backend.state
    wheel = hw.ReactionWheel((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 5e-6, 3e-5, limit)
    target = (np.cos(np.pi / 4), 0.0, 0.0, np.sin(np.pi / 4))
    controller = hw.AttitudeController(
        feedback=hw.MRPFeedbackLinearized(kp=0.01, kd=0.2),
        feedforward=hw.Passthrough(),
        allocator=hw.L2Allocator(),
    )
    adcs = hw.ADCSSubsystem(
        reaction_wheels=[wheel],
        N=1,
        state_machine=hw.ADCSStateMachine(
            initial="slew",
            modes=[
                hw.ADCSMode(
                    "slew", goal=backend.goals.QuaternionGoal(target), controller=controller
                )
            ],
        ),
    )
    satellite = hw.Satellite(hw.SatelliteGeometry(4.0, inertia), adcs=adcs)
    state = st.State(
        st.AttitudeState([1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0]),
        st.OrbitalState.from_cartesian(
            [7_000_000.0, 0.0, 0.0], [0.0, 7_546.0, 0.0], 2_461_000.5
        ),
        st.WheelMomentumState(wheel_momentum=[0.0]),
    )
    solver = backend.solver.CoupledSolver(
        backend.propagation.CoupledRK4Propagator(0.1), tf=60.0, progress=False
    )

    result = backend.simulate(
        satellite,
        backend.environment.Environment(),
        backend.config.DynamicsConfig(forces=[], torques=[]),
        state,
        solver,
        resultsformat=backend.ResultsFormat(commanded_wheel_torque=True),
        onboard_inputs=OnboardInputs(
            attitude="ideal", angular_rate="ideal", wheel_momentum="ideal"
        ),
    )

    fields = result.satellites["sat_000"].fields
    wheel_momentum = np.asarray(fields["satellite_wheel_momenta"])[:, 0]
    command = np.asarray(fields["commanded_wheel_torque"])[:, 0]
    # The run reaches the limit while the controller still commands outward.
    pushed = (np.abs(wheel_momentum) == limit) & (-command * wheel_momentum > 0.0)
    assert pushed.sum() > 10
    momentum = _inertial_momentum(fields, inertia, axes)
    assert np.linalg.norm(momentum, axis=1).max() <= 1e-12 * limit
    rate = np.asarray(fields["satellite_rate"])
    assert np.abs(rate[:, 2]).max() <= limit / inertia[2, 2] * (1.0 + 1e-9)
