"""Reaction-wheel momentum limit in the coupled dynamics.

Expected values come from the rigid-body (gyrostat) equations, solved here with
NumPy, not from the code under test. Conventions: ``J`` is the total inertia
including the rotors, ``h`` is each wheel's momentum along its unit axis ``a``,
the body angular momentum is ``H_b = J w + sum a h`` and the inertial angular
momentum is ``H_i = C(q)^T H_b`` with ``C(q)`` the inertial-to-body DCM of the
scalar-first quaternion. With no external torque ``H_i`` is constant and
``J dw/dt + sum a dh/dt + w x H_b = 0``.
"""

from collections.abc import Sequence

import numpy as np
import pytest

from GenADCS.backends.python.config import DynamicsConfig
from GenADCS.backends.python.environment import Environment
from GenADCS.backends.python.hardware import Satellite, SatelliteGeometry
from GenADCS.backends.python.hardware.ADCS_subsystem import (
    ADCSSubsystem,
    ReactionWheel,
)
from GenADCS.backends.python.propagation import (
    CoupledDOP853Propagator,
    CoupledRK4Propagator,
    RK4AttitudePropagator,
)
from GenADCS.backends.python.propagation.coupled_propagators._coupled_dynamics import (
    RuntimeParameters,
    derivative,
    prepare_runtime,
    project_wheel_momentum,
)
from GenADCS.backends.python.state import (
    AttitudeState,
    OrbitalState,
    State,
    WheelMomentumState,
)

JD = 2461000.5
ROTOR = 1e-3  # wheel rotor inertia, kg m^2
LIMIT = 0.02  # wheel momentum limit, N m s
INERTIA = np.array([[0.13, 0.01, -0.005], [0.01, 0.10, 0.003], [-0.005, 0.003, 0.12]])
TILTED = np.array([0.6, 0.0, 0.8])


def _runtime(axes: Sequence[np.ndarray], commands: Sequence[float]) -> RuntimeParameters:
    wheels = [
        ReactionWheel((0.0, 0.0, 0.0), tuple(axis), ROTOR, 1e-2, LIMIT)
        for axis in axes
    ]
    satellite = Satellite(
        SatelliteGeometry(12.0, INERTIA), adcs=ADCSSubsystem(reaction_wheels=wheels)
    )
    runtime = prepare_runtime(satellite, Environment(), DynamicsConfig())
    runtime.wheel_commands[:] = commands
    return runtime


def _state(rate: Sequence[float], momentum: Sequence[float]) -> np.ndarray:
    return np.concatenate(
        [[1.0, 0.0, 0.0, 0.0], rate, [7.0e6, 0.0, 0.0], [0.0, 7500.0, 0.0], momentum]
    )


def _body_momentum(y: np.ndarray, axes: Sequence[np.ndarray]) -> np.ndarray:
    return INERTIA @ y[4:7] + np.asarray(axes).T @ y[13:]


def _euler_residual(
    y: np.ndarray, dy: np.ndarray, axes: Sequence[np.ndarray]
) -> np.ndarray:
    return (
        INERTIA @ dy[4:7]
        + np.asarray(axes).T @ dy[13:]
        + np.cross(y[4:7], _body_momentum(y, axes))
    )


def _free_solution(
    y: np.ndarray, axes: Sequence[np.ndarray], commands: Sequence[float]
) -> tuple[np.ndarray, np.ndarray]:
    """Every wheel takes its command: (J - sum J_w a a^T) dw = sum a u - w x H_b."""
    matrix = np.asarray(axes)
    command = np.asarray(commands)
    bus = INERTIA - ROTOR * matrix.T @ matrix
    rate = np.linalg.solve(
        bus, matrix.T @ command - np.cross(y[4:7], _body_momentum(y, axes))
    )
    return rate, -command - ROTOR * matrix @ rate


def _dcm(q: np.ndarray) -> np.ndarray:
    """Inertial-to-body DCM of a scalar-first quaternion q_body<-inertial."""
    w, v = q[0], q[1:]
    skew = np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])
    return (w * w - v @ v) * np.eye(3) + 2.0 * np.outer(v, v) + 2.0 * w * skew


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_outward_command_at_limit_is_not_applied(sign: float) -> None:
    command = -sign * 1e-3
    runtime = _runtime([TILTED], [command])
    y = _state([0.3, -0.4, 0.5], [sign * LIMIT])
    _, free_rate = _free_solution(y, [TILTED], [command])
    assert sign * free_rate[0] > 0.0  # the command drives the wheel past its limit

    dy = derivative(y, JD, runtime)

    assert dy[13] == 0.0
    gyroscopic = np.cross(y[4:7], _body_momentum(y, [TILTED]))
    np.testing.assert_allclose(dy[4:7], np.linalg.solve(INERTIA, -gyroscopic), rtol=1e-13)
    residual = _euler_residual(y, dy, [TILTED])
    assert np.linalg.norm(residual) <= 1e-12 * (abs(command) + np.linalg.norm(gyroscopic))


def test_idle_wheel_at_limit_is_held() -> None:
    runtime = _runtime([TILTED], [0.0])
    y = _state([0.3, -0.4, -0.5], [LIMIT])
    _, free_rate = _free_solution(y, [TILTED], [0.0])
    assert free_rate[0] > 0.0  # the body's motion drives the idle wheel outward

    dy = derivative(y, JD, runtime)

    assert dy[13] == 0.0
    gyroscopic = np.cross(y[4:7], _body_momentum(y, [TILTED]))
    np.testing.assert_allclose(dy[4:7], np.linalg.solve(INERTIA, -gyroscopic), rtol=1e-13)
    residual = _euler_residual(y, dy, [TILTED])
    assert np.linalg.norm(residual) <= 1e-12 * np.linalg.norm(gyroscopic)


def test_held_wheel_among_free_wheels_matches_locked_rotor_equations() -> None:
    axes = [TILTED, np.array([0.0, 1.0, 0.0]), np.array([0.8, 0.0, -0.6])]
    commands = [-1e-3, -3e-4, 2e-4]
    runtime = _runtime(axes, commands)
    y = _state([0.3, -0.4, 0.5], [LIMIT, 0.01, 0.0])
    _, free_rate = _free_solution(y, axes, commands)
    assert free_rate[0] > 0.0

    dy = derivative(y, JD, runtime)

    # Holding wheel 0 merges its rotor into the body:
    # (J - sum_free J_w a a^T) dw = sum_free a u - w x H_b.
    free = np.array(axes[1:])
    locked = INERTIA - ROTOR * free.T @ free
    gyroscopic = np.cross(y[4:7], _body_momentum(y, axes))
    expected_rate = np.linalg.solve(locked, free.T @ commands[1:] - gyroscopic)
    np.testing.assert_allclose(dy[4:7], expected_rate, rtol=1e-13)
    assert dy[13] == 0.0
    np.testing.assert_allclose(
        dy[14:], -np.asarray(commands[1:]) - ROTOR * free @ expected_rate, rtol=1e-12
    )
    residual = _euler_residual(y, dy, axes)
    assert np.linalg.norm(residual) <= 1e-12 * (1e-3 + np.linalg.norm(gyroscopic))


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_projection_returns_clipped_momentum_to_body(sign: float) -> None:
    """Wheels 0 and 2 start past opposite limits, wheel 1 inside its limit."""
    axes = [TILTED, np.array([0.0, 1.0, 0.0]), np.array([0.8, 0.0, -0.6])]
    runtime = _runtime(axes, [0.0, 0.0, 0.0])
    y = _state(
        [0.3, -0.4, 0.5], [sign * (LIMIT + 0.005), 0.01, -sign * (LIMIT + 0.002)]
    )
    before = _body_momentum(y, axes)

    project_wheel_momentum(y, runtime)

    np.testing.assert_array_equal(y[13:], [sign * LIMIT, 0.01, -sign * LIMIT])
    # The body gains J^-1 sum a dh for the dh removed from each wheel.
    removed = sign * (0.005 * axes[0] - 0.002 * axes[2])
    np.testing.assert_allclose(
        y[4:7], [0.3, -0.4, 0.5] + np.linalg.solve(INERTIA, removed), rtol=1e-14
    )
    np.testing.assert_allclose(_body_momentum(y, axes), before, rtol=1e-14)


@pytest.mark.parametrize(
    "propagator",
    [
        CoupledRK4Propagator(0.05),
        CoupledDOP853Propagator(1.0),
        RK4AttitudePropagator(0.05),
    ],
    ids=["coupled_rk4", "coupled_dop853", "rk4_attitude"],
)
def test_idle_wheel_at_limit_conserves_inertial_momentum(
    propagator: CoupledRK4Propagator | CoupledDOP853Propagator | RK4AttitudePropagator,
) -> None:
    """A tumbling body with an idle wheel sitting at its limit."""
    wheel = ReactionWheel((0.0, 0.0, 0.0), tuple(TILTED), ROTOR, 1e-2, LIMIT)
    satellite = Satellite(
        SatelliteGeometry(12.0, INERTIA), adcs=ADCSSubsystem(reaction_wheels=[wheel])
    )
    environment = Environment()
    mu = environment.planetary_body.gravitational_parameter
    speed = np.sqrt(mu / 6_878_137.0)
    q0 = np.array([0.9, 0.1, -0.3, 0.2]) / np.linalg.norm([0.9, 0.1, -0.3, 0.2])
    state = State(
        AttitudeState(q0, np.array([0.3, -0.4, 0.5])),
        OrbitalState.from_cartesian(
            [6_878_137.0, 0.0, 0.0], [0.0, 0.9 * speed, 0.436 * speed], JD
        ),
        WheelMomentumState(wheel_momentum=np.array([LIMIT])),
    )

    _, states = propagator.integrate(state, satellite, environment, DynamicsConfig(), tf=100.0)

    momentum = np.array([_dcm(y[:4]).T @ _body_momentum(y, [TILTED]) for y in states])
    change = np.linalg.norm(momentum - momentum[0], axis=1).max()
    assert change <= 1e-7 * np.linalg.norm(momentum[0])
    assert np.abs(states[:, 13]).max() <= LIMIT
    # The wheel leaves its limit and comes back to it during the run.
    left = int(np.argmax(states[:, 13] < LIMIT))
    assert left > 0 and np.any(states[left:, 13] == LIMIT)
