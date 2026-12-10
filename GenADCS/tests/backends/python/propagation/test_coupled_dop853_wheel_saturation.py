"""CoupledDOP853 treats reaction-wheel saturation as an event.

A wheel at its momentum limit that is pushed further out is held, which makes
the right-hand side discontinuous. Expected values do not come from GenADCS:
an event-driven SciPy integration of the gyrostat equations, a closed-form
piecewise-linear solution when the total angular momentum is zero, and
conservation of inertial angular momentum. Conventions: ``J`` is the total
inertia including the rotors, ``h`` is each wheel's momentum along its unit
axis ``a``, a command ``u`` puts ``+a u`` on the body and ``-u`` on the rotor,
and ``H_b = J w + sum a h``.
"""

from collections.abc import Sequence

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from GenADCS.backends.python.config import DynamicsConfig
from GenADCS.backends.python.environment import Environment
from GenADCS.backends.python.hardware import (
    ADCSSubsystem,
    ReactionWheel,
    Satellite,
    SatelliteGeometry,
)
from GenADCS.backends.python.propagation import CoupledDOP853Propagator
from GenADCS.backends.python.propagation.coupled_propagators import (
    coupled_dop853_propagator,
)
from GenADCS.backends.python.state import (
    AttitudeState,
    OrbitalState,
    State,
    WheelMomentumState,
)

JD = 2461000.5
INERTIA = np.array([[0.13, 0.01, -0.005], [0.01, 0.10, 0.003], [-0.005, 0.003, 0.12]])
Q0 = np.array([0.9, 0.1, -0.3, 0.2]) / np.linalg.norm([0.9, 0.1, -0.3, 0.2])


def _rates(
    inertia: np.ndarray,
    w: np.ndarray,
    h: np.ndarray,
    axes: np.ndarray,
    rotor: Sequence[float],
    command: np.ndarray,
    held: Sequence[bool],
) -> tuple[np.ndarray, np.ndarray]:
    """Gyrostat rates: [J, A; Jw a^T, 1] [wdot; hdot] = [-w x H; -u], held hdot = 0."""
    free = [k for k in range(len(h)) if not held[k]]
    size = 3 + len(free)
    matrix = np.zeros((size, size))
    rhs = np.zeros(size)
    matrix[:3, :3] = inertia
    rhs[:3] = -np.cross(w, inertia @ w + axes.T @ h)
    for row, k in enumerate(free):
        matrix[:3, 3 + row] = axes[k]
        matrix[3 + row, :3] = rotor[k] * axes[k]
        matrix[3 + row, 3 + row] = 1.0
        rhs[3 + row] = -command[k]
    solution = np.linalg.solve(matrix, rhs)
    hdot = np.zeros(len(h))
    hdot[free] = solution[3:]
    return solution[:3], hdot


def _reference(
    inertia: np.ndarray,
    w0: np.ndarray,
    axes: np.ndarray,
    rotor: Sequence[float],
    command: np.ndarray,
    limit: np.ndarray,
    times: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Event-driven SciPy solution from h = 0: locate each saturation, then hold."""
    n = len(limit)
    y = np.concatenate([w0, np.zeros(n)])
    held = [False] * n
    out = np.full((times.size, 3 + n), np.nan)
    t = 0.0
    while t < times[-1]:
        events = []
        for k in range(n):

            def event(_t: float, z: np.ndarray, k: int = k) -> float:
                if held[k]:  # release once the free rate turns inward
                    trial = [held[j] and j != k for j in range(n)]
                    _, rate = _rates(inertia, z[:3], z[3:], axes, rotor, command, trial)
                    return rate[k] * np.sign(z[3 + k])
                return limit[k] - abs(z[3 + k])

            event.terminal = True  # type: ignore[attr-defined]
            event.direction = -1  # type: ignore[attr-defined]
            events.append(event)
        solution = solve_ivp(
            lambda _t, z: np.concatenate(
                _rates(inertia, z[:3], z[3:], axes, rotor, command, held)
            ),
            (t, times[-1]),
            y,
            method="DOP853",
            rtol=1e-13,
            atol=1e-16,
            events=events,
            dense_output=True,
        )
        inside = (times >= t) & (times <= solution.t[-1])
        out[inside] = solution.sol(times[inside]).T
        t, y = solution.t[-1], solution.y[:, -1].copy()
        for k in range(n):
            if solution.status == 1 and solution.t_events[k].size:
                if not held[k]:
                    y[3 + k] = np.sign(y[3 + k]) * limit[k]
                held[k] = not held[k]
    return out[:, :3], out[:, 3:]


def _dcm(q: np.ndarray) -> np.ndarray:
    """Inertial-to-body DCM of a scalar-first quaternion q_body<-inertial."""
    q = q / np.linalg.norm(q)
    s, v = q[0], q[1:]
    skew = np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])
    return (s * s - v @ v) * np.eye(3) + 2.0 * np.outer(v, v) + 2.0 * s * skew


def _integrate(
    monkeypatch: pytest.MonkeyPatch,
    inertia: np.ndarray,
    w0: Sequence[float],
    axes: np.ndarray,
    rotor: Sequence[float],
    command: np.ndarray,
    limit: np.ndarray,
    dt: float,
    tf: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Run CoupledDOP853 with constant wheel commands, recording every dt."""
    wheels = [
        ReactionWheel((0.0, 0.0, 0.0), tuple(a), j, 1.0, m)
        for a, j, m in zip(axes, rotor, limit)
    ]
    satellite = Satellite(
        SatelliteGeometry(12.0, inertia), adcs=ADCSSubsystem(reaction_wheels=wheels)
    )
    prepare = coupled_dop853_propagator._prepare

    def prepare_with_commands(*args: object) -> object:
        runtime = prepare(*args)  # type: ignore[arg-type]
        runtime.wheel_commands[:] = command
        return runtime

    monkeypatch.setattr(coupled_dop853_propagator, "_prepare", prepare_with_commands)
    state = State(
        AttitudeState(list(Q0), list(w0)),
        OrbitalState.from_cartesian([7.0e6, 0.0, 0.0], [0.0, 7500.0, 0.0], JD),
        WheelMomentumState(wheel_momentum=[0.0] * len(limit)),
    )
    times, states = CoupledDOP853Propagator(dt).integrate(
        state,
        satellite,
        Environment(),
        DynamicsConfig(forces=[], torques=[]),
        tf,
        record_every=1,
    )[:2]
    return np.asarray(times), np.asarray(states)


CASES = {
    # w0, axes, rotor inertias, commands, limits, tf
    "one_tilted_wheel_tumbling": (
        [0.3, -0.4, 0.5],
        [[0.6, 0.0, 0.8]],
        [1e-3],
        [-1e-3],
        [0.01],
        40.0,
    ),
    "three_wheels_tumbling": (
        [0.1, -0.2, 0.3],
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        [1e-3] * 3,
        [-4e-4, 3e-4, 2e-4],
        [0.006, 0.004, 0.01],
        60.0,
    ),
    # H = 0, so w x H = 0 and the motion is piecewise linear in time.
    "three_skewed_wheels_at_rest": (
        [0.0, 0.0, 0.0],
        [[1.0, 0.0, 0.0], [0.0, 0.6, 0.8], [0.0, 0.0, 1.0]],
        [1e-3] * 3,
        [-4e-4, 3e-4, 2e-4],
        [0.006, 0.004, 0.01],
        60.0,
    ),
}


@pytest.mark.parametrize("dt", [0.5, 1.0])
@pytest.mark.parametrize("case", list(CASES))
def test_saturating_wheels_match_event_driven_reference(
    monkeypatch: pytest.MonkeyPatch, case: str, dt: float
) -> None:
    w0, axes_list, rotor, command_list, limit_list, tf = CASES[case]
    axes = np.asarray(axes_list, dtype=float)
    command = np.asarray(command_list, dtype=float)
    limit = np.asarray(limit_list, dtype=float)

    times, states = _integrate(
        monkeypatch, INERTIA, w0, axes, rotor, command, limit, dt, tf
    )

    np.testing.assert_allclose(
        times, np.arange(0.0, tf + 0.5 * dt, dt), rtol=0, atol=1e-12
    )
    rate, momentum = _reference(
        INERTIA, np.asarray(w0, float), axes, rotor, command, limit, times
    )
    np.testing.assert_allclose(states[:, 4:7], rate, rtol=0, atol=1e-10)
    np.testing.assert_allclose(states[:, 13:], momentum, rtol=0, atol=1e-12)
    # Every wheel saturates, is held exactly at its limit, and never exceeds it.
    assert np.all(np.abs(states[:, 13:]) <= limit)
    np.testing.assert_array_equal(np.abs(states[-1, 13:]), limit)
    inertial = np.array(
        [_dcm(s[:4]).T @ (INERTIA @ s[4:7] + axes.T @ s[13:]) for s in states]
    )
    drift = np.linalg.norm(inertial - inertial[0], axis=1).max()
    assert drift <= 1e-10 * max(np.linalg.norm(inertial[0]), limit.max())


@pytest.mark.parametrize("crossing", [5.0, 5.25])
@pytest.mark.parametrize("dt", [0.5, 1.0])
def test_single_axis_saturation_on_and_between_samples(
    monkeypatch: pytest.MonkeyPatch, crossing: float, dt: float
) -> None:
    """Body at rest, one wheel on the z principal axis, constant command.

    J_zz w + h = 0, so w_z = u t / (J_zz - Jw) and h = -u t J_zz / (J_zz - Jw)
    until h reaches -limit at ``crossing``, which falls on a sample time or
    between two. Then the wheel is held and the body keeps w_z = limit / J_zz.
    """
    inertia = np.diag([0.0333, 0.0333, 0.00667])
    rotor, command = 5e-6, 2e-4
    bus = inertia[2, 2] - rotor
    limit = command * crossing * inertia[2, 2] / bus

    times, states = _integrate(
        monkeypatch,
        inertia,
        [0.0, 0.0, 0.0],
        np.array([[0.0, 0.0, 1.0]]),
        [rotor],
        np.array([command]),
        np.array([limit]),
        dt,
        20.0,
    )

    np.testing.assert_allclose(
        times, np.arange(0.0, 20.0 + 0.5 * dt, dt), rtol=0, atol=1e-12
    )
    before = times < crossing
    np.testing.assert_allclose(
        states[before, 6], command * times[before] / bus, rtol=1e-12, atol=1e-18
    )
    np.testing.assert_allclose(
        states[before, 13],
        -command * times[before] * inertia[2, 2] / bus,
        rtol=1e-12,
        atol=1e-18,
    )
    np.testing.assert_allclose(
        states[~before, 6], limit / inertia[2, 2], rtol=1e-12, atol=0
    )
    assert np.all(states[~before, 13] == -limit)
    np.testing.assert_array_equal(states[:, 4:6], 0.0)
