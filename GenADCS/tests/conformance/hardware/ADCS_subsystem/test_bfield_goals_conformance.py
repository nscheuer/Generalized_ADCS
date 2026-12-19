"""BFieldGoal, AntiBFieldGoal and PerpBFieldGoal on every backend.

Each backend is checked against a reference built in this file, never against
another backend:

- ``B`` and its rate come from that backend's own ``IGRF14`` object
  (``B`` at the spacecraft, ``dB/dt`` from Richardson-extrapolated central
  differences of ``field_inertial_tesla``, split into the motion along ``v``
  and the change in time at a fixed position; see ``_numerical_rate``).
- The frame is written out in NumPy: body +Z along ``B_hat``, ``-B_hat`` or
  ``unit(B_hat x v_hat)`` (0.2.2 fallbacks). With ``constrain_roll=True`` body
  +X is the along-track direction projected normal to +Z (radial when
  parallel) and the body rate is ``-dC/dt C^T`` from a finite difference of
  that frame along the arc with ``B(t) = B + dB/dt t``.
- With ``constrain_roll=False`` (the default) the attitude is the shortest-arc
  rotation from the current one, written out as an axis-angle in NumPy, and the
  rate is ``z x dz/dt`` (finite difference of ``z``) in body axes.
"""

from __future__ import annotations

from importlib import import_module
from types import ModuleType
from typing import Any, NamedTuple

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
from GenADCS.backends.python.environment import CHAOS8, IGRF14, WMM
from GenADCS.backends.python.hardware import (
    ADCSMode,
    ADCSStateMachine,
    AttitudeController,
    L2Allocator,
    MRPFeedbackLinearized,
    Passthrough,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.goals import (
    AntiBFieldGoal,
    BFieldGoal,
    PerpBFieldGoal,
)
from GenADCS.backends.python.hardware.OBC_subsystem import (
    Mode,
    OBCSubsystem,
    StateMachine,
    Telecommand,
    Transition,
)
from GenADCS.backends.python.state import WheelMomentumState
from GenADCS.tests.conformance._numerical_rate import richardson_derivative, time_derivative

MU = 3.986004418e14
JD = 2460000.5
BACKENDS = ("python", "cpp", "rust")
SIM_BACKEND = {"python": "Python", "cpp": "C", "rust": "Rust"}
GOALS = (("BFieldGoal", 0), ("AntiBFieldGoal", 1), ("PerpBFieldGoal", 2))


class _Runtime(NamedTuple):
    mu: float
    magnetic_kind: int
    magnetic_times: np.ndarray
    magnetic_g: np.ndarray
    magnetic_h: np.ndarray
    magnetic_static_g: np.ndarray
    magnetic_static_h: np.ndarray
    magnetic_include_static: bool


@pytest.fixture(scope="module")
def runtime() -> _Runtime:
    model = IGRF14()
    return _Runtime(
        MU, 1, model._epochs, model._g, model._h, np.empty((0, 0)), np.empty((0, 0)), False
    )


def _goals(backend: str) -> ModuleType:
    return import_module(f"GenADCS.backends.{backend}.hardware.ADCS_subsystem.goals")


def _igrf(backend: str) -> Any:
    return import_module(f"GenADCS.backends.{backend}.environment").IGRF14()


def _state(r, v) -> np.ndarray:
    return np.array([1.0, 0, 0, 0, 0, 0, 0, *r, *v], dtype=np.float64)


STATES = (
    _state([6.9e6, 1.2e6, -0.4e6], [-1.1e3, 6.8e3, 3.1e3]),
    _state([1.0e6, -2.0e6, 6.5e6], [7.2e3, 1.5e3, -0.6e3]),
)


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v)


def _body_axes(q: np.ndarray) -> np.ndarray:
    """Rows are the body axes in inertial coordinates (Hamilton, scalar first)."""
    w, x, y, z = q / np.linalg.norm(q)
    return np.array(
        [
            [w * w + x * x - y * y - z * z, 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), w * w - x * x + y * y - z * z, 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), w * w - x * x - y * y + z * z],
        ]
    )


def _hand_frame(mode: int, r: np.ndarray, v: np.ndarray, b: np.ndarray) -> np.ndarray:
    b_hat = _unit(b)
    if mode == 0:
        z = b_hat
    elif mode == 1:
        z = -b_hat
    else:
        perp = np.cross(b_hat, _unit(v))
        if np.linalg.norm(perp) < 1e-6:
            perp = np.cross(b_hat, [1.0, 0.0, 0.0])
            if np.linalg.norm(perp) < 1e-6:
                perp = np.cross(b_hat, [0.0, 1.0, 0.0])
        z = _unit(perp)
    r_hat = _unit(r)
    x_raw = _unit(v - np.dot(v, r_hat) * r_hat)
    if np.linalg.norm(x_raw - np.dot(x_raw, z) * z) < 1e-10:
        x_raw = r_hat
    x = _unit(x_raw - np.dot(x_raw, z) * z)
    return np.vstack([x, np.cross(z, x), z])


def _hand_z(mode: int, r, v, b) -> np.ndarray:
    return _hand_frame(mode, r, v, b)[2]


def _hand_shortest_arc(q_cur: np.ndarray, z: np.ndarray, boresight: np.ndarray) -> np.ndarray:
    """Body axes after the smallest rotation that takes ``boresight`` onto ``z``."""
    c_cur = _body_axes(q_cur)
    u = c_cur @ z  # target in current body axes
    axis = np.cross(boresight, u)
    angle = np.arctan2(np.linalg.norm(axis), boresight @ u)
    k = axis / np.linalg.norm(axis)
    kx = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    rot = np.eye(3) + np.sin(angle) * kx + (1.0 - np.cos(angle)) * kx @ kx
    # rot turns boresight onto u in body axes; the new body axes are rot^T applied.
    return rot.T @ c_cur


def _field_and_rate(
    model: Any, r: np.ndarray, v: np.ndarray, jd: float = JD
) -> tuple[np.ndarray, np.ndarray]:
    b = np.asarray(model.field_inertial_tesla(r, jd))
    along, _ = richardson_derivative(
        lambda s: model.field_inertial_tesla(r + v * s, jd), 4.0, num_steps=6
    )
    in_time, _ = time_derivative(
        lambda _t, epoch: model.field_inertial_tesla(r, epoch),
        jd,
        log2_base_step_days=-8,
        num_steps=6,
    )
    return b, along + in_time


def _hand_rate(mode: int, r, v, b, b_dot, dt: float = 1e-2) -> np.ndarray:
    a = -MU * r / np.linalg.norm(r) ** 3

    def frame(s: float) -> np.ndarray:
        return _hand_frame(mode, r + v * s + 0.5 * a * s * s, v + a * s, b + b_dot * s)

    c_dot = (frame(dt) - frame(-dt)) / (2.0 * dt)
    skew = -c_dot @ frame(0.0).T
    return np.array([skew[2, 1], skew[0, 2], skew[1, 0]])


@pytest.mark.parametrize("backend", BACKENDS)
def test_exports_and_aliases(backend: str) -> None:
    mod = _goals(backend)
    for name, alias in (
        ("BFieldGoal", "bfieldgoal"),
        ("AntiBFieldGoal", "antibfieldgoal"),
        ("PerpBFieldGoal", "perpbfieldgoal"),
    ):
        assert getattr(mod, name) is getattr(mod, alias)
        assert name in mod.__all__ and alias in mod.__all__
        assert isinstance(getattr(mod, name)(), mod.Goal)
        np.testing.assert_array_equal(getattr(mod, name)()._boresight, [0.0, 0.0, 1.0])
        np.testing.assert_allclose(
            getattr(mod, name)(boresight=[0.0, 2.0, 0.0])._boresight, [0.0, 1.0, 0.0]
        )
        assert getattr(mod, name)().constrain_roll is False
        assert getattr(mod, name)(constrain_roll=True).constrain_roll is True


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("goal_name,mode", GOALS)
@pytest.mark.parametrize("state_index", range(len(STATES)))
def test_reference_matches_hand_frame(
    backend: str, goal_name: str, mode: int, state_index: int, runtime: _Runtime
) -> None:
    state = STATES[state_index]
    r, v = state[7:10], state[10:13]
    b, b_dot = _field_and_rate(_igrf(backend), r, v)
    cls = getattr(_goals(backend), goal_name)
    q, w = cls(constrain_roll=True).reference(state, JD, runtime)
    np.testing.assert_allclose(_body_axes(q), _hand_frame(mode, r, v, b), rtol=0, atol=1e-12)
    np.testing.assert_allclose(w, _hand_rate(mode, r, v, b, b_dot), rtol=0, atol=1e-9)
    assert np.linalg.norm(w) > 1e-4

    # Custom boresight: C(q)^T [0, 1, 0] is the pointing direction.
    q_b, _ = cls(boresight=[0.0, 1.0, 0.0], constrain_roll=True).reference(
        state, JD, runtime
    )
    np.testing.assert_allclose(_body_axes(q_b)[1], _hand_frame(mode, r, v, b)[2], rtol=0, atol=1e-12)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("goal_name,mode", GOALS)
@pytest.mark.parametrize("boresight", [(0.0, 0.0, 1.0), (0.0, 0.6, 0.8)])
def test_roll_free_reference_is_shortest_arc(
    backend: str, goal_name: str, mode: int, boresight, runtime: _Runtime
) -> None:
    state = STATES[0].copy()
    state[:4] = _unit(np.array([0.9, 0.2, -0.3, 0.25]))
    r, v = state[7:10], state[10:13]
    b, b_dot = _field_and_rate(_igrf(backend), r, v)
    bs = np.asarray(boresight)
    q, w = getattr(_goals(backend), goal_name)(boresight=bs).reference(state, JD, runtime)
    z = _hand_z(mode, r, v, b)
    expected = _hand_shortest_arc(state[:4], z, bs)
    np.testing.assert_allclose(_body_axes(q), expected, rtol=0, atol=1e-12)
    np.testing.assert_allclose(_body_axes(q).T @ bs, z, rtol=0, atol=1e-12)

    a = -MU * r / np.linalg.norm(r) ** 3
    dt = 1e-2

    def z_at(s: float) -> np.ndarray:
        return _hand_z(mode, r + v * s + 0.5 * a * s * s, v + a * s, b + b_dot * s)

    z_dot = (z_at(dt) - z_at(-dt)) / (2.0 * dt)
    np.testing.assert_allclose(w, expected @ np.cross(z, z_dot), rtol=0, atol=1e-9)
    assert np.linalg.norm(w) > 1e-4


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("include_static", [False, True])
def test_chaos8_runtime_uses_chaos8(backend: str, include_static: bool) -> None:
    """``magnetic_kind == 2`` selects CHAOS-8 with the runtime's static flag."""
    py_model = CHAOS8(include_static=include_static)
    runtime = _Runtime(
        MU,
        2,
        py_model._times,
        py_model._g,
        py_model._h,
        py_model._static_g,
        py_model._static_h,
        include_static,
    )
    model = import_module(f"GenADCS.backends.{backend}.environment").CHAOS8(
        include_static=include_static
    )
    state = STATES[0]
    r, v = state[7:10], state[10:13]
    b, b_dot = _field_and_rate(model, r, v)
    q, w = _goals(backend).PerpBFieldGoal(constrain_roll=True).reference(state, JD, runtime)
    np.testing.assert_allclose(_body_axes(q), _hand_frame(2, r, v, b), rtol=0, atol=1e-12)
    np.testing.assert_allclose(w, _hand_rate(2, r, v, b, b_dot), rtol=0, atol=1e-9)


@pytest.mark.parametrize("backend", BACKENDS)
def test_wmm_runtime_uses_wmm(backend: str) -> None:
    """``magnetic_kind == 3`` selects WMM2025 (valid 2025-2029)."""
    py_model = WMM()
    runtime = _Runtime(
        MU, 3, py_model._epochs, py_model._g, py_model._h,
        np.empty((0, 0)), np.empty((0, 0)), False,
    )
    model = import_module(f"GenADCS.backends.{backend}.environment").WMM()
    jd = 2_461_000.5
    state = STATES[0]
    r, v = state[7:10], state[10:13]
    b, b_dot = _field_and_rate(model, r, v, jd)
    q, w = _goals(backend).BFieldGoal(constrain_roll=True).reference(state, jd, runtime)
    np.testing.assert_allclose(_body_axes(q), _hand_frame(0, r, v, b), rtol=0, atol=1e-12)
    np.testing.assert_allclose(w, _hand_rate(0, r, v, b, b_dot), rtol=0, atol=1e-9)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("goal_name", [g for g, _ in GOALS])
def test_missing_field_model_raises(backend: str, goal_name: str, runtime: _Runtime) -> None:
    goal = getattr(_goals(backend), goal_name)()
    with pytest.raises(ValueError, match="magnetic_field"):
        goal.reference(STATES[0], JD, None)
    with pytest.raises(ValueError, match="magnetic_field"):
        goal.reference(STATES[0], JD, runtime._replace(magnetic_kind=0))
    with pytest.raises(ValueError):
        getattr(_goals(backend), goal_name)(boresight=[0.0, 0.0, 0.0])


def _satellite(goal: Any, obc: Any = None) -> Satellite:
    wheels = [
        ReactionWheel((0.0, 0.0, 0.0), axis, 1e-3, 0.05, 0.5)
        for axis in ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
    ]
    ctrl = AttitudeController(
        feedback=MRPFeedbackLinearized(kp=np.diag((0.05,) * 3), kd=np.diag((0.08,) * 3)),
        feedforward=Passthrough(),
        allocator=L2Allocator(),
    )
    sm = ADCSStateMachine(modes=(ADCSMode(name="point", goal=goal, controller=ctrl),), initial="point")
    adcs = ADCSSubsystem(sensors=[], reaction_wheels=wheels, magnetorquers=[], thrusters=[], state_machine=sm)
    geom = SatelliteGeometry(mass=4.0, inertia=np.diag((0.03, 0.03, 0.01)), panels=[])
    return Satellite(geometry=geom, adcs=adcs, obc=obc)


def _initial_state() -> State:
    r0 = 6_778_137.0
    v0 = np.sqrt(MU / r0)
    return State(
        attitude=AttitudeState(orientation=(1.0, 0.0, 0.0, 0.0), rates=(0.0, 0.0, 0.0)),
        orbit=OrbitalState.from_cartesian(
            (r0, 0.0, 0.0), (0.0, v0 * np.cos(0.9), v0 * np.sin(0.9)), julian_date=2_461_000.5
        ),
        internal=WheelMomentumState(wheel_momentum=np.zeros(3)),
    )


@pytest.mark.parametrize("backend", BACKENDS)
def test_simulate_requires_field_model(backend: str) -> None:
    env = Environment(planetary_body=Earth())
    solver = CoupledSolver(CoupledRK4Propagator(dt=0.5), tf=1.0)
    with pytest.raises(ValueError, match="magnetic_field"):
        simulate(
            _satellite(BFieldGoal()),
            env,
            DynamicsConfig(forces=[], torques=[]),
            _initial_state(),
            solver,
            backend=SIM_BACKEND[backend],
            onboard_inputs=OnboardInputs(
                attitude="ideal", angular_rate="ideal", orbit="ideal", wheel_momentum="ideal"
            ),
        )


@pytest.mark.parametrize("backend", BACKENDS)
def test_obc_command_switches_to_anti_field(backend: str) -> None:
    """ADCS mode on BFieldGoal; an OBC telecommand at 1 s binds AntiBFieldGoal."""
    obc = OBCSubsystem(
        state_machine=StateMachine(
            initial="along",
            modes=[
                Mode("along", bindings={"adcs": "point"}),
                Mode("against", bindings={"adcs": ("point", AntiBFieldGoal())}),
            ],
            transitions=[Transition("along", "against", Telecommand("ANTI"))],
            timeline=[(1.0, "ANTI")],
        )
    )
    env = Environment(planetary_body=Earth(), magnetic_field=IGRF14())
    solver = CoupledSolver(CoupledRK4Propagator(dt=0.5), tf=2.5)
    rf = ResultsFormat(
        N=1, satellite_position=True, goal_attitude=True, goal_rate=True, obc_mode=True
    )
    sat = simulate(
        _satellite(BFieldGoal(), obc),
        env,
        DynamicsConfig(forces=[], torques=[]),
        _initial_state(),
        solver,
        backend=SIM_BACKEND[backend],
        resultsformat=rf,
        onboard_inputs=OnboardInputs(
            attitude="ideal", angular_rate="ideal", orbit="ideal", wheel_momentum="ideal"
        ),
    ).satellites["sat_000"]
    model = _igrf(backend)
    modes = np.asarray(sat.obc_mode).ravel()
    goal_q = np.asarray(sat.goal_attitude)
    assert modes[0] == 0 and modes[-1] == 1
    jd = 2_461_000.5 + np.asarray(sat.times_s) / 86400.0
    for k in range(len(modes)):
        if not np.all(np.isfinite(goal_q[k])):
            continue
        b_hat = _unit(np.asarray(model.field_inertial_tesla(sat.satellite_position[k], jd[k])))
        sign = 1.0 if modes[k] == 0 else -1.0
        angle = np.degrees(np.arccos(np.clip(sign * _body_axes(goal_q[k])[2] @ b_hat, -1, 1)))
        assert angle < 1e-4
    assert np.all(np.isfinite(np.asarray(sat.goal_rate)[-1]))
