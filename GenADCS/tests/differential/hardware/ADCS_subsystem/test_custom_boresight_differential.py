"""Fast cross-backend differential tests for custom pointing boresights on Python, C++, and Rust."""

from __future__ import annotations

from importlib import import_module
import math
from typing import Any, NamedTuple

import numpy as np
import pytest

from GenADCS import (
    ADCSSubsystem,
    AttitudeState,
    CoupledRK4Propagator,
    CoupledSolver,
    DE421,
    DynamicsConfig,
    Earth,
    Environment,
    OnboardInputs,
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
    MRPFeedbackLinearized,
    Passthrough,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.goals import (
    AlongTrackGoal,
    CrossTrackGoal,
    NadirGoal,
    SunGoal,
    VelocityGoal,
    ZenithGoal,
)
from GenADCS.backends.python.state import WheelMomentumState

GOAL_NAMES = (
    "NadirGoal",
    "ZenithGoal",
    "AlongTrackGoal",
    "CrossTrackGoal",
    "VelocityGoal",
    "SunGoal",
)

PY_GOAL_CLASSES = {
    "NadirGoal": NadirGoal,
    "ZenithGoal": ZenithGoal,
    "AlongTrackGoal": AlongTrackGoal,
    "CrossTrackGoal": CrossTrackGoal,
    "VelocityGoal": VelocityGoal,
    "SunGoal": SunGoal,
}


class _GoalRuntime(NamedTuple):
    mu: float
    ephemeris_segments: np.ndarray
    ephemeris_times: np.ndarray
    ephemeris_data: np.ndarray


@pytest.fixture(scope="module")
def goal_backends() -> dict[str, Any]:
    return {
        name: import_module(f"GenADCS.backends.{name}.hardware.ADCS_subsystem.goals")
        for name in ("python", "cpp", "rust")
    }


@pytest.fixture(scope="module")
def goal_runtime() -> _GoalRuntime:
    ephemeris = DE421()
    ephemeris.position(0, 2451545.0)
    return _GoalRuntime(
        mu=3.986004418e14,
        ephemeris_segments=np.ascontiguousarray(ephemeris._segments),
        ephemeris_times=np.ascontiguousarray(ephemeris._times),
        ephemeris_data=np.ascontiguousarray(ephemeris._data),
    )


def _assert_quat_close(q_a: np.ndarray, q_b: np.ndarray, atol: float = 1e-10) -> None:
    assert q_a.shape == (4,)
    assert q_b.shape == (4,)
    sign = 1.0 if float(np.dot(q_a, q_b)) >= 0.0 else -1.0
    assert np.allclose(q_a, sign * q_b, atol=atol)


@pytest.mark.parametrize("goal_name", GOAL_NAMES)
@pytest.mark.parametrize(
    "boresight",
    [
        [1.0, 2.0, -0.5],
        [0.0, 0.0, -1.0],
        np.array([0.0, 1.0, 0.0]),
    ],
)
def test_custom_boresight_unit_goal_evaluation(
    goal_backends: dict[str, Any],
    goal_runtime: _GoalRuntime,
    goal_name: str,
    boresight: Any,
) -> None:
    state = np.array(
        [
            1.0, 0.0, 0.0, 0.0,
            0.01, -0.02, 0.03,
            6_878_137.0, 120_000.0, -45_000.0,
            -120.0, 7_450.0, 1_500.0,
        ],
        dtype=np.float64,
    )
    epoch_jd = 2_460_000.5

    py_mod = goal_backends["python"]
    q_py, w_py = getattr(py_mod, goal_name)(boresight=boresight).reference(
        state, epoch_jd, goal_runtime
    )

    for backend_name in ("cpp", "rust"):
        mod = goal_backends[backend_name]
        q_cur, w_cur = getattr(mod, goal_name)(boresight=boresight).reference(
            state, epoch_jd, goal_runtime
        )
        _assert_quat_close(q_cur, q_py, atol=1e-10)
        assert np.allclose(w_cur, w_py, atol=1e-10)


def _run_simulate_with_goal(goal: Any, backend: str):
    earth = Earth()
    mu = earth.gravitational_parameter
    r0 = 6_878_137.0
    v0 = math.sqrt(mu / r0)
    env = Environment(planetary_body=earth, magnetic_field=IGRF14(), ephemeris=DE421())
    dyn = DynamicsConfig(forces=[], torques=[])
    geom = SatelliteGeometry(mass=12.0, inertia=np.diag((0.15, 0.12, 0.08)), panels=[])
    wheels = [
        ReactionWheel((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), 1e-3, 0.05, 0.5),
        ReactionWheel((0.0, 0.0, 0.0), (0.0, 1.0, 0.0), 1e-3, 0.05, 0.5),
        ReactionWheel((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 1e-3, 0.05, 0.5),
    ]
    ctrl = AttitudeController(
        feedback=MRPFeedbackLinearized(
            kp=np.diag((0.05, 0.05, 0.05)),
            kd=np.diag((0.08, 0.08, 0.08)),
        ),
        feedforward=Passthrough(),
        allocator=L2Allocator(),
    )
    sm = ADCSStateMachine(
        modes=(ADCSMode(name="point", goal=goal, controller=ctrl),),
        initial="point",
    )
    adcs = ADCSSubsystem(
        sensors=[],
        reaction_wheels=wheels,
        magnetorquers=[],
        thrusters=[],
        state_machine=sm,
    )
    sat = Satellite(geometry=geom, adcs=adcs)
    state = State(
        attitude=AttitudeState(orientation=(0.98, 0.1, -0.1, 0.1), rates=(0.01, -0.02, 0.015)),
        orbit=OrbitalState.from_cartesian((r0, 0.0, 0.0), (0.0, v0, 0.0), julian_date=2_461_000.5),
        internal=WheelMomentumState(wheel_momentum=np.zeros(3)),
    )
    solver = CoupledSolver(CoupledRK4Propagator(dt=0.5), tf=3.0)
    rf = ResultsFormat(N=1, satellite_attitude=True, satellite_rate=True)
    return simulate(
        sat,
        env,
        dyn,
        state,
        solver,
        backend=backend,
        resultsformat=rf,
        onboard_inputs=OnboardInputs(
            attitude="ideal", angular_rate="ideal", orbit="ideal", wheel_momentum="ideal"
        ),
    ).satellites["sat_000"]


@pytest.mark.parametrize("goal_name", GOAL_NAMES)
def test_custom_boresight_simulate_differential(goal_name: str) -> None:
    goal_cls = PY_GOAL_CLASSES[goal_name]
    custom_goal = goal_cls(boresight=[1.0, -0.5, 0.25])
    default_goal = goal_cls()

    res_py = _run_simulate_with_goal(custom_goal, "Python")
    res_c = _run_simulate_with_goal(custom_goal, "C")
    res_rust = _run_simulate_with_goal(custom_goal, "Rust")
    res_rust_default = _run_simulate_with_goal(default_goal, "Rust")

    assert np.allclose(res_c.satellite_attitude, res_py.satellite_attitude, atol=1e-9)
    assert np.allclose(res_rust.satellite_attitude, res_py.satellite_attitude, atol=1e-9)
    assert np.allclose(res_c.satellite_rate, res_py.satellite_rate, atol=1e-9)
    assert np.allclose(res_rust.satellite_rate, res_py.satellite_rate, atol=1e-9)
    # Verify custom boresight actually changes the Rust trajectory vs default [0, 0, 1].
    assert not np.allclose(
        res_rust.satellite_attitude[-1], res_rust_default.satellite_attitude[-1], atol=1e-4
    )


def test_custom_boresight_rust_goal_object_in_simulate(goal_backends: dict[str, Any]) -> None:
    rust_goal = goal_backends["rust"].NadirGoal(boresight=[0.0, 1.0, 0.0])
    py_goal = NadirGoal(boresight=[0.0, 1.0, 0.0])

    res_rust = _run_simulate_with_goal(rust_goal, "Rust")
    res_py = _run_simulate_with_goal(py_goal, "Python")

    assert np.allclose(res_rust.satellite_attitude, res_py.satellite_attitude, atol=1e-9)
    assert np.allclose(res_rust.satellite_rate, res_py.satellite_rate, atol=1e-9)
