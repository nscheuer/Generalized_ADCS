"""Fast cross-backend differential tests for VectorGoal and TwoVectorGoal."""

from importlib import import_module
import math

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
from GenADCS.backends.python.hardware import (
    ADCSMode,
    ADCSStateMachine,
    AttitudeController,
    L2Allocator,
    MRPFeedbackLinearized,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.goals import (
    TwoVectorGoal,
    VectorGoal,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import (
    Gyroscope,
    Magnetometer,
)
from GenADCS.backends.python.hardware.OBC_subsystem import (
    After,
    Mode,
    OBCSubsystem,
    StateMachine,
    Transition,
)
from GenADCS.backends.python.state import WheelMomentumState

BACKENDS = ("Python", "C", "Rust")
BACKEND_MODULE_NAMES = ("python", "cpp", "rust")


def _build_env_and_state():
    earth = Earth()
    mu = earth.gravitational_parameter
    r0 = 6_878_137.0
    v0 = math.sqrt(mu / r0)
    env = Environment(planetary_body=earth)
    dyn = DynamicsConfig(forces=[], torques=[])
    geom = SatelliteGeometry(
        mass=12.0, inertia=np.diag((0.15, 0.12, 0.08)), panels=[]
    )
    state = State(
        attitude=AttitudeState(
            orientation=(0.98, 0.1, -0.1, 0.1), rates=(0.01, -0.01, 0.01)
        ),
        orbit=OrbitalState.from_cartesian(
            (r0, 0.0, 0.0),
            (0.0, v0 * math.cos(0.9), v0 * math.sin(0.9)),
            julian_date=2_460_000.5,
        ),
        internal=WheelMomentumState(wheel_momentum=np.zeros(3)),
    )
    return env, dyn, geom, state


def _rws():
    axes = np.eye(3)
    return [
        ReactionWheel(
            (0.0, 0.0, 0.0),
            axes[i],
            1e-4,
            0.05,
            1.0,
            name=f"rw_{i}",
        )
        for i in range(3)
    ]


def _sensors():
    gyro = Gyroscope(
        position=np.zeros(3),
        orientation=np.array([1.0, 0.0, 0.0, 0.0]),
        misalignment=np.array([1.0, 0.0, 0.0, 0.0]),
        saturation_value=10.0,
        noise=1e-30 * np.eye(3),
        bias=np.zeros(3),
    )
    return [gyro]


def _controller():
    return AttitudeController(
        feedback=MRPFeedbackLinearized(kp=0.2, kd=0.5),
        allocator=L2Allocator(),
    )


def _solver(duration_s: float = 3.0, dt: float = 0.5):
    return CoupledSolver(CoupledRK4Propagator(dt=dt), tf=duration_s)


def _results_format():
    return ResultsFormat(N=1, satellite_attitude=True, satellite_rate=True)


def _make_vector_goal():
    return VectorGoal(
        inertial_vector=[0.0, 1.0, 0.0],
        body_axis=[0.0, 0.0, 1.0],
        inertial_roll=[0.0, 0.0, 1.0],
        body_roll=[1.0, 0.0, 0.0],
        constrain_roll=True,
    )


def _make_vector_goal_unconstrained():
    return VectorGoal(
        inertial_vector=[0.0, 1.0, 0.0],
        body_axis=[0.0, 0.0, 1.0],
    )


def _make_two_vector_goal():
    return TwoVectorGoal(
        inertial_vectors=[[1.0, 0.0, 0.0], [0.0, 1.0, 1.0]],
        body_vectors=[[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
    )


@pytest.mark.parametrize(
    "goal_factory",
    [_make_vector_goal, _make_vector_goal_unconstrained, _make_two_vector_goal],
    ids=["VectorGoal_roll", "VectorGoal_boresight_only", "TwoVectorGoal"],
)
def test_vector_goals_simulate_differential(goal_factory):
    """VectorGoal and TwoVectorGoal match across Python, C++, and Rust in simulate()."""
    env, dyn, geom, state = _build_env_and_state()
    goal = goal_factory()
    sm = ADCSStateMachine(
        initial="point",
        modes=[ADCSMode(name="point", goal=goal, controller=_controller())],
    )
    adcs = ADCSSubsystem(
        sensors=_sensors(),
        reaction_wheels=_rws(),
        state_machine=sm,
    )
    sat = Satellite(geometry=geom, adcs=adcs)
    solver = _solver()
    rf = _results_format()

    results = {}
    for backend in BACKENDS:
        res = simulate(
            sat,
            env,
            dyn,
            state,
            solver,
            backend=backend,
            resultsformat=rf,
            onboard_inputs=OnboardInputs(
                attitude="ideal", angular_rate="ideal", wheel_momentum="ideal"
            ),
        ).satellites["sat_000"]
        results[backend] = res

    py_q = results["Python"].satellite_attitude
    py_w = results["Python"].satellite_rate
    for backend in ("C", "Rust"):
        np.testing.assert_allclose(
            results[backend].satellite_attitude,
            py_q,
            rtol=1e-10,
            atol=1e-10,
            err_msg=f"{backend} orientation mismatch",
        )
        np.testing.assert_allclose(
            results[backend].satellite_rate,
            py_w,
            rtol=1e-10,
            atol=1e-10,
            err_msg=f"{backend} rates mismatch",
        )


def test_vector_goals_timeline_and_obc_differential():
    """ADCSStateMachine timeline and OBC bindings with VectorGoal/TwoVectorGoal match."""
    env, dyn, geom, state = _build_env_and_state()
    vg = _make_vector_goal()
    tvg = _make_two_vector_goal()

    adcs_sm = ADCSStateMachine(
        initial="vec",
        modes=[
            ADCSMode(name="vec", goal=vg, controller=_controller()),
            ADCSMode(name="twovec", goal=tvg, controller=_controller()),
        ],
        timeline=[(2.0, tvg)],
    )
    obc = OBCSubsystem(
        state_machine=StateMachine(
            initial="m1",
            modes=[
                Mode(name="m1", bindings={"adcs": ("vec", vg)}),
                Mode(name="m2", bindings={"adcs": ("twovec", tvg)}),
            ],
            transitions=[Transition(source="m1", target="m2", trigger=After(2.0))],
        )
    )
    adcs = ADCSSubsystem(sensors=_sensors(), reaction_wheels=_rws(), state_machine=adcs_sm)
    sat = Satellite(geometry=geom, adcs=adcs, obc=obc)
    solver = _solver(duration_s=4.0, dt=0.5)
    rf = _results_format()

    results = {
        b: simulate(
            sat,
            env,
            dyn,
            state,
            solver,
            backend=b,
            resultsformat=rf,
            onboard_inputs=OnboardInputs(
                attitude="ideal", angular_rate="ideal", wheel_momentum="ideal"
            ),
        ).satellites["sat_000"]
        for b in BACKENDS
    }
    py_q = results["Python"].satellite_attitude
    py_w = results["Python"].satellite_rate
    for backend in ("C", "Rust"):
        np.testing.assert_allclose(
            results[backend].satellite_attitude, py_q, rtol=1e-10, atol=1e-10
        )
        np.testing.assert_allclose(
            results[backend].satellite_rate, py_w, rtol=1e-10, atol=1e-10
        )


@pytest.mark.parametrize("backend,mod_name", list(zip(BACKENDS, BACKEND_MODULE_NAMES)))
def test_native_backend_vector_goal_objects_in_simulate(backend, mod_name):
    """Backend-native VectorGoal/TwoVectorGoal objects work directly in simulate()."""
    goals_mod = import_module(f"GenADCS.backends.{mod_name}.hardware.ADCS_subsystem.goals")
    vg = goals_mod.VectorGoal(
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        inertial_roll=[0.0, 0.0, 1.0],
        body_roll=[1.0, 0.0, 0.0],
        constrain_roll=True,
    )
    vg_free = goals_mod.VectorGoal([0.0, 1.0, 0.0], [0.0, 0.0, 1.0])
    assert vg_free.constrain_roll is False
    assert vg_free.inertial_roll is None
    assert vg_free.body_roll is None
    assert vg.constrain_roll is True
    tvg = goals_mod.TwoVectorGoal(
        [[1.0, 0.0, 0.0], [0.0, 1.0, 1.0]],
        [[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
    )
    assert vg.inertial_vector.shape == (3,)
    assert vg.body_axis.shape == (3,)
    assert vg.inertial_roll.shape == (3,)
    assert vg.body_roll.shape == (3,)
    assert tvg.inertial_first.shape == (3,)
    assert tvg.inertial_second.shape == (3,)
    assert tvg.body_first.shape == (3,)
    assert tvg.body_second.shape == (3,)

    env, dyn, geom, state = _build_env_and_state()
    sm = ADCSStateMachine(
        initial="vec",
        modes=[ADCSMode(name="vec", goal=vg, controller=_controller())],
        timeline=[(1.5, tvg)],
    )
    adcs = ADCSSubsystem(sensors=_sensors(), reaction_wheels=_rws(), state_machine=sm)
    sat = Satellite(geometry=geom, adcs=adcs)
    res = simulate(
        sat,
        env,
        dyn,
        state,
        _solver(duration_s=3.0, dt=0.5),
        backend=backend,
        resultsformat=_results_format(),
        onboard_inputs=OnboardInputs(
            attitude="ideal", angular_rate="ideal", wheel_momentum="ideal"
        ),
    ).satellites["sat_000"]
    assert res.satellite_attitude.shape[0] > 0
