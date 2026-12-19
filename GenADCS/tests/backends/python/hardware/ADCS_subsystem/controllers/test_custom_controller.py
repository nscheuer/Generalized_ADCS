"""User-defined control laws through the public simulation entry point."""

from dataclasses import replace
from pathlib import Path
from threading import Lock
from typing import Any, cast

import numpy as np
import pytest
from numba import njit

from GenADCS import (
    IGRF14,
    ADCSSubsystem,
    AttitudeSolver,
    AttitudeState,
    CoupledDOP853Propagator,
    CoupledRK4Propagator,
    CoupledSolver,
    ControllerInput,
    CustomController,
    OnboardInputs,
    PointingKind,
    PointingReference,
    DynamicsConfig,
    Environment,
    KeplerianOrbitalPropagator,
    Magnetorquer,
    OrbitalSolver,
    OrbitalState,
    ReactionWheel,
    ResultsFormat,
    RK4AttitudePropagator,
    Satellite,
    SatelliteGeometry,
    SimulationResult,
    Solver,
    State,
    WheelMomentumState,
    simulate,
)
from GenADCS.backends.python.hardware import (
    ADCSMode,
    ADCSStateMachine,
    BDot,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.estimator import AttitudeMEKF
from GenADCS.backends.python.hardware.ADCS_subsystem.goals import (
    AngularRateGoal,
    QuaternionGoal,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import (
    Gyroscope,
    Magnetometer,
)

DT = 0.25
IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])
ORIGIN = (0.0, 0.0, 0.0)
Z_AXIS = (0.0, 0.0, 1.0)
IDEAL_BODY_INPUTS = OnboardInputs(attitude="ideal", angular_rate="ideal", wheel_momentum="ideal")


def _run(
    adcs: ADCSSubsystem,
    solver: Solver | CoupledSolver | None = None,
    backend: str = "Python",
    *,
    save_to: Path | None = None,
    onboard_inputs: OnboardInputs = IDEAL_BODY_INPUTS,
):
    adcs = replace(
        adcs,
        reaction_wheels=[ReactionWheel(ORIGIN, Z_AXIS, 1e-3, 0.025, 1.0)],
        magnetorquers=[Magnetorquer(ORIGIN, Z_AXIS, 0.2)],
    )
    satellite = Satellite(SatelliteGeometry(10.0, np.eye(3)), adcs)
    state = State(
        AttitudeState(IDENTITY, ORIGIN),
        OrbitalState.from_cartesian(
            (6_878_137.0, 0.0, 0.0), (0.0, 7612.6, 0.0), 2461000.5
        ),
        WheelMomentumState(wheel_momentum=np.zeros(1)),
    )
    result = simulate(
        satellite,
        Environment(magnetic_field=IGRF14()),
        DynamicsConfig(),
        state,
        solver or CoupledSolver(CoupledRK4Propagator(DT), tf=1.5, progress=False),
        backend=backend,
        resultsformat=ResultsFormat(
            commanded_wheel_torque=True,
            commanded_magnetic_dipole=True,
            estimated_rate=adcs.estimator is not None,
            gyroscope_reading=any(isinstance(s, Gyroscope) for s in adcs.sensors),
        ),
        onboard_inputs=onboard_inputs,
    )
    if save_to is not None:
        result.save(save_to)
    return result.satellites["sat_000"]


def _ramp(inputs, state, wheel_torque, magnetic_dipole):
    if inputs.readings.size or inputs.sensor_offsets.size:
        raise ValueError("expected empty sensor inputs")
    state[4] += inputs.params[8] * inputs.dt
    wheel_torque[0] = state[4]
    if inputs.time_s < 1.0:
        magnetic_dipole[0] = 0.1 - inputs.time_s


@pytest.mark.parametrize(
    "solver",
    [
        CoupledSolver(CoupledRK4Propagator(DT), tf=1.5, progress=False),
        CoupledSolver(CoupledDOP853Propagator(DT), tf=1.5, progress=False),
        Solver(
            orbital=OrbitalSolver(KeplerianOrbitalPropagator(DT)),
            attitude=AttitudeSolver(RK4AttitudePropagator(DT)),
            tf=1.5,
            progress=False,
        ),
    ],
    ids=["rk4", "dop853", "split"],
)
@pytest.mark.parametrize("build", [CustomController, CustomController.from_python])
def test_commands_are_computed_on_adcs_ticks_and_held_between_them(solver, build):
    # Exercise parameters and state beyond the built-in controller table widths.
    controller = build(_ramp, params=[0.0] * 8 + [0.02], state_size=5)
    adcs = ADCSSubsystem(N=2, controller=controller)
    for _ in range(2):  # The same configuration starts each run with fresh memory.
        result = _run(adcs, solver)
        np.testing.assert_allclose(
            result.commanded_wheel_torque[:, 0],
            [0.01, 0.01, 0.02, 0.02, 0.025, 0.025, 0.025],
        )
        np.testing.assert_allclose(
            result.commanded_magnetic_dipole[:, 0],
            [0.1, 0.1, -0.2, -0.2, 0.0, 0.0, 0.0],
        )
        assert result.satellite_wheel_momenta[1, 0] < 0.0


@pytest.mark.parametrize("build", [CustomController, CustomController.from_python])
def test_saved_controller_requires_reattachment(build, tmp_path):
    controller = build(_ramp, params=[0.0] * 8 + [0.02], state_size=5)
    path = tmp_path / "controller.h5"
    result = _run(ADCSSubsystem(N=2, controller=controller), save_to=path)
    entry = result.satellite_config["controller"]
    assert entry["requires_reattachment"] is True
    assert "kernel" not in entry["config"]
    assert "with_pointing" not in entry["config"]
    saved = SimulationResult.load(path)
    # The law is Python code, which the file does not hold: the result says so.
    assert not saved.rerunnable
    with pytest.raises(TypeError, match="CustomController law is Python code"):
        saved.rerun()
    inputs = saved.to_inputs()
    restored = inputs["satellite"].adcs
    np.testing.assert_array_equal(restored.controller.params, controller.params)
    assert restored.controller.state_size == controller.state_size
    assert cast(Any, restored).controller.with_pointing is False
    with pytest.raises(ValueError, match="Reattach the original CustomController"):
        simulate(**inputs)
    restored.controller = controller
    replay = simulate(**inputs).satellites["sat_000"]
    np.testing.assert_array_equal(
        replay.commanded_wheel_torque, result.commanded_wheel_torque
    )

    del entry["requires_reattachment"]
    with pytest.raises(ValueError, match="marked for reattachment"):
        result.to_satellite()


def _rate_goal(inputs, state, wheel_torque, magnetic_dipole):
    state[0] += inputs.goal_rate[2]
    wheel_torque[0] = state[0]
    magnetic_dipole[0] = 0.1


@njit
def _attitude_goal(inputs, state, wheel_torque, magnetic_dipole):
    wheel_torque[0] = -0.01 * inputs.goal_attitude[0]
    magnetic_dipole[0] = 0.1


def test_mode_switch_selects_law_goal_and_mask_and_resets_memory():
    machine = ADCSStateMachine(
        initial="rate",
        modes=[
            ADCSMode(
                "rate",
                goal=AngularRateGoal((0.0, 0.0, 0.002)),
                controller=CustomController(_rate_goal, state_size=1),
                actuators={"magnetorquers": True},
            ),
            ADCSMode(
                "point",
                goal=QuaternionGoal(IDENTITY),
                controller=CustomController(_attitude_goal),
                actuators={"magnetorquers": False},
            ),
        ],
        timeline=[(1.0, "point"), (1.5, "rate")],
    )
    result = _run(ADCSSubsystem(N=2, state_machine=machine))
    np.testing.assert_allclose(
        result.commanded_wheel_torque[:, 0],
        [0.002, 0.002, 0.004, 0.004, -0.01, -0.01, 0.002],
    )
    np.testing.assert_allclose(
        result.commanded_magnetic_dipole[:, 0], [0.1, 0.1, 0.1, 0.1, 0.0, 0.0, 0.1]
    )


def _feedback(inputs, state, wheel_torque, magnetic_dipole):
    wheel_torque[0] = inputs.rate[2]
    magnetic_dipole[0] = inputs.readings[inputs.sensor_offsets[0] + 2]
    # Accidental writes to the snapshot must not affect telemetry or clipping.
    inputs.readings[:] = 99.0
    inputs.wheel_max_torque[:] = 0.0


def test_controller_receives_current_estimate_and_sensor_reading():
    gyro = Gyroscope(
        np.zeros(3), IDENTITY, IDENTITY, 1.0, np.eye(3) * 1e-6, np.zeros(3)
    )
    estimator = AttitudeMEKF(IDENTITY, np.full(3, 0.01), np.eye(6) * 1e-6, 1e-8)
    result = _run(
        ADCSSubsystem(
            sensors=[gyro],
            estimator=estimator,
            controller=CustomController(_feedback),
        ),
        onboard_inputs=OnboardInputs(orbit="ideal", wheel_momentum="ideal"),
    )
    assert abs(result.estimated_rate[0, 2] - result.satellite_rate[0, 2]) > 1e-4
    np.testing.assert_allclose(
        result.commanded_wheel_torque[:, 0], result.estimated_rate[:, 2]
    )
    np.testing.assert_allclose(
        result.commanded_magnetic_dipole[:, 0], result.gyroscope_reading[:, 2]
    )


def _invalid(inputs, state, wheel_torque, magnetic_dipole):
    wheel_torque[0] = np.nan


def test_nonfinite_output_is_rejected():
    with pytest.raises(ValueError, match="finite"):
        _run(ADCSSubsystem(controller=CustomController(_invalid)))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"params": [np.inf]},
        {"params": [[1.0]]},
        {"state_size": -1},
        {"state_size": 1.5},
    ],
)
def test_invalid_controller_configuration_is_rejected(kwargs):
    with pytest.raises(ValueError, match="params|state_size"):
        CustomController(_ramp, **kwargs)


@pytest.mark.parametrize("build", [CustomController, CustomController.from_python])
def test_pointing_opt_in_requires_a_bool(build: Any) -> None:
    with pytest.raises(TypeError, match="with_pointing must be a bool"):
        build(_ramp, with_pointing="false")


@pytest.mark.parametrize("backend", ["cpp", "Rust"])
@pytest.mark.parametrize("in_mode", [False, True])
@pytest.mark.parametrize("build", [CustomController, CustomController.from_python])
def test_native_backends_reject_custom_laws_before_import(backend, in_mode, build):
    controller = build(_feedback)
    if in_mode:
        machine = ADCSStateMachine(
            initial="track", modes=[ADCSMode("track", controller=controller)]
        )
        adcs = ADCSSubsystem(state_machine=machine)
    else:
        adcs = ADCSSubsystem(controller=controller)
    with pytest.raises(NotImplementedError, match="CustomController"):
        _run(adcs, backend=backend)


def test_overriding_builtin_kernel_does_not_silently_run_the_builtin():
    class OverriddenBDot(BDot):
        kernel = staticmethod(_feedback)

    with pytest.raises(TypeError, match="CustomController"):
        _run(ADCSSubsystem(controller=OverriddenBDot(1.0)))


def test_custom_kind_cannot_redirect_dispatch():
    class WrongKind(CustomController):
        kind = BDot.kind

    with pytest.raises(TypeError, match="CustomController"):
        _run(ADCSSubsystem(controller=WrongKind(_ramp)))


@pytest.mark.parametrize("build", [CustomController, CustomController.from_python])
def test_returned_commands_are_not_silently_ignored(build):
    def returns_command(inputs, state, wheel_torque, magnetic_dipole):
        return 0.01

    with pytest.raises(TypeError, match="return None"):
        _run(ADCSSubsystem(controller=build(returns_command)))


def test_only_the_active_python_callback_runs_and_state_resets_after_bdot():
    mag = Magnetometer(
        np.zeros(3), IDENTITY, IDENTITY, 1.0, np.eye(3) * 1e-18, np.zeros(3)
    )
    ticks = []
    lock = Lock()  # A callback can hold resources that cannot be pickled.

    def make_mode(name, sign):
        def callback(inputs, state, wheel_torque, magnetic_dipole):
            with lock:
                ticks.append((name, inputs.time_s))
            state[0] += 1.0
            wheel_torque[0] = sign * 0.02 * state[0]

        return ADCSMode(
            name, controller=CustomController.from_python(callback, state_size=1)
        )

    machine = ADCSStateMachine(
        initial="forward",
        modes=[
            make_mode("forward", 1),
            ADCSMode("bdot", controller=BDot(5e4)),
            make_mode("reverse", -1),
        ],
        timeline=[(0.5, "bdot"), (1.0, "forward"), (1.25, "reverse")],
    )
    result = _run(ADCSSubsystem(sensors=[mag], state_machine=machine))
    assert ticks == [
        ("forward", 0.0),
        ("forward", 0.25),
        ("forward", 1.0),
        ("reverse", 1.25),
        ("reverse", 1.5),
    ]
    np.testing.assert_allclose(
        result.commanded_wheel_torque[:, 0],
        [0.02, 0.025, 0.0, 0.0, 0.02, -0.02, -0.025],
    )
    assert result.commanded_magnetic_dipole[3, 0] != 0.0
    restored = result.to_satellite()
    snapshot = restored.adcs.state_machine
    expected = CustomController
    assert snapshot.modes[0].controller.state_size == 1
    with pytest.raises(ValueError, match="Reattach the original CustomController"):
        _run(restored.adcs)
    assert snapshot.timeline == machine.timeline
    assert [m.name for m in snapshot.modes] == ["forward", "bdot", "reverse"]
    assert [type(m.controller) for m in snapshot.modes] == [expected, BDot, expected]
    assert isinstance(machine.modes[0].controller, CustomController)
    restored.adcs.state_machine = machine
    replay = _run(restored.adcs)
    np.testing.assert_array_equal(
        replay.commanded_wheel_torque, result.commanded_wheel_torque
    )


def test_python_callback_exception_stops_the_simulation():
    ticks = []

    def fail(inputs, state, wheel_torque, magnetic_dipole):
        ticks.append(inputs.time_s)
        if inputs.time_s >= 0.5:
            raise RuntimeError("controller failed")

    with pytest.raises(RuntimeError, match="controller failed"):
        _run(ADCSSubsystem(N=2, controller=CustomController.from_python(fail)))
    assert ticks == [0.0, 0.5]


@pytest.mark.parametrize("constrain_roll", [False, True])
@pytest.mark.parametrize("split", [False, True])
def test_custom_nadir_reference_matches_orbital_geometry(constrain_roll: bool, split: bool) -> None:
    from GenADCS import NadirGoal

    seen: list[PointingReference] = []

    def observe(
        inputs: ControllerInput,
        state: np.ndarray,
        wheel: np.ndarray,
        dipole: np.ndarray,
        pointing: PointingReference,
    ) -> None:
        seen.append(pointing)

    ctrl = CustomController.from_python(observe, with_pointing=True)
    goal = NadirGoal((0.0, 2.0, 0.0), constrain_roll=constrain_roll)
    mode = ADCSMode("observe", goal=goal, controller=ctrl)
    sm = ADCSStateMachine(initial="observe", modes=[mode])
    solver = None
    if split:
        solver = Solver(
            orbital=OrbitalSolver(KeplerianOrbitalPropagator(DT)),
            attitude=AttitudeSolver(RK4AttitudePropagator(DT)),
            tf=1.5,
            progress=False,
        )
    _run(
        ADCSSubsystem(N=2, state_machine=sm),
        solver,
        onboard_inputs=OnboardInputs(
            attitude="ideal", angular_rate="ideal", orbit="ideal", wheel_momentum="ideal"
        ),
    )
    assert len(seen) == 4
    ref = seen[0]
    assert ref.kind == PointingKind.DIRECTION and ref.constrain_roll == constrain_roll
    np.testing.assert_allclose(ref.boresight_b, [0, 1, 0], atol=1e-14)
    np.testing.assert_allclose(ref.target_i, [-1, 0, 0], atol=1e-14)
    np.testing.assert_allclose(ref.derivative_i, [0, -7612.6 / 6878137.0, 0], atol=1e-14)
    assert seen[-1].target_i[1] < -0.001


def _vector_law(
    inputs: ControllerInput,
    state: np.ndarray,
    wheel: np.ndarray,
    dipole: np.ndarray,
    reference: PointingReference,
) -> None:
    if reference.kind != PointingKind.DIRECTION or not reference.constrain_roll:
        raise ValueError("expected a two-axis reference")
    # Inertial Y maps to body X, and inertial Z to body Y. This is a
    # -120 degree turn around (1,1,1), up to quaternion sign.
    q = reference.goal_attitude
    overlap = 0.5 * (q[0] - q[1] - q[2] - q[3])
    if not abs(abs(overlap) - 1.0) < 1e-12 or np.any(reference.goal_rate != 0.0):
        raise ValueError("unexpected two-axis attitude or rate")
    wheel[0] = 0.01 * reference.target_i[1]
    dipole[0] = 0.05 * reference.boresight_b[0]
    reference.boresight_b[:] = 0.0


def _legacy_law(
    inputs: ControllerInput, state: np.ndarray, wheel: np.ndarray, dipole: np.ndarray
) -> None:
    wheel[0] = -0.01 * inputs.goal_attitude[0]
    dipole[0] = 0.1


def test_pointing_kernel_gets_first_correspondence_and_legacy_mode_keeps_abi():
    from GenADCS import TwoVectorGoal

    x, y = (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)
    vector = CustomController(_vector_law, with_pointing=True)
    goal = TwoVectorGoal((y, Z_AXIS), (x, y))
    machine = ADCSStateMachine(
        initial="observe",
        modes=[
            ADCSMode("observe", goal=goal, controller=vector),
            ADCSMode(
                "point", goal=QuaternionGoal(IDENTITY), controller=CustomController(_legacy_law)
            ),
        ],
        timeline=[(1.0, "point"), (1.5, "observe")],
    )
    result = _run(ADCSSubsystem(N=2, state_machine=machine))
    assert result.commanded_wheel_torque is not None
    assert result.commanded_magnetic_dipole is not None
    np.testing.assert_allclose(
        result.commanded_wheel_torque[:, 0], [0.01] * 4 + [-0.01] * 2 + [0.01]
    )
    np.testing.assert_allclose(
        result.commanded_magnetic_dipole[:, 0], [0.05] * 4 + [0.1] * 2 + [0.05]
    )


@pytest.mark.parametrize(
    "goal", [None, QuaternionGoal(np.array([0.0, 1.0, 0.0, 0.0]), Z_AXIS), AngularRateGoal(Z_AXIS)]
)
def test_callback_does_not_invent_a_direction(
    goal: QuaternionGoal | AngularRateGoal | None,
) -> None:
    seen: list[PointingReference] = []

    def observe(
        inputs: ControllerInput,
        state: np.ndarray,
        wheel: np.ndarray,
        dipole: np.ndarray,
        pointing: PointingReference,
    ) -> None:
        seen.append(pointing)

    ctrl = CustomController.from_python(observe, with_pointing=True)
    if goal is None:
        adcs = ADCSSubsystem(N=2, controller=ctrl)
    else:
        mode = ADCSMode("observe", goal=goal, controller=ctrl)
        sm = ADCSStateMachine(initial="observe", modes=[mode])
        adcs = ADCSSubsystem(N=2, state_machine=sm)
    _run(adcs)
    assert len(seen) == 4
    for ref in seen:
        if isinstance(goal, QuaternionGoal):
            assert ref.kind == PointingKind.ATTITUDE
            np.testing.assert_array_equal(ref.goal_attitude, [0, 1, 0, 0])
        else:
            assert ref.kind == PointingKind.NONE
            assert np.isnan(ref.goal_attitude).all()
        if goal is None:
            assert np.isnan(ref.goal_rate).all()
        else:
            np.testing.assert_array_equal(ref.goal_rate, Z_AXIS)
        assert not ref.constrain_roll
        for value in (ref.target_i, ref.derivative_i, ref.boresight_b):
            assert np.isnan(value).all()


def _attitude_law(
    inputs: ControllerInput,
    state: np.ndarray,
    wheel: np.ndarray,
    dipole: np.ndarray,
    reference: PointingReference,
) -> None:
    if reference.kind != PointingKind.ATTITUDE or not np.isnan(reference.target_i).all():
        raise ValueError("expected a quaternion without a sightline")
    wheel[0] = 0.01 * reference.goal_attitude[1]
    dipole[0] = reference.goal_rate[2]
    # Even a misbehaving law must not damage later commands.
    reference.goal_attitude[:] = 0.0
    reference.goal_rate[:] = 0.0


def test_compiled_attitude_reference_tracks_timeline_and_isolates_goal_arrays() -> None:
    ctrl = CustomController(_attitude_law, with_pointing=True)
    attitude = np.array([0.0, 1.0, 0.0, 0.0])
    initial = QuaternionGoal(attitude, (0.0, 0.0, 0.125))
    mode = ADCSMode("point", goal=initial, controller=ctrl)
    machine = ADCSStateMachine(
        initial="point", modes=[mode], timeline=[(1.0, QuaternionGoal(IDENTITY))]
    )
    result = _run(ADCSSubsystem(N=2, state_machine=machine))
    assert result.commanded_wheel_torque is not None
    assert result.commanded_magnetic_dipole is not None
    np.testing.assert_allclose(result.commanded_wheel_torque[:, 0], [0.01] * 4 + [0.0] * 3)
    np.testing.assert_allclose(result.commanded_magnetic_dipole[:, 0], [0.125] * 4 + [0.0] * 3)


def test_missing_rate_keeps_target_and_spin_about_boresight_does_not_steer_it():
    from GenADCS.backends.python.hardware.ADCS_subsystem.controllers.custom import (
        pointing_reference,
    )

    missing = pointing_reference(IDENTITY, np.full(3, np.nan), Z_AXIS, 0)
    assert missing.kind == PointingKind.DIRECTION and not missing.constrain_roll
    np.testing.assert_array_equal(missing.target_i, Z_AXIS)
    assert np.isnan(missing.derivative_i).all()
    spin = pointing_reference(IDENTITY, np.array([0.0, 0.0, 2.0]), Z_AXIS, 1)
    np.testing.assert_array_equal(spin.derivative_i, ORIGIN)


def test_goal_changes_refresh_the_reference_and_replay_keeps_opt_in(tmp_path: Path) -> None:
    from GenADCS import VectorGoal

    def track(
        inputs: ControllerInput,
        state: np.ndarray,
        wheel: np.ndarray,
        dipole: np.ndarray,
        reference: PointingReference,
    ) -> None:
        if reference.kind == PointingKind.DIRECTION:
            wheel[0] = 0.01 * reference.target_i[1]
            dipole[0] = 0.05 * reference.boresight_b[0]

    controller = CustomController.from_python(track, with_pointing=True)
    x, y = (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)
    machine = ADCSStateMachine(
        initial="track",
        modes=[ADCSMode("track", goal=VectorGoal(y, x), controller=controller)],
        timeline=[(0.5, QuaternionGoal(IDENTITY)), (1.0, VectorGoal((0.0, -1.0, 0.0)))],
    )
    path = tmp_path / "pointing.h5"
    result = _run(ADCSSubsystem(N=2, state_machine=machine), save_to=path)
    assert result.commanded_wheel_torque is not None
    assert result.commanded_magnetic_dipole is not None
    np.testing.assert_allclose(
        result.commanded_wheel_torque[:, 0], [0.01] * 2 + [0.0] * 2 + [-0.01] * 3
    )
    np.testing.assert_allclose(result.commanded_magnetic_dipole[:, 0], [0.05] * 2 + [0.0] * 5)

    saved = SimulationResult.load(path)
    assert not saved.rerunnable
    adcs = cast(Any, saved).to_inputs()["satellite"].adcs
    assert adcs.state_machine.modes[0].controller.with_pointing is True
    with pytest.raises(ValueError, match="Reattach the original CustomController"):
        _run(adcs)
    adcs.state_machine = machine
    np.testing.assert_array_equal(_run(adcs).commanded_wheel_torque, result.commanded_wheel_torque)
