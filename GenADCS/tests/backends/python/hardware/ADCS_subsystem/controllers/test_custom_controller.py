"""User-defined control laws through the public simulation entry point."""

from dataclasses import replace
from importlib.util import find_spec
from threading import Lock

import numpy as np
import pytest
from numba import njit

import GenADCS
from GenADCS import (
    IGRF14,
    ADCSSubsystem,
    AttitudeSolver,
    AttitudeState,
    CoupledDOP853Propagator,
    CoupledRK4Propagator,
    CoupledSolver,
    CustomController,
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
    NoController,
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

# The earlier RunConfig API predates the satellite JSON codec.
HAS_SATELLITE_JSON = hasattr(GenADCS, "RunConfig") and find_spec(
    "GenADCS.backends.shared.runconfig.satellite_codec"
) is not None

DT = 0.25
IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])
ORIGIN = (0.0, 0.0, 0.0)
Z_AXIS = (0.0, 0.0, 1.0)


def _run(adcs, solver=None, backend="Python", *, save_to=None):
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
    if not HAS_SATELLITE_JSON:
        # Legacy files only contain hardware. Reattach the law explicitly.
        saved = SimulationResult.load(path).satellites["sat_000"]
        restored = saved.to_satellite().adcs
        assert restored.controller is None
        restored.controller = controller
        replay = _run(restored)
        np.testing.assert_array_equal(
            replay.commanded_wheel_torque, saved.commanded_wheel_torque
        )
        return

    entry = result.satellite_config["controller"]
    assert entry["requires_reattachment"] is True
    assert "kernel" not in entry["config"]
    run = GenADCS.RunConfig.from_result(path)
    restored = run.satellites[0].adcs
    np.testing.assert_array_equal(restored.controller.params, controller.params)
    assert restored.controller.state_size == controller.state_size
    with pytest.raises(ValueError, match="Reattach the original CustomController"):
        run.simulate()
    restored.controller = controller
    replay = run.simulate().satellites["sat_000"]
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
        )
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
    if HAS_SATELLITE_JSON:
        snapshot = restored.adcs.state_machine
        expected = CustomController
        assert snapshot.modes[0].controller.state_size == 1
        with pytest.raises(ValueError, match="Reattach the original CustomController"):
            _run(restored.adcs)
    else:
        # Legacy to_satellite() omits the ADCS mode table used for plotting.
        from GenADCS.backends.shared.simulationresult.satellite_configuration import (
            _unpacked,
        )

        snapshot = _unpacked(result.satellite_config["adcs_state_machine"])
        expected = NoController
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
