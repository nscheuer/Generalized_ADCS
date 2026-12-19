"""Every kind of device key an ADCS mode, OBC binding or telecommand accepts, through simulate().

``ADCSMode(sensors={...}, actuators={...})``, an OBC ``Mode(bindings={"sensors":
{...}, "actuators": {...}})`` and a ``Telecommand(sensors={...},
actuators={...})`` name the devices to switch with an index, a device instance,
a class, a class name, a device name, a group name, ``"all"``/``"*"`` or a
``("reaction_wheel", i)`` tuple. Each key kind is run alone, on a scenario in
which the named device visibly acts, and the expectation is derived from the
mask. Disabled sensors report NaN and active sensors report finite readings.
A switched-off magnetometer leaves B-dot with no field to read, so the dipole
is exactly zero. A switched-off wheel or magnetorquer commands exactly zero.

Every backend resolves the keys in the shared Python layer
(``GenADCS.backends.shared.device_masks``), so a key gives the same mask on
Python, C++ and Rust, keys apply in dict order, and a key that names no device
raises the same ``ValueError`` before anything is integrated. A wildcard
over an empty inventory is a no-op.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable

import numpy as np
import pytest

from GenADCS import (
    ADCSSubsystem,
    Magnetorquer,
    OnboardInputs,
    ReactionWheel,
    Satellite,
    SatelliteGeometry,
    simulate,
)
from GenADCS.backends.python.hardware import (
    ADCSMode,
    ADCSStateMachine,
    AttitudeController,
    BDot,
    HoganSchaubManagement,
    L2Allocator,
    Mode,
    MRPFeedbackLinearized,
    NoController,
    OBCStateMachine,
    OBCSubsystem,
    Passthrough,
    Telecommand,
    Transition,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.goals import NoGoal, QuaternionGoal
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import (
    Gyroscope,
    Magnetometer,
)

from ._harness import (
    IDENTITY,
    NATIVE,
    Case,
    environment,
    fmt,
    initial_state,
    make_solver,
    no_disturbances,
    require_backend,
    run_case,
)

INERTIA = np.diag((0.08, 0.06, 0.03))
DT, TF = 0.5, 6.0
PLACEMENTS = ("mode", "obc", "telecommand")
BACKENDS = ("Python", *NATIVE)


class _Devices:
    def __init__(self) -> None:
        self.mag = Magnetometer(np.zeros(3), IDENTITY, IDENTITY, 1.0, 1e-30 * np.eye(3), np.zeros(3))
        self.gyro = Gyroscope(np.zeros(3), IDENTITY, IDENTITY, 10.0, 1e-30 * np.eye(3), np.zeros(3))
        self.wheels = [ReactionWheel((0.0, 0.0, 0.0), tuple(a), 1e-4, 0.05, 0.5) for a in np.eye(3)]
        self.mtqs = [Magnetorquer((0.0, 0.0, 0.0), tuple(a), 0.3) for a in np.eye(3)]


def _build(
    mode_kwargs: dict, controller, goal, placement: str, wheels: bool, *, named_pair: bool = False
) -> Case:
    dev = _Devices()
    sensors = [dev.mag, dev.gyro]
    if named_pair:
        dev.gyro.name = "A"
        sensors.append(Gyroscope(np.zeros(3), IDENTITY, IDENTITY, 10.0, 1e-30 * np.eye(3), np.zeros(3)))
    kwargs = {k: v(dev) for k, v in mode_kwargs.items()}
    if placement == "mode":
        modes = [ADCSMode("m", goal=goal, controller=controller, **kwargs)]
        obc = None
    elif placement == "obc":
        modes = [ADCSMode("m", goal=goal, controller=controller)]
        obc = OBCSubsystem(state_machine=OBCStateMachine(
            initial="op", modes=[Mode("op", bindings={"adcs": "m", **kwargs})]
        ))
    else:
        # A telecommand at t=0 carries the mask, so it applies from the first sample.
        modes = [ADCSMode("m", goal=goal, controller=controller)]
        obc = OBCSubsystem(
            state_machine=OBCStateMachine(
                initial="idle",
                modes=[Mode("idle", bindings={"adcs": "m"}), Mode("op", bindings={"adcs": "m"})],
                transitions=[Transition("idle", "op", Telecommand("go", **kwargs))],
            ),
            timeline=[(0.0, "go")],
        )
    adcs = ADCSSubsystem(
        reaction_wheels=dev.wheels if wheels else [], magnetorquers=dev.mtqs, sensors=sensors, N=1,
        state_machine=ADCSStateMachine(initial="m", modes=modes),
    )
    return Case(
        Satellite(SatelliteGeometry(6.0, INERTIA, []), adcs=adcs, obc=obc),
        environment(), no_disturbances(),
        initial_state(rates=(0.05, -0.04, 0.03), wheel_count=3 if wheels else 0,
                      wheel_momentum=(0.004, -0.003, 0.002)),
        make_solver("rk4", DT, TF),
        fmt(
            N=1, commanded_magnetic_dipole=True, commanded_wheel_torque=True, satellite_rate=True,
            magnetometer_reading=True, gyroscope_reading=True,
        ),
        onboard_inputs=OnboardInputs(attitude="ideal", angular_rate="ideal", wheel_momentum="ideal")
        if wheels
        else None,
    )


# ------------------------------------------------------------------ sensors
# key kind -> (builder of the dict key, devices it names)
SENSOR_KEYS: dict[str, tuple[Callable, frozenset[str]]] = {
    "index-0": (lambda d: 0, frozenset({"mag"})),
    "index-1": (lambda d: 1, frozenset({"gyro"})),
    "instance-mag": (lambda d: d.mag, frozenset({"mag"})),
    "instance-gyro": (lambda d: d.gyro, frozenset({"gyro"})),
    "class-Magnetometer": (lambda d: Magnetometer, frozenset({"mag"})),
    "class-Gyroscope": (lambda d: Gyroscope, frozenset({"gyro"})),
    "name-Magnetometer": (lambda d: "Magnetometer", frozenset({"mag"})),
    "name-Gyroscope": (lambda d: "Gyroscope", frozenset({"gyro"})),
    "group-sensors": (lambda d: "sensors", frozenset({"mag", "gyro"})),
    "group-all": (lambda d: "all", frozenset({"mag", "gyro"})),
    "group-star": (lambda d: "*", frozenset({"mag", "gyro"})),
}


def _sensor_run(key: str, placement: str, backend: str) -> dict[str, np.ndarray]:
    make_key, _ = SENSOR_KEYS[key]
    return run_case(
        f"mask-sensor-{key}-{placement}",
        lambda: _build({"sensors": lambda d: {make_key(d): False}}, BDot(gain=3e4), NoGoal(), placement, wheels=False),
        backend,
    )


def _params(keys) -> list:
    return [
        pytest.param(key, placement, backend, id=f"{key}-{placement}-{backend}")
        for key in keys
        for placement in PLACEMENTS
        for backend in BACKENDS
    ]


def _check_reading(values: np.ndarray, disabled: bool) -> None:
    assert values.shape == (int(TF / DT) + 1, 3)
    if disabled:
        assert np.isnan(values).all()
    else:
        assert np.isfinite(values).all()


@pytest.mark.parametrize(("key", "placement", "backend"), _params(SENSOR_KEYS))
def test_sensor_mask_key_kind(key: str, placement: str, backend: str) -> None:
    run = _sensor_run(key, placement, backend)
    off = SENSOR_KEYS[key][1]
    _check_reading(run["gyroscope_reading"], "gyro" in off)
    _check_reading(run["magnetometer_reading"], "mag" in off)
    dipole = run["commanded_magnetic_dipole"]
    if "mag" in off:
        np.testing.assert_array_equal(dipole, 0.0)
    else:
        assert np.max(np.abs(dipole)) > 1e-2


@pytest.mark.parametrize(("key", "placement", "backend"), _params(("A", "Gyroscope", "sensors")))
def test_named_gyroscope_mask(key: str, placement: str, backend: str) -> None:
    """A selects the first gyro, Gyroscope selects both, sensors also selects the magnetometer."""
    run = run_case(
        f"mask-named-{key}-{placement}",
        lambda: _build(
            {"sensors": lambda d: {key: False}}, BDot(gain=3e4), NoGoal(), placement,
            wheels=False, named_pair=True,
        ),
        backend,
    )
    named, other = np.split(run["gyroscope_reading"], 2, axis=1)
    _check_reading(other, key != "A")
    _check_reading(run["magnetometer_reading"], key == "sensors")
    assert named.shape == (int(TF / DT) + 1, 3)
    if np.isfinite(named).all():
        raise AssertionError("named gyro stayed active")
    assert np.isnan(named).all()


# One of two sensors of the same class, by index or by object. The sensors are
# [magnetometer, gyro "A", second gyro].
PAIR_KEYS: dict[str, tuple[Callable, tuple[bool, bool]]] = {
    "index-1": (lambda d: 1, (True, False)),
    "index-2": (lambda d: 2, (False, True)),
    "instance-A": (lambda d: d.gyro, (True, False)),
}


@pytest.mark.parametrize(("key", "placement", "backend"), _params(PAIR_KEYS))
def test_one_of_two_gyroscopes_by_index_or_instance(key: str, placement: str, backend: str) -> None:
    make_key, (first_off, second_off) = PAIR_KEYS[key]
    run = run_case(
        f"mask-pair-{key}-{placement}",
        lambda: _build(
            {"sensors": lambda d: {make_key(d): False}}, BDot(gain=3e4), NoGoal(), placement,
            wheels=False, named_pair=True,
        ),
        backend,
    )
    first, second = np.split(run["gyroscope_reading"], 2, axis=1)
    _check_reading(first, first_off)
    _check_reading(second, second_off)
    _check_reading(run["magnetometer_reading"], False)


# Keys apply in the order the dict lists them: a later key overrides an earlier
# one. Sorting the keys as strings would reverse the first of each pair.
SENSOR_ORDER: dict[str, tuple[dict, bool, bool]] = {
    # name: (mask, magnetometer off, gyro off)
    "all-off-then-mag-on": ({"all": False, "Magnetometer": True}, False, True),
    "mag-on-then-all-off": ({"Magnetometer": True, "all": False}, True, True),
    "index-then-class": ({0: False, Magnetometer: True, "Gyroscope": False}, False, True),
}


@pytest.mark.parametrize(("key", "placement", "backend"), _params(SENSOR_ORDER))
def test_sensor_mask_keys_apply_in_dict_order(key: str, placement: str, backend: str) -> None:
    spec, mag_off, gyro_off = SENSOR_ORDER[key]
    run = run_case(
        f"mask-sensor-order-{key}-{placement}",
        lambda: _build({"sensors": lambda d: dict(spec)}, BDot(gain=3e4), NoGoal(), placement, wheels=False),
        backend,
    )
    _check_reading(run["magnetometer_reading"], mag_off)
    _check_reading(run["gyroscope_reading"], gyro_off)


# ---------------------------------------------------------------- actuators
ACTUATOR_KEYS: dict[str, tuple[Callable, frozenset[str]]] = {
    "tuple-rw": (lambda d: {("reaction_wheel", i): False for i in range(3)}, frozenset({"rw0", "rw1", "rw2"})),
    "tuple-rw1": (lambda d: {("reaction_wheel", 1): False}, frozenset({"rw1"})),
    "class-ReactionWheel": (lambda d: {ReactionWheel: False}, frozenset({"rw0", "rw1", "rw2"})),
    "name-ReactionWheel": (lambda d: {"ReactionWheel": False}, frozenset({"rw0", "rw1", "rw2"})),
    "group-reaction_wheels": (lambda d: {"reaction_wheels": False}, frozenset({"rw0", "rw1", "rw2"})),
    "tuple-mtq": (lambda d: {("magnetorquer", i): False for i in range(3)}, frozenset({"mtq0", "mtq1", "mtq2"})),
    "tuple-mtq2": (lambda d: {("magnetorquer", 2): False}, frozenset({"mtq2"})),
    "class-Magnetorquer": (lambda d: {Magnetorquer: False}, frozenset({"mtq0", "mtq1", "mtq2"})),
    "name-Magnetorquer": (lambda d: {"Magnetorquer": False}, frozenset({"mtq0", "mtq1", "mtq2"})),
    "group-magnetorquers": (lambda d: {"magnetorquers": False}, frozenset({"mtq0", "mtq1", "mtq2"})),
    "group-actuators": (lambda d: {"actuators": False}, frozenset({"rw0", "rw1", "rw2", "mtq0", "mtq1", "mtq2"})),
    "group-all": (lambda d: {"all": False}, frozenset({"rw0", "rw1", "rw2", "mtq0", "mtq1", "mtq2"})),
    "group-star": (lambda d: {"*": False}, frozenset({"rw0", "rw1", "rw2", "mtq0", "mtq1", "mtq2"})),
}


def _controller() -> AttitudeController:
    return AttitudeController(
        feedback=MRPFeedbackLinearized(kp=np.diag((0.05, 0.06, 0.07)), kd=np.diag((0.3, 0.3, 0.3))),
        feedforward=Passthrough(), allocator=L2Allocator(),
        desaturation=HoganSchaubManagement(gain=2e-3, target_momentum=0.0, mtq_gain=5e3),
    )


def _actuator_run(key: str, placement: str, backend: str) -> dict[str, np.ndarray]:
    make_spec, _ = ACTUATOR_KEYS[key]
    return run_case(
        f"mask-actuator-{key}-{placement}",
        lambda: _build({"actuators": make_spec}, _controller(), QuaternionGoal((math.cos(0.1), 0.0, math.sin(0.1), 0.0)),
                       placement, wheels=True),
        backend,
    )


@pytest.mark.parametrize("backend", ("Python", *NATIVE))
def test_unmasked_baseline_acts_on_every_device(backend: str) -> None:
    """Guard for the cases below: with no mask every wheel and magnetorquer commands something."""
    run = run_case("mask-actuator-baseline", lambda: _build({}, _controller(), QuaternionGoal((math.cos(0.1), 0.0, math.sin(0.1), 0.0)), "mode", wheels=True), backend)
    assert np.all(np.max(np.abs(run["commanded_wheel_torque"]), axis=0) > 1e-6)
    assert np.all(np.max(np.abs(run["commanded_magnetic_dipole"]), axis=0) > 1e-5)


def _check_actuators(run: dict[str, np.ndarray], off: frozenset[str]) -> None:
    torque, dipole = run["commanded_wheel_torque"], run["commanded_magnetic_dipole"]
    # Hogan-Schaub dumps the momentum of the wheels that are on, so with every
    # wheel off the magnetorquers have nothing to do and stay at zero too.
    wheels_on = any(f"rw{i}" not in off for i in range(3))
    for i in range(3):
        if f"rw{i}" in off:
            np.testing.assert_array_equal(torque[:, i], 0.0)
        else:
            assert np.max(np.abs(torque[:, i])) > 1e-6, f"wheel {i} should still act"
        if f"mtq{i}" in off or not wheels_on:
            np.testing.assert_array_equal(dipole[:, i], 0.0)
        else:
            assert np.max(np.abs(dipole[:, i])) > 1e-5, f"magnetorquer {i} should still act"


@pytest.mark.parametrize(("key", "placement", "backend"), _params(ACTUATOR_KEYS))
def test_actuator_mask_key_kind(key: str, placement: str, backend: str) -> None:
    run = _actuator_run(key, placement, backend)
    _check_actuators(run, ACTUATOR_KEYS[key][1])

ACTUATOR_ORDER: dict[str, tuple[dict, frozenset[str]]] = {
    "all-off-then-wheels-on": ({"actuators": False, "ReactionWheel": True}, frozenset({"mtq0", "mtq1", "mtq2"})),
    "wheels-on-then-all-off": (
        {"ReactionWheel": True, "actuators": False},
        frozenset({"rw0", "rw1", "rw2", "mtq0", "mtq1", "mtq2"}),
    ),
    "class-off-then-one-on": ({Magnetorquer: False, ("magnetorquer", 1): True}, frozenset({"mtq0", "mtq2"})),
}


@pytest.mark.parametrize(("key", "placement", "backend"), _params(ACTUATOR_ORDER))
def test_actuator_mask_keys_apply_in_dict_order(key: str, placement: str, backend: str) -> None:
    spec, off = ACTUATOR_ORDER[key]
    run = run_case(
        f"mask-actuator-order-{key}-{placement}",
        lambda: _build({"actuators": lambda d: dict(spec)}, _controller(),
                       QuaternionGoal((math.cos(0.1), 0.0, math.sin(0.1), 0.0)), placement, wheels=True),
        backend,
    )
    _check_actuators(run, off)


# ------------------------------------------------------------- invalid keys
# A key that names no device. The message quotes the key as Python writes it.
INVALID_KEYS: dict[str, tuple[str, object]] = {
    "sensor-index-out-of-range": ("sensors", 2),
    "sensor-negative-index": ("sensors", -1),
    "sensor-unknown-name": ("sensors", "StarCamera"),
    "sensor-actuator-class": ("sensors", ReactionWheel),
    "sensor-tuple": ("sensors", ("magnetometer", 0)),
    "sensor-float": ("sensors", 0.5),
    "actuator-bare-index": ("actuators", 0),
    "actuator-tuple-out-of-range": ("actuators", ("reaction_wheel", 3)),
    "actuator-tuple-unknown-kind": ("actuators", ("wheel", 0)),
    "actuator-unknown-name": ("actuators", "Gimbal"),
    "actuator-sensor-class": ("actuators", Gyroscope),
}


@pytest.mark.parametrize(("key", "placement", "backend"), _params(INVALID_KEYS))
def test_unknown_device_key_raises_the_same_error(key: str, placement: str, backend: str) -> None:
    kind, bad = INVALID_KEYS[key]
    require_backend(backend)
    case = _build({kind: lambda d: {bad: False}}, _controller(),
                  QuaternionGoal((math.cos(0.1), 0.0, math.sin(0.1), 0.0)), placement, wheels=True)
    message = f"unknown {kind[:-1]} reference in state machine: {bad!r}"
    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        simulate(
            case.satellite,
            case.environment,
            case.dynamics,
            case.state,
            case.solver,
            backend=backend,
            seed=case.seed,
            resultsformat=case.resultsformat,
            onboard_inputs=case.onboard_inputs,
        )


def _simulate_without_devices(placement: str, backend: str, sensors: dict, actuators: dict) -> None:
    require_backend(backend)
    case = _build(
        {"sensors": lambda d: sensors, "actuators": lambda d: actuators},
        NoController(), NoGoal(), placement, wheels=False,
    )
    case.satellite.adcs.sensors = ()
    case.satellite.adcs.magnetorquers = ()
    simulate(case.satellite, case.environment, case.dynamics, case.state, case.solver,
             backend=backend, seed=case.seed, resultsformat=fmt(satellite_rate=True))


@pytest.mark.parametrize("placement", PLACEMENTS)
@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize(("kind", "key"), [
    ("sensors", 0),
    ("sensors", Gyroscope),
    ("actuators", ("thruster", 0)),
    ("actuators", "main"),
])
def test_explicit_key_with_no_devices_raises(kind, key, placement, backend) -> None:
    masks = {"sensors": {"*": True}, "actuators": {"all": False}}
    masks[kind][key] = kind == "actuators"
    message = f"unknown {kind[:-1]} reference in state machine: {key!r}"
    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        _simulate_without_devices(placement, backend, **masks)


@pytest.mark.parametrize("placement", PLACEMENTS)
@pytest.mark.parametrize("backend", BACKENDS)
def test_wildcards_with_no_devices_are_noops(placement: str, backend: str) -> None:
    _simulate_without_devices(
        placement, backend,
        sensors={"all": True, "*": False, "sensors": True},
        actuators={"all": False, "*": True, "actuators": False},
    )


def test_builtin_actuator_objects_cannot_be_keys() -> None:
    """Wheels, magnetorquers and thrusters compare by value, so Python refuses them as dict keys."""
    dev = _Devices()
    for device in (dev.wheels[0], dev.mtqs[0]):
        with pytest.raises(TypeError, match="unhashable"):
            {device: False}
