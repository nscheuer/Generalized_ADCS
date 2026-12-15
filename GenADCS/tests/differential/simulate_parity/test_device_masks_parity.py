"""Every kind of device key an ADCS mode or OBC binding accepts, through simulate().

``ADCSMode(sensors={...}, actuators={...})`` and an OBC ``Mode(bindings={"sensors":
{...}, "actuators": {...}})`` name the devices to switch with an index, a device
instance, a class, a class name, a device name, a group name, ``"all"``/``"*"`` or a
``("reaction_wheel", i)`` tuple. Each key kind is run alone, on a scenario in
which the named device visibly acts, and the expectation is derived from the
mask. Disabled sensors report NaN and active sensors report finite readings.
A switched-off magnetometer leaves B-dot with no field to read, so the dipole
is exactly zero. A switched-off wheel or magnetorquer commands exactly zero.
Known differences are strict xfails limited to the observed failure.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
import pytest

from GenADCS import (
    ADCSSubsystem,
    Magnetorquer,
    ReactionWheel,
    Satellite,
    SatelliteGeometry,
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
    OBCStateMachine,
    OBCSubsystem,
    Passthrough,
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
    run_case,
)

INERTIA = np.diag((0.08, 0.06, 0.03))
DT, TF = 0.5, 6.0
PLACEMENTS = ("mode", "obc")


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
    else:
        modes = [ADCSMode("m", goal=goal, controller=controller)]
        obc = OBCSubsystem(state_machine=OBCStateMachine(
            initial="op", modes=[Mode("op", bindings={"adcs": "m", **kwargs})]
        ))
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


# C++ reports unknown references, except for OBC actuator tuples. Rust
# rejects non-string keys when converting the dictionary keys to strings.
def _rejected_key(backend: str, placement: str, kind: str):
    if backend == "C":
        reference = "hardware" if placement == "obc" else kind
        error = pytest.RaisesExc(ValueError, match=rf"^unknown {reference} reference in state machine:")
    else:
        error = pytest.RaisesExc(TypeError, match="cannot be converted to 'PyString'")
    return pytest.mark.xfail(strict=True, raises=error, reason=f"{backend} rejects this {kind} key")


SENSOR_XFAIL = {
    (key, placement, backend): _rejected_key(backend, placement, "sensor")
    for key in ("index-0", "index-1", "instance-mag", "instance-gyro", "class-Magnetometer", "class-Gyroscope")
    for placement in PLACEMENTS
    for backend in NATIVE
}
ACTUATOR_XFAIL = {
    **{
        (key, placement, backend): _rejected_key(backend, placement, "actuator")
        for key in ("class-ReactionWheel", "class-Magnetorquer")
        for placement in PLACEMENTS
        for backend in NATIVE
    },
    **{
        (key, placement, backend): _rejected_key(backend, placement, "actuator")
        for key in ("tuple-rw", "tuple-rw1", "tuple-mtq", "tuple-mtq2")
        for placement, backend in (("mode", "C"), ("mode", "Rust"), ("obc", "Rust"))
    },
}


def _params(keys, xfails) -> list:
    out = []
    for key in keys:
        for placement in PLACEMENTS:
            for backend in ("Python", *NATIVE):
                mark = xfails.get((key, placement, backend))
                marks = [mark] if mark else []
                out.append(pytest.param(key, placement, backend, marks=marks, id=f"{key}-{placement}-{backend}"))
    return out


def _check_reading(values: np.ndarray, disabled: bool) -> None:
    assert values.shape == (int(TF / DT) + 1, 3)
    if disabled:
        assert np.isnan(values).all()
    else:
        assert np.isfinite(values).all()


@pytest.mark.parametrize(("key", "placement", "backend"), _params(SENSOR_KEYS, SENSOR_XFAIL))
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


NAMED_XFAIL = {
    **{("A", placement, "C"): _rejected_key("C", placement, "sensor") for placement in PLACEMENTS},
    **{
        ("Gyroscope", placement, "Rust"): pytest.mark.xfail(
            strict=True,
            raises=pytest.RaisesExc(AssertionError, match="^named gyro stayed active"),
            reason="Rust checks only the assigned name on a named gyro",
        )
        for placement in PLACEMENTS
    },
}


@pytest.mark.parametrize(("key", "placement", "backend"), _params(("A", "Gyroscope", "sensors"), NAMED_XFAIL))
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


@pytest.mark.parametrize(("key", "placement", "backend"), _params(ACTUATOR_KEYS, ACTUATOR_XFAIL))
def test_actuator_mask_key_kind(key: str, placement: str, backend: str) -> None:
    run = _actuator_run(key, placement, backend)
    off = ACTUATOR_KEYS[key][1]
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
