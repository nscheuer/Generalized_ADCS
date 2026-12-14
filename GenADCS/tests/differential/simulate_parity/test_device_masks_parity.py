"""Every kind of device key an ADCS mode or OBC binding accepts, through simulate().

``ADCSMode(sensors={...}, actuators={...})`` and an OBC ``Mode(bindings={"sensors":
{...}, "actuators": {...}})`` name the devices to switch with an index, a device
instance, a class, a class name, a group name, ``"all"``/``"*"`` or a
``("reaction_wheel", i)`` tuple. Each key kind is run alone, on a scenario in
which the named device visibly acts, and the expectation is derived from the
mask and not from another backend: a switched-off magnetometer leaves B-dot with
no field to read, so the dipole is exactly zero; a switched-off wheel or
magnetorquer commands exactly zero while the others act. A key kind a backend
does not accept (it raises) or does not honour is an xfail with the measured
behaviour.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
import pytest

from GenADCS import ADCSSubsystem, Magnetorquer, ReactionWheel, Satellite, SatelliteGeometry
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
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import Gyroscope, Magnetometer

from ._harness import IDENTITY, NATIVE, Case, environment, fmt, initial_state, make_solver, no_disturbances, run_case

INERTIA = np.diag((0.08, 0.06, 0.03))
DT, TF = 0.5, 6.0
PLACEMENTS = ("mode", "obc")


class _Devices:
    def __init__(self) -> None:
        self.mag = Magnetometer(np.zeros(3), IDENTITY, IDENTITY, 1.0, 1e-30 * np.eye(3), np.zeros(3))
        self.gyro = Gyroscope(np.zeros(3), IDENTITY, IDENTITY, 10.0, 1e-30 * np.eye(3), np.zeros(3))
        self.wheels = [ReactionWheel((0.0, 0.0, 0.0), tuple(a), 1e-4, 0.05, 0.5) for a in np.eye(3)]
        self.mtqs = [Magnetorquer((0.0, 0.0, 0.0), tuple(a), 0.3) for a in np.eye(3)]


def _build(mode_kwargs: dict, controller, goal, placement: str, wheels: bool) -> Case:
    dev = _Devices()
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
        reaction_wheels=dev.wheels if wheels else [], magnetorquers=dev.mtqs, sensors=[dev.mag, dev.gyro], N=1,
        state_machine=ADCSStateMachine(initial="m", modes=modes),
    )
    return Case(
        Satellite(SatelliteGeometry(6.0, INERTIA, []), adcs=adcs, obc=obc),
        environment(), no_disturbances(),
        initial_state(rates=(0.05, -0.04, 0.03), wheel_count=3 if wheels else 0,
                      wheel_momentum=(0.004, -0.003, 0.002)),
        make_solver("rk4", DT, TF),
        fmt(N=1, commanded_magnetic_dipole=True, commanded_wheel_torque=True, satellite_rate=True),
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


# Measured: Python accepts every key kind; C++ and Rust accept only the string
# keys (class names, group names, "all", "*"). A key of another kind makes C++
# raise TypeError ("... cannot be converted to 'PyString'") and Rust raise
# ValueError ("unknown sensor/actuator/hardware reference"). The only non-string
# key C++ takes is the ("reaction_wheel", i) tuple in an OBC binding.
_REASON = {
    "C": "C++ accepts only string device keys here and raises TypeError for this key kind; Python accepts it",
    "Rust": "Rust accepts only string device keys here and raises ValueError (unknown reference) for this key kind; "
    "Python accepts it",
}
SENSOR_XFAIL: dict[tuple[str, str, str], str] = {
    (key, placement, backend): _REASON[backend]
    for key in ("index-0", "index-1", "instance-mag", "instance-gyro", "class-Magnetometer", "class-Gyroscope")
    for placement in PLACEMENTS
    for backend in NATIVE
}
ACTUATOR_XFAIL: dict[tuple[str, str, str], str] = {
    **{
        (key, placement, backend): _REASON[backend]
        for key in ("class-ReactionWheel", "class-Magnetorquer")
        for placement in PLACEMENTS
        for backend in NATIVE
    },
    **{
        (key, placement, backend): _REASON[backend]
        for key in ("tuple-rw", "tuple-rw1", "tuple-mtq", "tuple-mtq2")
        for placement, backend in (("mode", "C"), ("mode", "Rust"), ("obc", "Rust"))
    },
}


def _params(keys, xfails) -> list:
    out = []
    for key in keys:
        for placement in PLACEMENTS:
            for backend in ("Python", *NATIVE):
                reason = xfails.get((key, placement, backend))
                marks = [pytest.mark.xfail(strict=True, reason=reason)] if reason else []
                out.append(pytest.param(key, placement, backend, marks=marks, id=f"{key}-{placement}-{backend}"))
    return out


@pytest.mark.parametrize(("key", "placement", "backend"), _params(SENSOR_KEYS, SENSOR_XFAIL))
def test_sensor_mask_key_kind(key: str, placement: str, backend: str) -> None:
    run = _sensor_run(key, placement, backend)
    dipole = run["commanded_magnetic_dipole"]
    if "mag" in SENSOR_KEYS[key][1]:
        np.testing.assert_array_equal(dipole, 0.0)  # B-dot has no field to read
    else:
        assert np.max(np.abs(dipole)) > 1e-2  # only the gyro went off: B-dot is unaffected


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
