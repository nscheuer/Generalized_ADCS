"""ADCS and OBC state machines, timelines and device masks through simulate().

The mode sequence is recorded (``adcs_mode``, ``adcs_goal``, ``obc_mode``) and
must be identical on every backend, as well as the closed-loop history the
modes produce. The masks here use the key kinds every backend accepts (class
names, group names, ``"all"`` and ``"*"``); each key kind on its own, including
the ones only Python accepts, is in ``test_device_masks_parity.py``. A mask must
silence the device it names, and only that device, which is checked on each
backend's own recorded commands (the expected zeros come from the mask, not
from Python). The last test isolates a divergence in how an OBC binding and an
ADCS-mode mask combine.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from GenADCS import ADCSSubsystem, Magnetorquer, ReactionWheel, Satellite, SatelliteGeometry
from GenADCS.backends.python.hardware import (
    ADCSMode,
    ADCSStateMachine,
    After,
    AttitudeController,
    BDot,
    L2Allocator,
    Mode,
    MRPFeedbackLinearized,
    OBCStateMachine,
    OBCSubsystem,
    Passthrough,
    HoganSchaubManagement,
    NoDesaturation,
    Transition,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.goals import NadirGoal, NoGoal, QuaternionGoal
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import Gyroscope, Magnetometer

from ._harness import (
    COMMAND_ATOL,
    IDENTITY,
    NATIVE,
    STATE_TOL,
    Case,
    assert_fields_match,
    environment,
    fmt,
    initial_state,
    make_solver,
    no_disturbances,
    run_case,
)

DT = 0.5
TF = 12.0
EVERY = 1
INERTIA = np.diag((0.08, 0.06, 0.03))
GOAL_Q = np.array([math.cos(0.15), 0.0, math.sin(0.15), 0.0])
FIELDS = (
    "satellite_attitude",
    "satellite_rate",
    "satellite_wheel_momenta",
    "commanded_wheel_torque",
    "commanded_magnetic_dipole",
    "magnetometer_reading",
    "gyroscope_reading",
    "adcs_mode",
    "adcs_goal",
)
OBC_FIELDS = (*FIELDS, "obc_mode")


class _Devices:
    """One set of devices shared by the modes of a scenario, so instance keys resolve."""

    def __init__(self) -> None:
        beta = math.radians(54.735610317245346)
        s, c = math.sin(beta), math.cos(beta)
        axes = [(s, 0.0, c), (0.0, s, c), (-s, 0.0, c), (0.0, -s, c)]
        self.wheels = [ReactionWheel((0.0, 0.0, 0.0), ax, 1e-4, 0.02, 0.5) for ax in axes]
        self.mtqs = [Magnetorquer((0.0, 0.0, 0.0), tuple(a), 0.3) for a in np.eye(3)]
        self.mag = Magnetometer(np.zeros(3), IDENTITY, IDENTITY, 1.0, 1e-30 * np.eye(3), np.zeros(3))
        self.gyro = Gyroscope(np.zeros(3), IDENTITY, IDENTITY, 10.0, 1e-30 * np.eye(3), np.zeros(3))


def _pointing() -> AttitudeController:
    return AttitudeController(
        feedback=MRPFeedbackLinearized(kp=np.diag((0.05, 0.06, 0.07)), kd=np.diag((0.3, 0.3, 0.3))),
        feedforward=Passthrough(),
        allocator=L2Allocator(),
        desaturation=NoDesaturation(),
    )


def _hogan_pointing() -> AttitudeController:
    return AttitudeController(
        feedback=MRPFeedbackLinearized(kp=np.diag((0.05, 0.06, 0.07)), kd=np.diag((0.3, 0.3, 0.3))),
        feedforward=Passthrough(),
        allocator=L2Allocator(),
        desaturation=HoganSchaubManagement(gain=2e-3, target_momentum=0.0, mtq_gain=5e3),
    )


def _modes(masks: bool) -> list[ADCSMode]:
    """Six ADCS modes; with ``masks`` each carries the device masks its name says, else none."""

    def on(**spec):
        return spec if masks else {}

    goal = QuaternionGoal(tuple(GOAL_Q))
    return [
        ADCSMode("detumble", controller=BDot(gain=3e4), sensors=on(**{"all": True}),
                 actuators=on(reaction_wheels=False, magnetorquers=True)),
        ADCSMode("rw_only", goal=goal, controller=_pointing(), actuators=on(magnetorquers=False, reaction_wheels=True)),
        ADCSMode("rw_mtq", goal=goal, controller=_hogan_pointing(), actuators=on(actuators=True)),
        # class names
        ADCSMode("mtq_class_off", goal=NadirGoal(), controller=_pointing(),
                 actuators=on(Magnetorquer=False, ReactionWheel=True),
                 sensors=on(Magnetometer=False, Gyroscope=True)),
        ADCSMode("wheels_class_off", goal=NadirGoal(), controller=_hogan_pointing(),
                 actuators=on(ReactionWheel=False, Magnetorquer=True), sensors=on(sensors=True)),
        # everything back on through "*"
        ADCSMode("restored", goal=goal, controller=_pointing(), actuators=on(**{"*": True}), sensors=on(**{"*": True})),
    ]


TIMELINE = [(0.0, "detumble"), (2.0, "rw_only"), (4.0, "rw_mtq"), (6.0, "mtq_class_off"),
            (8.0, "wheels_class_off"), (10.0, "restored")]
# mode index -> (wheels silent, magnetorquers silent) while it is active
SILENT = {
    0: ((0, 1, 2, 3), ()),
    1: ((), (0, 1, 2)),
    2: ((), ()),
    3: ((), (0, 1, 2)),
    4: ((0, 1, 2, 3), ()),
    5: ((), ()),
}


def _adcs_case(solver: str, obc: bool = False) -> Case:
    dev = _Devices()
    if obc:
        sm = ADCSStateMachine(initial="detumble", modes=_modes(masks=False))
        subsystem = OBCSubsystem(state_machine=OBCStateMachine(
            initial="boot",
            modes=[
                Mode("boot", bindings={"adcs": "detumble", "sensors": {"all": True}}),
                Mode("settle", bindings={"adcs": "rw_only", "actuators": {"magnetorquers": False}}),
                Mode("operate", submodes=[
                    Mode("coarse", bindings={"adcs": "rw_mtq", "actuators": {"reaction_wheels": True}},
                         duration=2.0, auto_target="fine"),
                    Mode("fine", bindings={"adcs": ("restored", QuaternionGoal(tuple(GOAL_Q))),
                                           "sensors": {"Magnetometer": False},
                                           "actuators": {"ReactionWheel": False}}),
                ], bindings={"actuators": {"magnetorquers": False}}),
                Mode("done", bindings={"adcs": "restored", "actuators": {"*": True}, "sensors": {"*": True}}),
            ],
            transitions=[
                Transition("boot", "settle", After(2.0)),
                Transition("settle", "operate", After(2.0)),
                Transition("operate.fine", "done", After(2.0)),
            ],
        ))
        adcs = ADCSSubsystem(reaction_wheels=dev.wheels, magnetorquers=dev.mtqs,
                             sensors=[dev.mag, dev.gyro], N=EVERY, state_machine=sm)
        sat = Satellite(SatelliteGeometry(6.0, INERTIA, []), adcs=adcs, obc=subsystem)
    else:
        sm = ADCSStateMachine(initial="detumble", modes=_modes(masks=True), timeline=list(TIMELINE))
        adcs = ADCSSubsystem(reaction_wheels=dev.wheels, magnetorquers=dev.mtqs,
                             sensors=[dev.mag, dev.gyro], N=EVERY, state_machine=sm)
        sat = Satellite(SatelliteGeometry(6.0, INERTIA, []), adcs=adcs)
    return Case(
        satellite=sat,
        environment=environment(),
        dynamics=no_disturbances(),
        state=initial_state(rates=(0.05, -0.04, 0.03), wheel_count=len(dev.wheels)),
        solver=make_solver(solver, DT, TF),
        resultsformat=fmt(N=EVERY, **{n: True for n in (OBC_FIELDS if obc else FIELDS)}),
    )


def _run(kind: str, solver: str, backend: str) -> dict[str, np.ndarray]:
    return run_case(f"sm-{kind}-{solver}", lambda: _adcs_case(solver, obc=(kind == "obc")), backend)


def _spec(solver: str) -> dict[str, tuple[float, float]]:
    rtol, atol = STATE_TOL[solver]
    command = 1e-8 if solver == "dop853" else COMMAND_ATOL
    spec = {n: (rtol, atol) for n in ("satellite_attitude", "satellite_rate", "satellite_wheel_momenta",
                                      "magnetometer_reading", "gyroscope_reading")}
    spec["commanded_wheel_torque"] = (0.0, command)
    spec["commanded_magnetic_dipole"] = (0.0, command)
    return spec


@pytest.mark.parametrize("backend", NATIVE)
@pytest.mark.parametrize("solver", ("rk4", "dop853", "split"))
@pytest.mark.parametrize("kind", ("timeline", "obc"))
def test_state_machine_history_matches_python(kind: str, solver: str, backend: str) -> None:
    ref = _run(kind, solver, "Python")
    act = _run(kind, solver, backend)
    exact = ("adcs_mode", "adcs_goal") + (("obc_mode",) if kind == "obc" else ())
    assert_fields_match(ref, act, _spec(solver), exact=exact, label=f"{backend} {kind} {solver}")


def _mode_ids(run: dict[str, np.ndarray], name: str) -> np.ndarray:
    return run[name].reshape(len(run["times_s"]), -1)[:, 0].astype(int)


@pytest.mark.parametrize("backend", ("Python", *NATIVE))
def test_adcs_timeline_mode_sequence(backend: str) -> None:
    """The recorded modes follow the timeline: one second per mode pair of 4 rows at dt = 0.5 s."""
    run = _run("timeline", "rk4", backend)
    modes = _mode_ids(run, "adcs_mode")
    times = run["times_s"]
    expected = np.array([sum(1 for t, _ in TIMELINE if t <= s) - 1 for s in times])
    np.testing.assert_array_equal(modes, expected)
    assert set(modes) == set(range(6))


@pytest.mark.parametrize("backend", ("Python", *NATIVE))
def test_obc_mode_sequence(backend: str) -> None:
    """boot -> settle -> operate.coarse -> operate.fine -> done at 2 s steps, driving the ADCS modes."""
    run = _run("obc", "rk4", backend)
    obc = _mode_ids(run, "obc_mode")
    adcs = _mode_ids(run, "adcs_mode")
    # OBC leaf order: boot, settle, operate.coarse, operate.fine, done.
    assert obc[0] == 0 and obc[-1] == 4
    assert list(dict.fromkeys(obc.tolist())) == [0, 1, 2, 3, 4]
    assert list(dict.fromkeys(adcs.tolist())) == [0, 1, 2, 5]


@pytest.mark.parametrize("backend", ("Python", *NATIVE))
def test_masks_silence_exactly_the_named_devices(backend: str) -> None:
    run = _run("timeline", "rk4", backend)
    modes = _mode_ids(run, "adcs_mode")
    torque = run["commanded_wheel_torque"]
    dipole = run["commanded_magnetic_dipole"]
    for mode, (wheels, mtqs) in SILENT.items():
        rows = modes == mode
        assert rows.any(), mode
        # Skip the first row of a mode: the command is held from the previous tick there.
        rows[np.argmax(rows)] = False
        for i in range(torque.shape[1]):
            if i in wheels:
                assert np.all(torque[rows, i] == 0.0), f"mode {mode} wheel {i} should be off"
        for i in range(dipole.shape[1]):
            if i in mtqs:
                assert np.all(dipole[rows, i] == 0.0), f"mode {mode} magnetorquer {i} should be off"
    # And the devices a mask leaves alone do act: wheels in mode 1, magnetorquers in mode 0.
    assert np.max(np.abs(torque[modes == 1])) > 1e-7
    assert np.max(np.abs(dipole[modes == 0])) > 1e-3
    assert np.max(np.abs(torque[modes == 5])) > 1e-7


# ------------------------------------------------- OBC binding against an ADCS-mode mask

def _precedence_case(solver: str) -> Case:
    """The OBC mode switches every actuator off while the ADCS mode it binds switches the magnetorquers on."""
    mtqs = [Magnetorquer((0.0, 0.0, 0.0), tuple(a), 0.3) for a in np.eye(3)]
    mag = Magnetometer(np.zeros(3), IDENTITY, IDENTITY, 1.0, 1e-30 * np.eye(3), np.zeros(3))
    adcs = ADCSSubsystem(
        magnetorquers=mtqs, sensors=[mag], N=1,
        state_machine=ADCSStateMachine(
            initial="detumble",
            modes=[ADCSMode("detumble", goal=NoGoal(), controller=BDot(gain=3e4),
                            actuators={"magnetorquers": True})],
        ),
    )
    obc = OBCSubsystem(state_machine=OBCStateMachine(
        initial="checkout",
        modes=[Mode("checkout", bindings={"adcs": "detumble", "actuators": {"*": False}})],
    ))
    return Case(
        Satellite(SatelliteGeometry(6.0, INERTIA, []), adcs=adcs, obc=obc),
        environment(), no_disturbances(), initial_state(rates=(0.05, -0.04, 0.03)),
        make_solver(solver, DT, 6.0), fmt(N=1, commanded_magnetic_dipole=True, satellite_rate=True),
    )


_PRECEDENCE_XFAIL = pytest.mark.xfail(
    strict=True,
    reason="Python's split solver applies the OBC binding after the ADCS-mode mask (dipole 0); "
    "every other path lets the ADCS-mode mask win (dipole 0.04 A m^2)",
)


@pytest.mark.parametrize("solver", ("rk4", "dop853", "split"))
@pytest.mark.parametrize("backend", ("Python", *NATIVE))
def test_adcs_mode_mask_against_obc_binding(backend: str, solver: str, request: pytest.FixtureRequest) -> None:
    """OBC binding {"*": False} against ADCS mode actuators={"magnetorquers": True}.

    The coupled solvers on Python, and C++ and Rust on every solver, give the
    magnetorquers to the ADCS mode (B-dot commands about 0.04 A m^2). Python's
    split solver keeps them off, so the same configuration detumbles on one
    path and not on the other (the learning_genadcs state_machines.py example
    is exactly this configuration).
    """
    if backend == "Python" and solver == "split":
        request.applymarker(_PRECEDENCE_XFAIL)
    run = run_case(f"sm-precedence-{solver}", lambda: _precedence_case(solver), backend)
    assert np.max(np.abs(run["commanded_magnetic_dipole"])) > 1e-2
