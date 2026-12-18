"""Switch times of the OBC condition triggers and FDIR monitors through ``simulate``.

Every case runs in Python, C++ and Rust. Timing cases use the split, coupled
RK4 and coupled DOP853 solvers (default dt = 0.5 s, OBC every step). Extreme
threshold cases run only the initial tick of coupled RK4. The expected switch times
are derived by hand from the scenario and the tick order below; none is taken
from a backend.

Tick order, t = 0 included: the OBC steps (FDIR, telecommands and After,
InFOV, then condition transitions; at most one transition per tick) and applies
its masks, then the ADCS state machine takes the OBC's command, then the
sensors and the controller. At t = 0 the OBC conditions see the initial
estimate and the goal the ADCS tracks once it takes the OBC's initial command.

HoldFor: entering a state restarts the hold timers of its transitions, except a
timer whose transition is active in both the old and the new state (a
parent-level transition across a submode switch). A state's conditions are
evaluated on the tick it is entered, by any kind of transition, so a hold that
is true from the entry is credited from the entry, as After is; a transition
never fires on the tick its source state was entered.
"""

from __future__ import annotations

import math
from typing import Literal

import numpy as np
import pytest

from GenADCS import (
    ADCSSubsystem,
    AttitudeSolver,
    AttitudeState,
    CoupledDOP853Propagator,
    CoupledRK4Propagator,
    CoupledSolver,
    DE421,
    DynamicsConfig,
    Earth,
    Environment,
    IGRF14,
    KeplerianOrbitalPropagator,
    OrbitalSolver,
    OnboardInputs,
    OrbitalState,
    ResultsFormat,
    RK4AttitudePropagator,
    Satellite,
    SatelliteGeometry,
    Solver,
    State,
    WheelMomentumState,
    simulate,
)
from GenADCS.backends.python.hardware.ADCS_subsystem import (
    ADCSMode,
    ADCSStateMachine,
    AttitudeController,
    MRPFeedbackLinearized,
    Passthrough,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.actuators import ReactionWheel
from GenADCS.backends.python.hardware.ADCS_subsystem.controllers import L2Allocator
from GenADCS.backends.python.hardware.ADCS_subsystem.estimator import (
    AttitudeMEKF,
    AugmentedAttitudeMEKF,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.goals import QuaternionGoal
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import Gyroscope, Magnetometer
from GenADCS.backends.python.hardware.OBC_subsystem import (
    ACEMonitor,
    After,
    AngularRateMonitor,
    Completion,
    CovarianceAbove,
    CovarianceBelow,
    CovarianceMonitor,
    EstimatorValid,
    FDIR,
    FDIRMonitor,
    HoldFor,
    InEclipse,
    MissionTimeAfter,
    Mode,
    OBCSubsystem,
    RateAbove,
    RateBelow,
    RateErrorAbove,
    RateErrorBelow,
    StateMachine,
    SunAngleAbove,
    SunAngleBelow,
    Telecommand,
    Transition,
    Trigger,
    WheelSaturationMonitor,
)

_JD = 2_461_000.5
_DT = 0.5
_BACKENDS = ("Python", "C", "Rust")
_SOLVERS = ("split", "rk4", "dop853")
_IDENTITY = (1.0, 0.0, 0.0, 0.0)
_ENV_DE421 = Environment(planetary_body=Earth(), ephemeris=DE421(), magnetic_field=IGRF14())
_ENV_NO_EPHEMERIS = Environment(planetary_body=Earth(), magnetic_field=IGRF14())
_SUN_KM = DE421().position(0, _JD)
_SUN_DIR = _SUN_KM / np.linalg.norm(_SUN_KM)
# Always true: |w| stays far below 10 rad/s in every scenario here.
_TRUE = RateBelow(10.0)


def _solver(kind: str, tf: float, dt: float = _DT) -> Solver:
    if kind == "split":
        return Solver(
            orbital=OrbitalSolver(KeplerianOrbitalPropagator(dt=dt)),
            attitude=AttitudeSolver(RK4AttitudePropagator(dt=dt)),
            tf=tf,
        )
    if kind == "rk4":
        return Solver(coupled=CoupledSolver(CoupledRK4Propagator(dt), tf=tf, progress=False))
    return Solver(
        coupled=CoupledSolver(
            CoupledDOP853Propagator(dt, rtol=1e-10, atol=1e-12), tf=tf, progress=False
        )
    )


def _sat(obc: OBCSubsystem, *, estimator=None) -> Satellite:
    """Three wheels; ADCS modes "hold" (goal + controller, the initial mode),
    "point" (goal, no controller: torque-free motion) and "free" (no goal, no
    controller). All goals are the identity attitude with zero rate."""
    geometry = SatelliteGeometry(mass=12.0, inertia=np.diag((0.15, 0.12, 0.08)), panels=[])
    axes = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
    rws = [ReactionWheel((0.0, 0.0, 0.0), ax, 1e-3, 0.01, 0.5) for ax in axes]
    ctrl = AttitudeController(
        feedback=MRPFeedbackLinearized(kp=0.05, kd=0.4),
        feedforward=Passthrough(),
        allocator=L2Allocator(),
    )
    identity = np.array(_IDENTITY)
    sensors = []
    if estimator is not None:
        sensors = [
            Gyroscope(
                position=np.zeros(3),
                orientation=identity,
                misalignment=identity,
                saturation_value=10.0,
                noise=(1e-4) ** 2 * np.eye(3),
                bias=np.zeros(3),
            )
        ]
    adcs = ADCSSubsystem(
        sensors=sensors,
        reaction_wheels=rws,
        estimator=estimator,
        state_machine=ADCSStateMachine(
            initial="hold",
            modes=[
                ADCSMode("hold", goal=QuaternionGoal(identity), controller=ctrl),
                ADCSMode("point", goal=QuaternionGoal(identity)),
                ADCSMode("free"),
            ],
        ),
    )
    return Satellite(geometry=geometry, adcs=adcs, obc=obc)


def _mekf(p0: float) -> AttitudeMEKF:
    return AttitudeMEKF(np.array(_IDENTITY), np.zeros(3), p0 * np.eye(6), 1e-8 * np.eye(3))


def _state(*, q=_IDENTITY, w=(0.0, 0.0, 0.0), r=None, h=(0.0, 0.0, 0.0)) -> State:
    r = np.array((6_878_137.0, 0.0, 0.0) if r is None else r, dtype=float)
    perp = np.cross(r, (0.0, 0.0, 1.0))
    if np.linalg.norm(perp) < 1e-3 * np.linalg.norm(r):
        perp = np.cross(r, (0.0, 1.0, 0.0))
    v = 7_600.0 * perp / np.linalg.norm(perp)
    return State(
        attitude=AttitudeState(orientation=tuple(map(float, q)), rates=tuple(map(float, w))),
        orbit=OrbitalState.from_cartesian(
            position=tuple(r.tolist()), velocity=tuple(v.tolist()), julian_date=_JD
        ),
        internal=WheelMomentumState(wheel_momentum=np.asarray(h, dtype=float)),
    )


def _modes(adcs: str, names=("a", "b", "safe")) -> list[Mode]:
    return [Mode(n, bindings={"adcs": adcs}) for n in names]


def _obc_modes(
    sat: Satellite,
    state: State,
    kind: str,
    tf: float,
    env: Environment = _ENV_DE421,
    *,
    dt: float = _DT,
    on_missing: Literal["raise", "inhibit"] = "raise",
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Recorded (times, OBC leaf index) per backend."""
    # The timing fixtures use ideal telemetry unless they supply a real filter.
    inputs = (
        OnboardInputs(wheel_momentum="ideal", on_missing=on_missing)
        if sat.adcs.estimator is not None
        else OnboardInputs(
            attitude="ideal",
            angular_rate="ideal",
            orbit="ideal",
            wheel_momentum="ideal",
            on_missing=on_missing,
        )
    )
    out = {}
    for backend in _BACKENDS:
        res = simulate(
            sat, env, DynamicsConfig(forces=[], torques=[]), state, _solver(kind, tf, dt),
            backend=backend, resultsformat=ResultsFormat(N=1, obc_mode=True),
            onboard_inputs=inputs,
        )
        s = res.satellites["sat_000"]
        out[backend] = (
            np.asarray(s.times_s).ravel(),
            np.asarray(s.obc_mode).ravel().astype(int),
        )
    return out


def _first_switch_times(
    sat: Satellite,
    state: State,
    kind: str,
    tf: float,
    target: int,
    env: Environment = _ENV_DE421,
    *,
    on_missing: Literal["raise", "inhibit"] = "raise",
) -> dict[str, float | None]:
    """First time the OBC leaf index equals ``target``, per backend (None = never)."""
    out = {}
    results = _obc_modes(sat, state, kind, tf, env, on_missing=on_missing)
    for backend, (times, modes) in results.items():
        hits = np.flatnonzero(modes == target)
        out[backend] = float(times[hits[0]]) if hits.size else None
    return out


def _assert_switch(times: dict, expected: float | None) -> None:
    for backend, t in times.items():
        if expected is None:
            assert t is None, f"{backend}: switched at {t}, expected never ({times})"
        else:
            assert t is not None and abs(t - expected) < 1e-9, (
                f"{backend}: switched at {t}, expected {expected} ({times})"
            )


def _fdir_sat(monitor, adcs: str, **kw) -> Satellite:
    obc = OBCSubsystem(
        state_machine=StateMachine(initial="a", modes=_modes(adcs, ("a", "safe")), transitions=[]),
        fdir=FDIR([monitor], safe_mode="safe"),
    )
    return _sat(obc, **kw)


# 30 deg about x from the identity goal: ACE = pi/6 = 0.524 rad.
_Q30 = (math.cos(math.radians(15.0)), math.sin(math.radians(15.0)), 0.0, 0.0)


@pytest.mark.parametrize("kind", _SOLVERS)
@pytest.mark.parametrize(
    "source", ("telecommand", "after", "combined", "completion", "auto", "mission", "hold", "ace")
)
@pytest.mark.parametrize(("deadline", "first_tick"), [(0.9, 3), (0.9004, 4)])
def test_decimal_condition_deadline(kind: str, source: str, deadline: float, first_tick: int):
    # Both machines start at rest. Without any bindings each changes mode on
    # its own clock. The 300 ms ticks bracket 900.4 ms at 900 and 1200 ms.
    triggers = {
        "telecommand": Telecommand("GO"),
        "after": After(deadline),
        "combined": After(deadline) & _TRUE,
        "completion": Completion(),
        "mission": MissionTimeAfter(deadline),
        "hold": HoldFor(_TRUE, deadline),
    }
    mode = Mode(
        "a",
        duration=deadline if source in ("auto", "completion") else None,
        auto_target="b" if source == "auto" else None,
    )
    machine = StateMachine(
        initial="a",
        modes=[mode, Mode("b")],
        transitions=[Transition("a", "b", triggers[source])] if source in triggers else [],
    )
    # The 30 degree pointing error exceeds 0.2 rad throughout.
    monitor = FDIR([ACEMonitor(0.2, duration=deadline)], safe_mode="b") if source == "ace" else None
    sat = _sat(OBCSubsystem(
        state_machine=machine, fdir=monitor,
        timeline=[(deadline, "GO")] if source == "telecommand" else [],
    ))
    sat.adcs.state_machine = ADCSStateMachine(
        initial="x",
        modes=[ADCSMode(name, goal=QuaternionGoal(np.array(_IDENTITY))) for name in ("x", "y")],
        timeline=[(deadline, "y")],
    )
    for backend in _BACKENDS:
        result = simulate(
            sat, _ENV_DE421, DynamicsConfig(forces=[], torques=[]), _state(q=_Q30),
            _solver(kind, 1.2, dt=0.3), backend=backend,
            onboard_inputs=OnboardInputs(attitude="ideal", angular_rate="ideal"),
            resultsformat=ResultsFormat(N=1, adcs_mode=True, obc_mode=True),
        ).satellites["sat_000"]
        expected = np.arange(5) >= first_tick
        np.testing.assert_array_equal(result.adcs_mode[:, 0], expected, err_msg=backend)
        np.testing.assert_array_equal(result.obc_mode[:, 0], expected, err_msg=backend)


@pytest.mark.parametrize("kind", _SOLVERS)
@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize("reenable", [False, True])
def test_immediate_transition_inherits_initial_hardware_settings(
    kind: str, backend: str, reenable: bool
) -> None:
    # The first sample sees x's disable unless y explicitly turns the sensor on.
    destination = (
        {"adcs": "point", "sensors": {"Magnetometer": True}} if reenable else {"adcs": "point"}
    )
    machine = StateMachine(
        initial="x",
        modes=[
            Mode("x", bindings={"adcs": "hold", "sensors": {"Magnetometer": False}}),
            Mode("y", bindings=destination),
        ],
        transitions=[Transition("x", "y", Telecommand("GO"))],
    )
    sat = _sat(OBCSubsystem(state_machine=machine, timeline=[(0.0, "GO")]))
    q = np.array(_IDENTITY)
    sat.adcs.sensors = [Magnetometer(np.zeros(3), q, q, 1.0, 1e-30 * np.eye(3), np.zeros(3))]
    result = simulate(
        sat, _ENV_NO_EPHEMERIS, DynamicsConfig(forces=[], torques=[]), _state(),
        _solver(kind, 2.0, dt=0.25), backend=backend,
        onboard_inputs=OnboardInputs(wheel_momentum="ideal"),
        resultsformat=ResultsFormat(N=1, obc_mode=True, adcs_mode=True, magnetometer_reading=True),
    ).satellites["sat_000"]

    assert len(result.times_s) == 9
    assert np.all(result.obc_mode[:, 0] == 1)
    assert np.all(result.adcs_mode[:, 0] == 1)
    if reenable:
        assert np.all(np.isfinite(result.magnetometer_reading))
    else:
        assert np.all(np.isnan(result.magnetometer_reading))


# Monitor cases: (monitor, OBC binding, initial state, expected switch to "safe").
#  * rate: |w| = 0.02 > 0.015 from the start, no control -> 0.0.
#  * wheel: max |h_i| / h_max = 0.45 / 0.5 = 0.9 (no control, h constant);
#    0.9 > 0.85 -> 0.0, 0.9 < 0.95 -> never.
#  * ace_spin: torque-free spin about principal axis x at 0.1 rad/s from the
#    goal attitude, so ACE(t) = 0.1 t > 0.23 first at the 2.5 s tick.
#  * ace_t0: 30 deg off a "point" goal, at rest: 0.524 > 0.2 at t = 0 -> 0.0.
#  * ace_t0_no_goal: the OBC binds "free" (no goal) while the ADCS starts in
#    "hold"; at t = 0 the OBC sees the goal the ADCS will track, none -> never.
_MONITOR_CASES = {
    "rate": (AngularRateMonitor(0.015), "free", dict(w=(0.02, 0.0, 0.0)), 0.0),
    "wheel_trips": (WheelSaturationMonitor(0.85), "free", dict(h=(0.1, 0.3, -0.45)), 0.0),
    "wheel_quiet": (WheelSaturationMonitor(0.95), "free", dict(h=(0.1, 0.3, -0.45)), None),
    "ace_spin": (ACEMonitor(0.23), "point", dict(w=(0.1, 0.0, 0.0)), 2.5),
    "ace_t0": (ACEMonitor(0.2), "point", dict(q=_Q30), 0.0),
    "ace_t0_no_goal": (ACEMonitor(0.2), "free", dict(q=_Q30), None),
}


@pytest.mark.parametrize("kind", _SOLVERS)
@pytest.mark.parametrize("case", sorted(_MONITOR_CASES))
def test_fdir_monitor_switch_times(case: str, kind: str):
    monitor, adcs, init, expected = _MONITOR_CASES[case]
    times = _first_switch_times(
        _fdir_sat(monitor, adcs),
        _state(**init),
        kind,
        4.0,
        target=1,
        on_missing="inhibit" if case == "ace_t0_no_goal" else "raise",
    )
    _assert_switch(times, expected)


# Gyro-only MEKF: no attitude measurement, so trace(P) never drops below
# trace(P0). At t = 0 the OBC sees P0: trace 6e-3 > 3e-3 trips at 0.0; trace
# 6e-4 stays below 3e-3.
_COVARIANCE_CASES = {"p0_1e-3": (1e-3, 0.0), "p0_1e-4": (1e-4, None)}


@pytest.mark.parametrize("kind", _SOLVERS)
@pytest.mark.parametrize("case", sorted(_COVARIANCE_CASES))
def test_covariance_monitor_switch_times(case: str, kind: str):
    p0, expected = _COVARIANCE_CASES[case]
    sat = _fdir_sat(CovarianceMonitor(3e-3), "hold", estimator=_mekf(p0))
    _assert_switch(_first_switch_times(sat, _state(), kind, 2.0, target=1), expected)


def _assert_t0_threshold(
    condition: Trigger | FDIRMonitor,
    state: State,
    expected: bool,
    *,
    estimator: AttitudeMEKF | None = None,
) -> None:
    # "point" tracks zero rate without a controller. Stop before integrating
    # these extreme initial states so only the OBC comparison is exercised.
    if isinstance(condition, FDIRMonitor):
        sat = _fdir_sat(condition, "point", estimator=estimator)
    else:
        machine = StateMachine(
            initial="a", modes=_modes("point", ("a", "b")),
            transitions=[Transition("a", "b", condition)],
        )
        sat = _sat(OBCSubsystem(state_machine=machine), estimator=estimator)
    # A missing covariance cannot trigger either side of a threshold.
    missing = estimator is None and isinstance(
        condition, (CovarianceAbove, CovarianceBelow, CovarianceMonitor)
    )
    times = _first_switch_times(
        sat, state, "rk4", 0.0, target=1, on_missing="inhibit" if missing else "raise"
    )
    _assert_switch(times, 0.0 if expected else None)


@pytest.mark.parametrize("check", [CovarianceAbove, CovarianceBelow, CovarianceMonitor])
@pytest.mark.parametrize(
    ("p0", "limit", "fires"),
    [
        # Each diagonal entry is finite, but their sum exceeds float64 range.
        pytest.param(3.1e307, 1.0, (CovarianceAbove, CovarianceMonitor), id="overflow"),
        pytest.param(1.0, 6.0, (), id="equality"),
        pytest.param(None, 1.0, (), id="no_estimator"),
    ],
)
def test_t0_covariance_threshold(check, p0, limit, fires):
    estimator = None if p0 is None else _mekf(p0)
    # This case intentionally overflows NumPy's trace with the JIT off.
    with np.errstate(over="ignore" if p0 == 3.1e307 else "raise"):
        _assert_t0_threshold(check(limit), _state(), check in fires, estimator=estimator)


@pytest.mark.parametrize(
    "check", [RateAbove, RateBelow, RateErrorAbove, RateErrorBelow, AngularRateMonitor]
)
@pytest.mark.parametrize(
    ("rate", "limit"),
    [(1e155, 1.0), (1e155, 2e154), (1e155, 1e155), (1e155, 1e160), (1e-200, 1e-201)],
)
def test_t0_rate_threshold(check, rate, limit):
    # For a positive single-axis spin both norms equal the component itself,
    # even if squaring it would overflow or underflow.
    expected = rate < limit if check in (RateBelow, RateErrorBelow) else rate > limit
    _assert_t0_threshold(check(limit), _state(w=(rate, 0.0, 0.0)), expected)


@pytest.mark.parametrize("kind", _SOLVERS)
def test_t0_covariance_condition_sees_the_full_augmented_covariance(kind: str):
    # External-torque augmentation: P0 = diag(1e-4 I6, 1e-6 I3), so the trace
    # at t = 0 is 6e-4 + 3e-6 = 6.03e-4 (the 6x6 block alone is 6e-4).
    trace_p0 = 6.03e-4
    estimator = AugmentedAttitudeMEKF(
        np.array(_IDENTITY),
        np.zeros(3),
        np.diag([1.0e-4] * 6 + [1.0e-6] * 3),
        1e-8 * np.eye(3),
        estimate_external_torque=True,
        external_torque_psd=1e-14,
    )
    band = CovarianceAbove(trace_p0 * (1 - 1e-9)) & CovarianceBelow(trace_p0 * (1 + 1e-9))
    obc = OBCSubsystem(
        state_machine=StateMachine(
            initial="a", modes=_modes("free", ("a", "b")), transitions=[Transition("a", "b", band)]
        )
    )
    times = _first_switch_times(_sat(obc, estimator=estimator), _state(), kind, 1.0, target=1)
    _assert_switch(times, 0.0)


@pytest.mark.parametrize("kind", _SOLVERS)
def test_one_obc_transition_per_tick_at_startup(kind: str):
    obc = OBCSubsystem(
        state_machine=StateMachine(
            initial="a",
            modes=_modes("free"),
            transitions=[Transition("a", "b", _TRUE), Transition("b", "safe", _TRUE)],
        )
    )
    # Both guards hold throughout. The second transition must wait for tick 1.
    results = _obc_modes(_sat(obc), _state(), kind, 2 * _DT)
    for backend, (times, modes) in results.items():
        np.testing.assert_array_equal(times, [0.0, _DT, 2 * _DT], err_msg=backend)
        np.testing.assert_array_equal(modes, [1, 2, 2], err_msg=backend)


@pytest.mark.parametrize("kind", _SOLVERS)
def test_estimator_valid_at_t0(kind: str):
    obc = OBCSubsystem(
        state_machine=StateMachine(
            initial="a", modes=_modes("hold", ("a", "b")),
            transitions=[Transition("a", "b", ~EstimatorValid())],
        )
    )
    times = _first_switch_times(_sat(obc, estimator=_mekf(1e-4)), _state(), kind, 1.0, target=1)
    _assert_switch(times, None)


# Rate error against a QuaternionGoal (reference rate zero) with no controller
# ("point"): |w - 0| = 0.02 for all t.
#  * gated: MissionTimeAfter(1.2) holds the switch until the 1.5 s tick.
#  * t0: ungated; at t = 0 the OBC sees the "point" goal -> 0.0.
_RATE_ERROR_CASES = {
    "above_0.01": (RateErrorAbove(0.01) & MissionTimeAfter(1.2), 1.5),
    "below_0.03": (RateErrorBelow(0.03) & MissionTimeAfter(1.2), 1.5),
    "above_0.03": (RateErrorAbove(0.03) & MissionTimeAfter(1.2), None),
    "below_0.01": (RateErrorBelow(0.01) & MissionTimeAfter(1.2), None),
    "t0_above_0.01": (RateErrorAbove(0.01), 0.0),
    "t0_below_0.03": (RateErrorBelow(0.03), 0.0),
}


@pytest.mark.parametrize("kind", _SOLVERS)
@pytest.mark.parametrize("case", sorted(_RATE_ERROR_CASES))
def test_rate_error_with_quaternion_goal(case: str, kind: str):
    trig, expected = _RATE_ERROR_CASES[case]
    obc = OBCSubsystem(
        state_machine=StateMachine(
            initial="a", modes=_modes("point"), transitions=[Transition("a", "b", trig)]
        )
    )
    times = _first_switch_times(_sat(obc), _state(w=(0.02, 0.0, 0.0)), kind, 3.0, target=1)
    _assert_switch(times, expected)


# HoldFor after a state entry at the 2.0 s tick, then b -> safe.
#  * After(3) counts from the entry: 5.0.
#  * HoldFor(always true, 3) is credited from the entry the same way: 5.0,
#    whichever kind of transition entered b (condition, After, telecommand).
#  * HoldFor(MissionTimeAfter(3.2), 1) is first true at the 3.5 s tick: 4.5.
_ENTRIES = {
    "condition": (MissionTimeAfter(2.0), None),
    "after": (After(2.0), None),
    "telecommand": (Telecommand("GO"), [(2.0, "GO")]),
}
_HOLD_AFTER_ENTRY_CASES = {
    "condition-after_3": ("condition", After(3.0), 5.0),
    "condition-holdfor_true_3": ("condition", HoldFor(_TRUE, 3.0), 5.0),
    "condition-holdfor_late_1": ("condition", HoldFor(MissionTimeAfter(3.2), 1.0), 4.5),
    "after-holdfor_true_3": ("after", HoldFor(_TRUE, 3.0), 5.0),
    "telecommand-holdfor_true_3": ("telecommand", HoldFor(_TRUE, 3.0), 5.0),
}


@pytest.mark.parametrize("kind", _SOLVERS)
@pytest.mark.parametrize("case", sorted(_HOLD_AFTER_ENTRY_CASES))
def test_holdfor_after_state_entry(case: str, kind: str):
    entry, trig, expected = _HOLD_AFTER_ENTRY_CASES[case]
    entry_trig, timeline = _ENTRIES[entry]
    obc = OBCSubsystem(
        state_machine=StateMachine(
            initial="a",
            modes=_modes("free"),
            transitions=[Transition("a", "b", entry_trig), Transition("b", "safe", trig)],
        ),
        timeline=timeline or [],
    )
    times = _first_switch_times(_sat(obc), _state(), kind, 7.0, target=2)
    _assert_switch(times, expected)


# A HoldFor on a parent mode's transition keeps running while the leaves switch
# (n.x <-> n.y every 1 s); one on a leaf's transition restarts at each entry.
#  * n.* -> safe, HoldFor(true, 2.2): timer from t = 0; the 2.0 s tick is a leaf
#    entry (no transition fires on an entry tick), so it fires at 2.5.
#  * n.* -> safe, HoldFor(true, 3): the 3.0 s tick is a leaf entry: 3.5.
#  * n.x -> safe, HoldFor(true, 1.5): n.x is only ever occupied for 1 s: never.
_PARENT_HOLD_CASES = {
    "parent_2.2": ("n.*", 2.2, 2.5),
    "parent_3": ("n.*", 3.0, 3.5),
    "leaf_1.5": ("n.x", 1.5, None),
}


@pytest.mark.parametrize("kind", _SOLVERS)
@pytest.mark.parametrize("case", sorted(_PARENT_HOLD_CASES))
def test_holdfor_across_submode_switches(case: str, kind: str):
    source, duration, expected = _PARENT_HOLD_CASES[case]
    modes = [
        Mode("n", initial_submode="x", submodes=_modes("free", ("x", "y"))),
        Mode("safe", bindings={"adcs": "free"}),
    ]
    obc = OBCSubsystem(
        state_machine=StateMachine(
            initial="n",
            modes=modes,
            transitions=[
                Transition("n.x", "n.y", After(1.0)),
                Transition("n.y", "n.x", After(1.0)),
                Transition(source, "safe", HoldFor(_TRUE, duration)),
            ],
        )
    )
    times = _first_switch_times(_sat(obc), _state(), kind, 5.0, target=2)
    _assert_switch(times, expected)


# x -HoldFor(true, 3)-> y -After(1)-> x, as sibling leaves of one parent and as
# top-level modes. Each entry of x restarts its hold: x at 0 -> y at 3 -> x at
# 4 -> y at 7 -> x at 8 -> y at 11 (run ends at 11.5).
_ALTERNATING_SWITCHES = [(3.0, 1), (4.0, 0), (7.0, 1), (8.0, 0), (11.0, 1)]


@pytest.mark.parametrize("kind", _SOLVERS)
@pytest.mark.parametrize("layout", ("siblings", "top_level"))
def test_leaf_holdfor_restarts_on_each_entry(layout: str, kind: str):
    if layout == "siblings":
        modes = [Mode("n", initial_submode="x", submodes=_modes("free", ("x", "y")))]
        x, y, initial = "n.x", "n.y", "n"
    else:
        modes = _modes("free", ("x", "y"))
        x, y, initial = "x", "y", "x"
    obc = OBCSubsystem(
        state_machine=StateMachine(
            initial=initial,
            modes=modes,
            transitions=[Transition(x, y, HoldFor(_TRUE, 3.0)), Transition(y, x, After(1.0))],
        )
    )
    for backend, (times, leaf) in _obc_modes(_sat(obc), _state(), kind, 11.5).items():
        switches = [(float(times[i]), int(leaf[i])) for i in range(1, len(leaf)) if leaf[i] != leaf[i - 1]]
        assert switches == _ALTERNATING_SWITCHES, f"{backend}: {switches}"


# No ephemeris in the Environment: all backends fall back to DE421 for the Sun.
# Identity attitude, spacecraft on the Earth-Sun line, boresight = Sun direction
# (inertial = body), so the Sun angle is 0 on the sunlit side; the far side is
# in umbra.
_NO_EPHEMERIS_CASES = {
    "sun_below_5": (SunAngleBelow(tuple(_SUN_DIR.tolist()), 5.0), 1.0, 0.0),
    "sun_above_5": (SunAngleAbove(tuple(_SUN_DIR.tolist()), 5.0), 1.0, None),
    "in_eclipse": (InEclipse(), -1.0, 0.0),
    "not_in_eclipse": (~InEclipse(), -1.0, None),
}


@pytest.mark.parametrize("kind", _SOLVERS)
@pytest.mark.parametrize("case", sorted(_NO_EPHEMERIS_CASES))
def test_sun_triggers_without_ephemeris(case: str, kind: str):
    trig, side, expected = _NO_EPHEMERIS_CASES[case]
    obc = OBCSubsystem(
        state_machine=StateMachine(
            initial="a", modes=_modes("free"), transitions=[Transition("a", "b", trig)]
        )
    )
    state = _state(r=side * 6_878_137.0 * _SUN_DIR)
    times = _first_switch_times(_sat(obc), state, kind, 1.0, target=1, env=_ENV_NO_EPHEMERIS)
    _assert_switch(times, expected)


@pytest.mark.parametrize("backend", _BACKENDS)
def test_recorded_obc_keeps_condition_transitions(backend: str):
    trig = HoldFor((RateBelow(0.5) & ~InEclipse()) | MissionTimeAfter(30.0), 2.0)
    obc = OBCSubsystem(
        state_machine=StateMachine(
            initial="a",
            modes=_modes("free"),
            transitions=[
                Transition("a", "b", trig, priority=3),
                Transition("b", "safe", After(4.0)),
                Transition("*", "safe", RateErrorAbove(0.2) | ~EstimatorValid()),
            ],
        ),
        fdir=FDIR([ACEMonitor(0.3, duration=2.0, modes=("b",))], safe_mode="safe"),
    )
    res = simulate(
        _sat(obc), _ENV_DE421, DynamicsConfig(forces=[], torques=[]), _state(),
        _solver("split", 1.0), backend=backend,
        onboard_inputs=OnboardInputs(
            attitude="ideal", angular_rate="ideal", orbit="ideal", wheel_momentum="ideal"
        ),
        resultsformat=ResultsFormat(N=1, obc_mode=True),
    )
    rebuilt = res.satellites["sat_000"].to_satellite().obc
    got = [(t.source, t.target, repr(t.trigger), t.priority) for t in rebuilt.state_machine.transitions]
    want = [(t.source, t.target, repr(t.trigger), t.priority) for t in obc.state_machine.transitions]
    assert got == want
    assert repr(rebuilt.fdir.monitors) == repr(obc.fdir.monitors)
