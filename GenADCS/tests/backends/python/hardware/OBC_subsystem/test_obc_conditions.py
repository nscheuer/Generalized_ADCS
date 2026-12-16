"""Fast unit tests for extended OBC state-machine conditions and FDIR monitors."""

from __future__ import annotations

import math

import numpy as np
import pytest

from GenADCS.backends.python.hardware import (
    ACEMonitor,
    After,
    AltitudeAbove,
    AltitudeBelow,
    And,
    CovarianceMonitor,
    EstimatorValid,
    FDIR,
    FDIRTriggered,
    GroundStationElevationAbove,
    HoldFor,
    MissionTimeAfter,
    Mode,
    Not,
    OBCStateMachine,
    OBCSubsystem,
    Or,
    RateBelow,
    RateErrorAbove,
    RateErrorBelow,
    ReactionWheel,
    SunAngleAbove,
    SunAngleBelow,
    Telecommand,
    Transition,
    WheelSaturationAbove,
    WheelSaturationBelow,
    WheelSaturationMonitor,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.goals import CoordinateGoal
from GenADCS.backends.python.hardware.OBC_subsystem.runtime import (
    OBCRuntime,
    _step_obc_core,
    init_obc_work,
    prepare_obc,
    step_obc,
)
from GenADCS.backends.python.hardware.OBC_subsystem.state_machine import Trigger
from GenADCS.backends.python.helpers.math.frames.conversions import ecef_to_gcrf_matrix

_EPOCH_JD = 2_461_000.5
_R_EARTH_M = 6_378_137.0


def _make_state(
    q: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0),
    rates: tuple[float, float, float] = (0.0, 0.0, 0.0),
    pos: tuple[float, float, float] = (_R_EARTH_M + 500_000.0, 0.0, 0.0),
    vel: tuple[float, float, float] = (0.0, 7_612.6, 0.0),
    wheels: tuple[float, ...] = (),
) -> np.ndarray:
    y = np.zeros(13 + len(wheels), dtype=np.float64)
    y[0:4] = q
    y[4:7] = rates
    y[7:10] = pos
    y[10:13] = vel
    if wheels:
        y[13:] = wheels
    return y


def test_nested_conditions_keep_parent_and_leaf_clocks_distinct() -> None:
    from GenADCS.backends.python.hardware.OBC_subsystem import runtime

    parent_condition = And((After(2.0), HoldFor(RateBelow(0.05), 3.0)))
    machine = OBCStateMachine(
        initial="n",
        modes=[Mode("n", submodes=[Mode("x"), Mode("y")]), Mode("safe")],
        transitions=[
            Transition("n.*", "safe", parent_condition),
            Transition("n.x", "safe", HoldFor(After(4.0), 5.0)),
        ],
    )
    rt = prepare_obc(OBCSubsystem(state_machine=machine))
    np.testing.assert_array_equal(rt.cond_op_kind, [
        runtime._COND_AFTER, runtime._COND_RATE_BELOW, runtime._COND_HOLD_FOR, runtime._COND_AND,
        runtime._COND_AFTER, runtime._COND_HOLD_FOR,
    ])
    np.testing.assert_array_equal(rt.cond_op_param, [2.0, 0.05, 3.0, 0.0, 4.0, 5.0])
    np.testing.assert_array_equal(rt.cond_op_fov_idx, [0, -1, 0, -1, 1, 1])
    expected_sources = [[True, True, False], [True, False, False]]
    np.testing.assert_array_equal(rt.hold_src_mask, expected_sources)
    np.testing.assert_array_equal(rt.after_src_mask, expected_sources)


def test_validation_errors() -> None:
    with pytest.raises(TypeError):
        HoldFor(Telecommand("GO"), 1.0)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        HoldFor(RateBelow(0.1), 0.0)
    with pytest.raises(ValueError):
        MissionTimeAfter(-1.0)
    with pytest.raises(ValueError):
        GroundStationElevationAbove(95.0, 0.0)
    with pytest.raises(ValueError):
        GroundStationElevationAbove(0.0, 0.0, min_el_deg=90.0)
    with pytest.raises(ValueError):
        SunAngleBelow((0.0, 0.0, 0.0), 10.0)
    with pytest.raises(ValueError):
        SunAngleAbove((0.0, 0.0, 1.0), 181.0)
    with pytest.raises(ValueError):
        AltitudeBelow(-10.0)
    with pytest.raises(ValueError):
        WheelSaturationAbove(-0.1)
    with pytest.raises(ValueError):
        RateErrorBelow(math.nan)
    with pytest.raises(ValueError):
        WheelSaturationMonitor(0.0)
    with pytest.raises(ValueError):
        ACEMonitor(-0.5)
    with pytest.raises(ValueError):
        CovarianceMonitor(math.inf)


def test_condition_stack_limit() -> None:
    def prepare(condition: Trigger) -> OBCRuntime:
        sm = OBCStateMachine(
            initial="start",
            modes=[Mode("start"), Mode("done")],
            transitions=[Transition("start", "done", condition)],
        )
        return prepare_obc(OBCSubsystem(state_machine=sm))

    low = RateBelow(1.0)
    # Alternate operators to avoid flattening. Not and HoldFor reuse After's slot.
    nested: Trigger = Not(HoldFor(After(1.0), 1.0))
    for i in range(1, 32):
        nested = And((low, nested)) if i % 2 else Or((low, nested))
    assert prepare(nested).enabled
    with pytest.raises(ValueError, match="32 simultaneous operands"):
        prepare(Or((low, nested)))
    assert prepare(Or((low,) * 80)).enabled


def test_hold_for_resets_on_dip_and_fires_after_duration() -> None:
    obc = OBCSubsystem(
        state_machine=OBCStateMachine(
            initial="detumble",
            modes=[Mode("detumble"), Mode("nominal")],
            transitions=[
                Transition("detumble", "nominal", HoldFor(RateBelow(0.05), 5.0)),
            ],
        )
    )
    rt = prepare_obc(obc)
    work = init_obc_work(rt)

    low_rate = _make_state(rates=(0.01, 0.0, 0.0))
    high_rate = _make_state(rates=(0.10, 0.0, 0.0))

    # True at t=0 -> t=4 (not enough)
    st, _, _ = step_obc(low_rate, 0.0, _EPOCH_JD, 1.0, rt, work)
    assert rt.mode_names[st] == "detumble"
    st, _, _ = step_obc(low_rate, 4.0, _EPOCH_JD, 1.0, rt, work)
    assert rt.mode_names[st] == "detumble"

    # Dip false at t=4.5 -> resets timer
    st, _, _ = step_obc(high_rate, 4.5, _EPOCH_JD, 0.5, rt, work)
    assert rt.mode_names[st] == "detumble"

    # True again at t=5.0 -> t=9.0 (4s elapsed < 5s)
    st, _, _ = step_obc(low_rate, 5.0, _EPOCH_JD, 0.5, rt, work)
    assert rt.mode_names[st] == "detumble"
    st, _, _ = step_obc(low_rate, 9.0, _EPOCH_JD, 0.5, rt, work)
    assert rt.mode_names[st] == "detumble"

    # Reaches 5s continuous at t=10.0 -> fires
    st, _, _ = step_obc(low_rate, 10.0, _EPOCH_JD, 0.5, rt, work)
    assert rt.mode_names[st] == "nominal"


def test_hold_for_starts_timer_at_entry_tick() -> None:
    obc = OBCSubsystem(
        state_machine=OBCStateMachine(
            initial="init",
            modes=[Mode("init"), Mode("detumble"), Mode("nominal")],
            transitions=[
                Transition("init", "detumble", Telecommand("GO")),
                Transition("detumble", "nominal", HoldFor(RateBelow(0.05), 5.0)),
            ],
            timeline=[(0.0, "GO")],
        )
    )
    rt = prepare_obc(obc)
    work = init_obc_work(rt)

    low_rate = _make_state(rates=(0.01, 0.0, 0.0))

    # The telecommand enters detumble at t=0, so the HoldFor timer must start
    # on the entry tick and nominal must fire at exactly t=5.0.
    st, _, _ = step_obc(low_rate, 0.0, _EPOCH_JD, 0.5, rt, work)
    assert rt.mode_names[st] == "detumble"
    st, _, _ = step_obc(low_rate, 4.5, _EPOCH_JD, 0.5, rt, work)
    assert rt.mode_names[st] == "detumble"
    st, _, _ = step_obc(low_rate, 5.0, _EPOCH_JD, 0.5, rt, work)
    assert rt.mode_names[st] == "nominal"


def test_hold_for_survives_submode_switch() -> None:
    obc = OBCSubsystem(
        state_machine=OBCStateMachine(
            initial="nominal.sun",
            modes=[
                Mode("nominal", submodes=[Mode("sun"), Mode("downlink")]),
                Mode("safe"),
            ],
            transitions=[
                Transition("nominal.sun", "nominal.downlink", Telecommand("SWITCH")),
                Transition("nominal.*", "safe", HoldFor(RateBelow(0.05), 5.0)),
            ],
            timeline=[(2.0, "SWITCH")],
        )
    )
    rt = prepare_obc(obc)
    work = init_obc_work(rt)

    low_rate = _make_state(rates=(0.01, 0.0, 0.0))

    # The timer starts at t=0 in nominal.sun, survives the submode switch at
    # t=2.0 (same parent mode), and safe fires at exactly t=5.0.
    st, _, _ = step_obc(low_rate, 0.0, _EPOCH_JD, 0.5, rt, work)
    assert rt.mode_names[st] == "nominal.sun"
    st, _, _ = step_obc(low_rate, 2.0, _EPOCH_JD, 0.5, rt, work)
    assert rt.mode_names[st] == "nominal.downlink"
    st, _, _ = step_obc(low_rate, 4.0, _EPOCH_JD, 0.5, rt, work)
    assert rt.mode_names[st] == "nominal.downlink"
    st, _, _ = step_obc(low_rate, 5.0, _EPOCH_JD, 0.5, rt, work)
    assert rt.mode_names[st] == "safe"


def test_hold_for_after_condition_entry_counts_from_the_entry() -> None:
    # A condition transition enters "hold" at t=2.0; the HoldFor in "hold" is
    # credited from that tick, as After(3) would be, so "done" fires at 5.0.
    obc = OBCSubsystem(
        state_machine=OBCStateMachine(
            initial="wait",
            modes=[Mode("wait"), Mode("hold"), Mode("done")],
            transitions=[
                Transition("wait", "hold", MissionTimeAfter(2.0)),
                Transition("hold", "done", HoldFor(RateBelow(0.05), 3.0)),
            ],
        )
    )
    rt = prepare_obc(obc)
    work = init_obc_work(rt)
    low_rate = _make_state(rates=(0.01, 0.0, 0.0))
    names = {}
    for i in range(13):
        t = 0.5 * i
        st, _, _ = step_obc(low_rate, t, _EPOCH_JD, 0.5, rt, work)
        names[t] = rt.mode_names[st]
    assert names[1.5] == "wait" and names[2.0] == "hold"
    assert names[4.5] == "hold" and names[5.0] == "done"


def test_leaf_hold_for_restarts_when_its_leaf_is_reentered() -> None:
    # n.x -HoldFor(true, 3)-> n.y -After(1)-> n.x: every entry of n.x restarts
    # its own timer, so the leaves switch at 3, 4, 7, 8, 11.
    obc = OBCSubsystem(
        state_machine=OBCStateMachine(
            initial="n",
            modes=[Mode("n", submodes=[Mode("x"), Mode("y")], initial_submode="x")],
            transitions=[
                Transition("n.x", "n.y", HoldFor(RateBelow(0.05), 3.0)),
                Transition("n.y", "n.x", After(1.0)),
            ],
        )
    )
    rt = prepare_obc(obc)
    work = init_obc_work(rt)
    low_rate = _make_state(rates=(0.01, 0.0, 0.0))
    switches = []
    prev = None
    for i in range(24):
        t = 0.5 * i
        st, _, _ = step_obc(low_rate, t, _EPOCH_JD, 0.5, rt, work)
        if prev is not None and st != prev:
            switches.append((t, rt.mode_names[st]))
        prev = st
    assert switches == [
        (3.0, "n.y"), (4.0, "n.x"), (7.0, "n.y"), (8.0, "n.x"), (11.0, "n.y"),
    ]


def test_mission_time_after() -> None:
    obc = OBCSubsystem(
        state_machine=OBCStateMachine(
            initial="boot",
            modes=[Mode("boot"), Mode("ops")],
            transitions=[Transition("boot", "ops", MissionTimeAfter(12.0))],
        )
    )
    rt = prepare_obc(obc)
    work = init_obc_work(rt)
    y = _make_state()

    st, _, _ = step_obc(y, 11.5, _EPOCH_JD, 0.5, rt, work)
    assert rt.mode_names[st] == "boot"
    st, _, _ = step_obc(y, 12.0, _EPOCH_JD, 0.5, rt, work)
    assert rt.mode_names[st] == "ops"


def test_ground_station_elevation_above_and_invert() -> None:
    lat, lon = 0.0, 0.0
    gs_ecef = CoordinateGoal(lat, lon, 0.0).target_ecef_m
    rot = ecef_to_gcrf_matrix(_EPOCH_JD, _EPOCH_JD)
    gs_eci = rot @ gs_ecef
    gs_dir = gs_eci / np.linalg.norm(gs_eci)

    overhead_pos = tuple((_R_EARTH_M + 500_000.0) * gs_dir)
    opposite_pos = tuple(-(_R_EARTH_M + 500_000.0) * gs_dir)

    gs_cond = GroundStationElevationAbove(lat, lon, min_el_deg=10.0)
    obc = OBCSubsystem(
        state_machine=OBCStateMachine(
            initial="wait",
            modes=[Mode("wait"), Mode("pass")],
            transitions=[
                Transition("wait", "pass", gs_cond),
                Transition("pass", "wait", ~gs_cond),
            ],
        )
    )
    rt = prepare_obc(obc)
    work = init_obc_work(rt)

    # Below horizon -> stays in wait
    st, _, _ = step_obc(_make_state(pos=opposite_pos), 0.0, _EPOCH_JD, 1.0, rt, work)
    assert rt.mode_names[st] == "wait"

    # Overhead -> enters pass
    st, _, _ = step_obc(_make_state(pos=overhead_pos), 1.0, _EPOCH_JD, 1.0, rt, work)
    assert rt.mode_names[st] == "pass"

    # Back below horizon -> ~gs_cond returns to wait
    st, _, _ = step_obc(_make_state(pos=opposite_pos), 2.0, _EPOCH_JD, 1.0, rt, work)
    assert rt.mode_names[st] == "wait"


def test_sun_angle_below_and_above() -> None:
    obc = OBCSubsystem(
        state_machine=OBCStateMachine(
            initial="acquire",
            modes=[Mode("acquire"), Mode("sun_locked"), Mode("lost_sun")],
            transitions=[
                Transition("acquire", "sun_locked", SunAngleBelow((0.0, 0.0, 1.0), 15.0)),
                Transition("sun_locked", "lost_sun", SunAngleAbove((0.0, 0.0, 1.0), 45.0)),
            ],
        )
    )
    rt = prepare_obc(obc)
    work = init_obc_work(rt)

    # Sun along +Z in ECI, identity attitude -> body +Z aligns with Sun (0 deg < 15 deg)
    y_aligned = _make_state(q=(1.0, 0.0, 0.0, 0.0))
    st, _, _, _, _ = _step_obc_core(
        y_aligned, 0.0, _EPOCH_JD, 1.0, rt, work, sun_x=0.0, sun_y=0.0, sun_z=1.5e11
    )
    assert rt.mode_names[st] == "sun_locked"

    # Rotate 90 deg about X -> body +Z no longer points at +Z ECI (90 deg > 45 deg)
    s = math.sqrt(0.5)
    y_rot90 = _make_state(q=(s, s, 0.0, 0.0))
    st, _, _, _, _ = _step_obc_core(
        y_rot90, 1.0, _EPOCH_JD, 1.0, rt, work, sun_x=0.0, sun_y=0.0, sun_z=1.5e11
    )
    assert rt.mode_names[st] == "lost_sun"


def test_altitude_below_and_above() -> None:
    obc = OBCSubsystem(
        state_machine=OBCStateMachine(
            initial="cruise",
            modes=[Mode("cruise"), Mode("perigee"), Mode("apogee")],
            transitions=[
                Transition("cruise", "perigee", AltitudeBelow(400_000.0)),
                Transition("perigee", "apogee", AltitudeAbove(600_000.0)),
            ],
        )
    )
    rt = prepare_obc(obc)
    work = init_obc_work(rt)

    st, _, _ = step_obc(_make_state(pos=(_R_EARTH_M + 350_000.0, 0.0, 0.0)), 0.0, _EPOCH_JD, 1.0, rt, work)
    assert rt.mode_names[st] == "perigee"
    st, _, _ = step_obc(_make_state(pos=(_R_EARTH_M + 650_000.0, 0.0, 0.0)), 1.0, _EPOCH_JD, 1.0, rt, work)
    assert rt.mode_names[st] == "apogee"


def test_wheel_saturation_below_and_above() -> None:
    rws = [
        ReactionWheel((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), 1e-4, 0.01, 0.10),
        ReactionWheel((0.0, 0.0, 0.0), (0.0, 1.0, 0.0), 1e-4, 0.01, 0.10),
    ]
    obc = OBCSubsystem(
        state_machine=OBCStateMachine(
            initial="nominal",
            modes=[Mode("nominal"), Mode("desat")],
            transitions=[
                Transition("nominal", "desat", WheelSaturationAbove(0.8)),
                Transition("desat", "nominal", WheelSaturationBelow(0.3)),
            ],
        )
    )
    rt = prepare_obc(obc, reaction_wheels=rws)
    work = init_obc_work(rt)

    # Single wheel at 0.09 / 0.10 = 0.9 > 0.8 -> triggers desat
    st, _, _ = step_obc(_make_state(wheels=(0.09, 0.0)), 0.0, _EPOCH_JD, 1.0, rt, work)
    assert rt.mode_names[st] == "desat"

    # Both wheels at 0.02 / 0.10 = 0.2 < 0.3 -> returns to nominal
    st, _, _ = step_obc(_make_state(wheels=(0.02, -0.02)), 1.0, _EPOCH_JD, 1.0, rt, work)
    assert rt.mode_names[st] == "nominal"


def test_rate_error_and_estimator_valid() -> None:
    obc = OBCSubsystem(
        state_machine=OBCStateMachine(
            initial="slew",
            modes=[Mode("slew"), Mode("settled"), Mode("fallback")],
            transitions=[
                Transition(
                    "slew",
                    "settled",
                    RateErrorBelow(0.01) & EstimatorValid(),
                ),
                Transition(
                    "settled",
                    "fallback",
                    RateErrorAbove(0.05) | ~EstimatorValid(),
                ),
            ],
        )
    )
    rt = prepare_obc(obc)
    work = init_obc_work(rt)
    y = _make_state()

    # Estimator invalid -> stays in slew even with small rate error
    st, _, _, _, _ = _step_obc_core(
        y, 0.0, _EPOCH_JD, 1.0, rt, work, rate_err=0.001, est_valid=False
    )
    assert rt.mode_names[st] == "slew"

    # Estimator valid & rate_err < 0.01 -> transitions to settled
    st, _, _, _, _ = _step_obc_core(
        y, 1.0, _EPOCH_JD, 1.0, rt, work, rate_err=0.005, est_valid=True
    )
    assert rt.mode_names[st] == "settled"

    # Estimator becomes invalid -> ~EstimatorValid() triggers fallback
    st, _, _, _, _ = _step_obc_core(
        y, 2.0, _EPOCH_JD, 1.0, rt, work, rate_err=0.005, est_valid=False
    )
    assert rt.mode_names[st] == "fallback"


@pytest.mark.parametrize(
    ("kwargs", "wheels", "expected_target"),
    [
        ({}, (0.09, 0.0), "safe_mode"),
        ({"ace_rad": 0.2}, (), "safe_mode"),
        ({"cov_trace": 2.5}, (), "cov_safe"),
    ],
)
def test_new_fdir_monitors(
    kwargs: dict[str, float],
    wheels: tuple[float, ...],
    expected_target: str,
) -> None:
    rws = [
        ReactionWheel((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), 1e-4, 0.01, 0.10),
        ReactionWheel((0.0, 0.0, 0.0), (0.0, 1.0, 0.0), 1e-4, 0.01, 0.10),
    ]
    obc = OBCSubsystem(
        state_machine=OBCStateMachine(
            initial="nominal",
            modes=[Mode("nominal"), Mode("safe_mode"), Mode("cov_safe")],
            transitions=[
                Transition("nominal", "cov_safe", FDIRTriggered("covariance")),
            ],
        ),
        fdir=FDIR(
            monitors=[
                WheelSaturationMonitor(0.85),
                ACEMonitor(0.1),
                CovarianceMonitor(1.0),
            ],
            safe_mode="safe_mode",
        ),
    )
    rt = prepare_obc(obc, reaction_wheels=rws)
    work = init_obc_work(rt)
    y = _make_state(wheels=wheels)

    st, _, _, _, _ = _step_obc_core(y, 0.0, _EPOCH_JD, 1.0, rt, work, **kwargs)
    assert rt.mode_names[st] == expected_target


def test_ace_monitor_debounces_and_resets() -> None:
    obc = OBCSubsystem(
        state_machine=OBCStateMachine(
            initial="nominal",
            modes=[Mode("nominal"), Mode("safe_mode")],
            transitions=[Transition("nominal", "safe_mode", FDIRTriggered("ace"))],
        ),
        fdir=FDIR(monitors=[ACEMonitor(0.1, duration=5.0)], safe_mode="safe_mode"),
    )
    rt = prepare_obc(obc)
    work = init_obc_work(rt)
    y = _make_state()

    # First exceedance starts the debounce timer; 3 s later still below 5 s.
    st, _, _, _, _ = _step_obc_core(y, 0.0, _EPOCH_JD, 1.0, rt, work, ace_rad=0.2)
    assert rt.mode_names[st] == "nominal"
    st, _, _, _, _ = _step_obc_core(y, 3.0, _EPOCH_JD, 1.0, rt, work, ace_rad=0.2)
    assert rt.mode_names[st] == "nominal"
    # A dip below the limit resets the timer, so the 5 s window restarts at t=4.
    st, _, _, _, _ = _step_obc_core(y, 3.5, _EPOCH_JD, 1.0, rt, work, ace_rad=0.05)
    assert rt.mode_names[st] == "nominal"
    st, _, _, _, _ = _step_obc_core(y, 4.0, _EPOCH_JD, 1.0, rt, work, ace_rad=0.2)
    assert rt.mode_names[st] == "nominal"
    st, _, _, _, _ = _step_obc_core(y, 8.0, _EPOCH_JD, 1.0, rt, work, ace_rad=0.2)
    assert rt.mode_names[st] == "nominal"
    # 5 s of continuous exceedance (t=4 .. t=9) trips the monitor.
    st, _, _, _, _ = _step_obc_core(y, 9.0, _EPOCH_JD, 1.0, rt, work, ace_rad=0.2)
    assert rt.mode_names[st] == "safe_mode"


def test_ace_monitor_mode_scope() -> None:
    # Scoped to "point": inert while the satellite is slewing, active once pointing.
    obc = OBCSubsystem(
        state_machine=OBCStateMachine(
            initial="slew",
            modes=[Mode("slew"), Mode("point"), Mode("safe_mode")],
            transitions=[Transition("slew", "safe_mode", FDIRTriggered("ace"))],
        ),
        fdir=FDIR(
            monitors=[ACEMonitor(0.1, modes=("point",))], safe_mode="safe_mode"
        ),
    )
    rt = prepare_obc(obc)
    work = init_obc_work(rt)
    y = _make_state()
    st, _, _, _, _ = _step_obc_core(y, 0.0, _EPOCH_JD, 1.0, rt, work, ace_rad=0.2)
    assert rt.mode_names[st] == "slew"

    obc_point = OBCSubsystem(
        state_machine=OBCStateMachine(
            initial="point",
            modes=[Mode("slew"), Mode("point"), Mode("safe_mode")],
            transitions=[Transition("point", "safe_mode", FDIRTriggered("ace"))],
        ),
        fdir=FDIR(
            monitors=[ACEMonitor(0.1, modes=("point",))], safe_mode="safe_mode"
        ),
    )
    rt_point = prepare_obc(obc_point)
    work_point = init_obc_work(rt_point)
    st, _, _, _, _ = _step_obc_core(
        y, 0.0, _EPOCH_JD, 1.0, rt_point, work_point, ace_rad=0.2
    )
    assert rt_point.mode_names[st] == "safe_mode"

    # A parent-mode scope also covers its submodes.
    obc_parent = OBCSubsystem(
        state_machine=OBCStateMachine(
            initial="nominal.acquire",
            modes=[
                Mode("nominal", submodes=[Mode("acquire"), Mode("scan")]),
                Mode("safe_mode"),
            ],
            transitions=[
                Transition("nominal.*", "safe_mode", FDIRTriggered("ace")),
            ],
        ),
        fdir=FDIR(
            monitors=[ACEMonitor(0.1, modes=("nominal",))], safe_mode="safe_mode"
        ),
    )
    rt_parent = prepare_obc(obc_parent)
    work_parent = init_obc_work(rt_parent)
    st, _, _, _, _ = _step_obc_core(
        y, 0.0, _EPOCH_JD, 1.0, rt_parent, work_parent, ace_rad=0.2
    )
    assert rt_parent.mode_names[st] == "safe_mode"


def test_ace_monitor_validation() -> None:
    with pytest.raises(ValueError):
        ACEMonitor(0.1, duration=-1.0)
    with pytest.raises(ValueError):
        ACEMonitor(0.1, modes=())
    with pytest.raises(ValueError):
        ACEMonitor(0.1, modes=("point", ""))


def test_puml_export_includes_new_triggers() -> None:
    sm = OBCStateMachine(
        initial="a",
        modes=[Mode("a"), Mode("b")],
        transitions=[
            Transition(
                "a",
                "b",
                HoldFor(RateBelow(0.01), 5.0)
                & MissionTimeAfter(10.0)
                & GroundStationElevationAbove(0.0, 0.0)
                & SunAngleBelow((0.0, 0.0, 1.0), 15.0)
                & AltitudeAbove(300_000.0)
                & WheelSaturationBelow(0.8)
                & RateErrorBelow(0.02)
                & EstimatorValid(),
            )
        ],
    )
    puml = sm.to_puml()
    assert "hold(RateBelow(0.01), 5s)" in puml
    assert "t >= 10s" in puml
    assert "GSElev(0.00, 0.00, >= 5deg)" in puml
    assert "SunAngle(0, 0, 1) < 15deg" in puml
    assert "Alt > 300000m" in puml
    assert "WheelSat < 0.8" in puml
    assert "RateErrorBelow(0.02)" in puml
    assert "EstimatorValid" in puml
