"""GoalList time conversion, 0.2.2 rules and the Python ADCS timeline it uses.

Reference epochs are worked out by hand:

- ``JD0 = 2461041.5`` is 2026-01-01 00:00 UTC. 2000-01-01 00:00 UTC is
  JD 2451544.5, and the 26 years to 2026 hold 7 leap days (2000 to 2024), so
  ``2451544.5 + 26 * 365 + 7 = 2461041.5``.
- 0.2.2's J2000 centuries are on TT. TT - UTC = 32.184 s + (TAI - UTC), and
  TAI - UTC is 37 s since 2017-01-01 and 32 s through 2000-2005 (IERS leap
  second table), so TT - UTC is 69.184 s in 2022-2026 and 64.184 s at J2000.
- ``9496.5 / 36525`` centuries is JD 2461041.5 on TT, which is
  2025-12-31 23:58:50.816 UTC, i.e. ``JD0 - 69.184 s``.
- One second is ``1 / 86400`` day and ``1 / (86400 * 36525)`` century.
"""

from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pytest

from GenADCS.backends.python.hardware import ADCSStateMachine, GoalList, NoController
from GenADCS.backends.python.hardware.ADCS_subsystem.goals import NoGoal, QuaternionGoal
from GenADCS.backends.python.hardware.ADCS_subsystem.state_machine import (
    init_adcs_work,
    prepare_adcs_sm,
    step_adcs_sm,
)
from GenADCS.backends.shared.goal_list import GoalList as SharedGoalList

JD0 = 2461041.5
SECOND_DAY = 1.0 / 86400.0
SECOND_CENTURY = 1.0 / (86400.0 * 36525.0)
JD0_CENTURIES = 9496.5 / 36525.0  # JD0 on TT
TT_MINUS_UTC = 69.184  # seconds, 2017 onward
JD0_CENTURIES_UTC = JD0 - TT_MINUS_UTC * SECOND_DAY

A = QuaternionGoal([1.0, 0.0, 0.0, 0.0])
B = QuaternionGoal([0.0, 1.0, 0.0, 0.0])
C = QuaternionGoal([0.0, 0.0, 1.0, 0.0])


def _times(entries):
    return [t for t, _ in entries]


def _goals(entries):
    return [g for _, g in entries]


# ---------------- time keys ----------------


def test_julian_date_key_is_elapsed_seconds_from_start() -> None:
    gl = GoalList({JD0: A, JD0 + 30.0 * SECOND_DAY: B}, time_units="julian_date")
    entries = gl.timeline(JD0)
    # A Julian date double near 2.46e6 only resolves ~40 us; converting
    # 30 s back gives exactly the supplied date.
    assert _times(entries) == [0.0, 30.0]
    assert _goals(entries) == [A, B]


def test_datetime_key_is_absolute_utc() -> None:
    aware = datetime(2026, 1, 1, 0, 0, 30, tzinfo=timezone.utc)
    naive = datetime(2026, 1, 1, 0, 1, 0)
    gl = GoalList({JD0: A, aware: B, naive: C}, time_units="julian_date")
    assert _times(gl.timeline(JD0)) == [0.0, 30.0, 60.0]


def test_datetime_key_in_relative_schedule_needs_start() -> None:
    with pytest.raises(ValueError, match="start_julian_date"):
        GoalList({0.0: A, datetime(2026, 1, 1, tzinfo=timezone.utc): B})


def test_centuries_key_is_tt_like_022() -> None:
    gl = GoalList(
        {JD0_CENTURIES: A, JD0_CENTURIES + 30.0 * SECOND_CENTURY: B},
        time_units="centuries",
    )
    # JD0 on TT is 69.184 s before JD0 on UTC.
    assert _times(gl.timeline(JD0_CENTURIES_UTC)) == [0.0, 30.0]
    # Read against the UTC JD0, both keys are already past.
    assert gl.timeline(JD0) == [(0.0, B)]


def test_centuries_uses_leap_second_table() -> None:
    # J2000.0 itself (0 cy, 2000-01-01 12:00 TT) is 64.184 s before
    # 2000-01-01 12:00 UTC, while 0.22 cy is 69.184 s before 2022-01-01 00:00.
    gl = GoalList({0.0: A, 0.22: B}, time_units="centuries")
    seconds_per_century = 36525.0 * 86400.0
    assert gl.times[0] == pytest.approx(-64.184, abs=1e-9)
    assert gl.times[1] == pytest.approx(0.22 * seconds_per_century - 69.184, abs=1e-6)
    # Before 1972 there is no leap-second table.
    with pytest.raises(ValueError, match="1972"):
        GoalList({-0.3: A}, time_units="centuries")


def test_022_start_epoch_2022() -> None:
    # 0.2.2's switching test starts at 0.22 centuries:
    # 2451545 + 0.22 * 36525 = 2459580.5 = 2022-01-01 00:00 TT
    # = 2021-12-31 23:58:50.816 UTC.
    start = 2459580.5 - TT_MINUS_UTC * SECOND_DAY
    gl = GoalList({0.22: A, 0.22 + 30.0 * SECOND_CENTURY: B}, time_units="centuries")
    assert _times(gl.timeline(start)) == [0.0, 30.0]
    as_datetime = GoalList(
        {
            datetime(2021, 12, 31, 23, 58, 50, 816000): A,
            datetime(2021, 12, 31, 23, 59, 20, 816000): B,
        },
        time_units="centuries",
    )
    assert _times(as_datetime.timeline(start)) == [0.0, 30.0]


def test_seconds_after_start_julian_date() -> None:
    # Seconds count from start_julian_date (0.2.2 meaning), here 10 s before
    # the run start, so a 40 s key fires 30 s into the run.
    gl = GoalList({0.0: A, 40.0: B}, start_julian_date=JD0 - 10.0 * SECOND_DAY)
    assert _times(gl.timeline(JD0)) == [0.0, 30.0]
    # Without a run start the schedule's own start is used.
    assert _times(gl.timeline()) == [0.0, 40.0]


def test_seconds_without_start_are_run_relative() -> None:
    gl = GoalList({0.0: A, 2.0: B, 2.5: C})
    assert gl.relative
    assert gl.timeline() == [(0.0, A), (2.0, B), (2.5, C)]
    # The run start is not needed and does not move relative entries.
    assert gl.timeline(JD0) == [(0.0, A), (2.0, B), (2.5, C)]


def test_absolute_schedule_without_run_start_raises() -> None:
    gl = GoalList({JD0: A}, time_units="julian_date")
    with pytest.raises(ValueError, match="state.orbit.julian_date"):
        gl.timeline()


# ---------------- validation (0.2.2 rules) ----------------


def test_unsorted_input_is_sorted() -> None:
    gl = GoalList([(30.0, C), (10.0, A), (20.0, B)])
    assert gl.times == [10.0, 20.0, 30.0]
    assert gl.goals == [A, B, C]


def test_duplicate_times_raise() -> None:
    with pytest.raises(ValueError, match="strictly increasing"):
        GoalList([(10.0, A), (10.0, B)])
    # Same instant given two ways: 2026-01-01 00:00 UTC as a JD and a datetime.
    with pytest.raises(ValueError, match="strictly increasing"):
        GoalList([(JD0, A), (datetime(2026, 1, 1), B)], time_units="julian_date")


def test_bad_keys_goals_and_units_raise() -> None:
    with pytest.raises(ValueError, match="None goal"):
        GoalList({1.0: None})
    with pytest.raises(TypeError, match="float-like"):
        GoalList({"noon": A})
    with pytest.raises(TypeError, match="float-like"):
        GoalList([(object(), A)])
    with pytest.raises(ValueError, match="finite"):
        GoalList({float("nan"): A})
    with pytest.raises(ValueError, match="time_units"):
        GoalList({1.0: A}, time_units="minutes")
    with pytest.raises(ValueError, match="None"):
        GoalList().add_goal(1.0, None)


def test_relative_and_absolute_keys_do_not_mix() -> None:
    gl = GoalList({0.0: A})
    with pytest.raises(ValueError, match="absolute time"):
        gl.add_goal(JD0, B, time_units="julian_date")
    absolute = GoalList({JD0: A}, time_units="julian_date")
    with pytest.raises(ValueError, match="start_julian_date"):
        absolute.add_goal(5.0, B, time_units="seconds")


def test_add_goal_preserves_close_entries_and_replaces_matching_time() -> None:
    gl = GoalList({10.0: A})
    gl.add_goal(10.0004, B)
    gl.add_goal(9.9996, C)
    gl.add_goal(10.0, B)
    assert gl.times == [9.9996, 10.0, 10.0004]
    assert gl.goals == [C, B, B]
    assert len(gl) == 3


def test_lookup_and_timeline_keep_microseconds_and_anchored_seconds() -> None:
    gl = GoalList({0.0: A, 0.1: B}, start_julian_date=JD0)
    gl.add_goal(datetime(2026, 1, 1, microsecond=100001), C)
    assert gl.timeline() == [(0.0, A), (0.1, B), (0.100001, C)]
    assert gl.get_active_goal(0.1) is B
    assert gl.get_active_goal(0.100001) is C
    assert gl.get_active_goal(JD0 + 0.1 * SECOND_DAY, time_units="julian_date") is B


def test_julian_date_interval_recovers_tick_from_fractional_start() -> None:
    start = 2461041.523456
    at = start + 0.1 * SECOND_DAY
    later = np.nextafter(at, np.inf)
    gl = GoalList([(start, A), (at, B), (later, C)], time_units="julian_date")
    assert gl.timeline(start)[1] == (0.1, B)
    assert gl.timeline(start)[2][0] > 0.1
    assert gl.get_active_goal(at) is B


@pytest.mark.parametrize("elapsed", [0.1, 2.0])
def test_fractional_origin_matches_jd_lookup_insertion_and_seconds(elapsed) -> None:
    start = JD0 + 0.0005 * SECOND_DAY
    at = start + elapsed * SECOND_DAY
    earlier = np.nextafter(at, -np.inf)
    later = np.nextafter(at, np.inf)
    gl = GoalList({0.0: A, elapsed: B}, start_julian_date=start)
    assert gl.get_active_goal(earlier, time_units="julian_date") is A
    assert gl.get_active_goal(at, time_units="julian_date") is B
    gl.add_goal(at, C, time_units="julian_date")
    assert gl.timeline() == [(0.0, A), (elapsed, C)]

    gl = GoalList({start: A, at: B, later: C}, time_units="julian_date", start_julian_date=start)
    assert gl.get_active_goal(elapsed - 1e-6, time_units="seconds") is A
    assert gl.get_active_goal(elapsed, time_units="seconds") is B
    assert gl.get_active_goal(later) is C
    gl.add_goal(elapsed, C, time_units="seconds")
    assert len(gl) == 3
    assert gl.timeline()[1] == (elapsed, C)


def test_jd_keys_recompute_elapsed_seconds_for_a_different_run_start() -> None:
    start = JD0 + 0.0005 * SECOND_DAY
    at = start + 0.1 * SECOND_DAY
    gl = GoalList({start: A, at: B}, time_units="julian_date", start_julian_date=start)
    assert gl.timeline()[1] == (0.1, B)
    # The earlier origin is midnight. The exact elapsed interval is no
    # longer a whole millisecond, so keep the precision of the supplied JD.
    assert gl.timeline(JD0)[-1][0] == pytest.approx((at - JD0) * 86400, rel=0, abs=1e-7)
    assert gl.timeline()[1] == (0.1, B)


def test_next_representable_julian_date_is_a_later_switch() -> None:
    at = JD0 + 2.0 * SECOND_DAY
    later = np.nextafter(at, np.inf)
    gl = GoalList([(JD0, A), (at, B), (later, C)], time_units="julian_date")
    assert gl.timeline(JD0)[1] == (2.0, B)
    assert gl.timeline(JD0)[2][0] > 2.0
    assert gl.get_active_goal(at) is B
    assert gl.get_active_goal(later) is C


@pytest.mark.parametrize("anchor", [None, JD0])
def test_seconds_lookup_accepts_binary_roundoff_only(anchor) -> None:
    gl = GoalList({0.0: A, 0.9: B, 0.9004: C}, start_julian_date=anchor)
    assert gl.get_active_goal(3 * 0.3) is B
    assert gl.get_active_goal(0.9 - 1e-12) is A
    assert gl.timeline() == [(0.0, A), (0.9, B), (0.9004, C)]


def test_tt_switch_just_after_tick_stays_later() -> None:
    start = 2459580.5 - TT_MINUS_UTC * SECOND_DAY
    gl = GoalList({0.22: A, 0.22 + 2.0004 * SECOND_CENTURY: B}, time_units="centuries")
    assert gl.timeline(start)[1][0] == pytest.approx(2.0004, rel=0.0, abs=2e-7)
    assert gl.get_active_goal(0.22 + 2.0 * SECOND_CENTURY) is A


def test_get_active_goal_matches_022_table() -> None:
    gl = GoalList({10.0: A, 20.0: B})
    # max{i : t_i <= t}; before the first time, the first goal.
    table = [(-5.0, A), (0.0, A), (10.0, A), (19.999, A), (20.0, B), (1e6, B)]
    for t, goal in table:
        assert gl.get_active_goal(t) is goal, t
    absolute = GoalList({JD0_CENTURIES: A, JD0_CENTURIES + 30.0 * SECOND_CENTURY: B}, time_units="centuries")
    # B is due at JD0 - 69.184 s + 30 s = 2025-12-31 23:59:20.816 UTC.
    assert absolute.get_active_goal(JD0_CENTURIES_UTC + 29.0 * SECOND_DAY, time_units="julian_date") is A
    assert absolute.get_active_goal(JD0_CENTURIES_UTC + 31.0 * SECOND_DAY, time_units="julian_date") is B
    assert absolute.get_active_goal(datetime(2025, 12, 31, 23, 59, 20)) is A
    assert absolute.get_active_goal(datetime(2025, 12, 31, 23, 59, 21)) is B
    assert absolute.get_active_goal(JD0_CENTURIES + 31.0 * SECOND_CENTURY) is B


def test_empty_schedule_is_no_goal() -> None:
    gl = GoalList()
    assert len(gl) == 0
    assert isinstance(gl.get_active_goal(0.0), NoGoal)
    assert gl.timeline() == []
    sm = gl.adcs_state_machine()
    assert isinstance(sm.modes[0].goal, NoGoal)
    assert sm.timeline == []


# ---------------- before the run start ----------------


def test_latest_epoch_before_start_is_active_at_zero() -> None:
    gl = GoalList(
        {JD0 - 20.0 * SECOND_DAY: A, JD0 - 5.0 * SECOND_DAY: B, JD0 + 2.0 * SECOND_DAY: C},
        time_units="julian_date",
    )
    assert gl.timeline(JD0) == [(0.0, B), (2.0, C)]


def test_entry_exactly_at_start_is_active_at_zero() -> None:
    gl = GoalList({JD0 - 5.0 * SECOND_DAY: A, JD0: B, JD0 + 2.0 * SECOND_DAY: C}, time_units="julian_date")
    assert gl.timeline(JD0) == [(0.0, B), (2.0, C)]


def test_first_goal_covers_time_before_first_epoch() -> None:
    gl = GoalList({JD0 + 2.0 * SECOND_DAY: A, JD0 + 5.0 * SECOND_DAY: B}, time_units="julian_date")
    # 0.2.2 returns the first goal before its own time, so it is active from
    # 0 and its own entry at 2 s would repeat it.
    assert gl.timeline(JD0) == [(0.0, A), (5.0, B)]


# ---------------- ADCS state machine ----------------


def test_adcs_state_machine_matches_hand_written_machine() -> None:
    controller = NoController()
    gl = GoalList(
        {JD0 - 5.0 * SECOND_DAY: A, JD0 + 2.0 * SECOND_DAY: B, JD0 + 2.5 * SECOND_DAY: C},
        time_units="julian_date",
    )
    sm = gl.adcs_state_machine(controller, JD0, mode_name="pointing")
    assert isinstance(sm, ADCSStateMachine)
    assert sm.initial == "pointing"
    assert len(sm.modes) == 1
    mode = sm.modes[0]
    assert mode.name == "pointing" and mode.goal is A and mode.controller is controller
    assert sm.timeline == [(2.0, B), (2.5, C)]


def test_adcs_state_machine_passes_device_masks() -> None:
    sm = GoalList({0.0: A}).adcs_state_machine(sensors={"Gyroscope": False}, actuators={"*": True})
    assert sm.modes[0].sensors == {"Gyroscope": False}
    assert sm.modes[0].actuators == {"*": True}
    assert sm.initial == "goal_list"


def test_shared_class_needs_a_backend() -> None:
    gl = SharedGoalList({0.0: A})
    assert gl.timeline() == [(0.0, A)]
    with pytest.raises(TypeError, match="backend GoalList"):
        gl.adcs_state_machine()


def test_python_timeline_applies_goal_only_entries_in_order() -> None:
    """Numba ``step_adcs_sm`` on the machine GoalList builds.

    Hand rows: stepped at 0, 1, 2, 3 s with {2.0: B, 2.5: C} gives A, A, B, C
    (the 2.0 entry fires at exactly 2.0 because the test is ``>=``). Stepped
    every 2 s with {2.5: B, 3.5: C}, both are due at 4 s and apply in time
    order, so C wins and B is never active.
    """
    for schedule, times, expected in (
        ({0.0: A, 2.5: C, 2.0: B}, (0.0, 1.0, 2.0, 3.0), (A, A, B, C)),
        ({0.0: A, 2.5: B, 3.5: C}, (0.0, 2.0, 4.0), (A, A, C)),
    ):
        runtime = prepare_adcs_sm(GoalList(schedule).adcs_state_machine())
        work = init_adcs_work(runtime)
        for t, goal in zip(times, expected):
            mode, idx = step_adcs_sm(t, runtime, work, -1, -1)
            assert mode == 0
            # Quaternion goals fill the first four slots of the goal-table row.
            np.testing.assert_array_equal(runtime.goal_params[idx, :4], goal.quaternion)
