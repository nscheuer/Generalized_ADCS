"""GoalList builds the native ADCSMode / ADCSStateMachine of each backend."""

from importlib import import_module
from typing import Any

import numpy as np
import pytest

JD0 = 2461041.5  # 2026-01-01 00:00 UTC
SECOND_DAY = 1.0 / 86400.0


def _hardware(name: str) -> Any:
    return import_module(f"GenADCS.backends.{name}.hardware")


def _goals(name: str) -> Any:
    return import_module(f"GenADCS.backends.{name}.hardware.ADCS_subsystem.goals")


def test_goal_list_is_exported(subsystem_backend_name: str, subsystem_backend: Any) -> None:
    hw = _hardware(subsystem_backend_name)
    assert "GoalList" in hw.__all__
    from_module = import_module(
        f"GenADCS.backends.{subsystem_backend_name}.hardware.ADCS_subsystem.goal_list"
    ).GoalList
    assert hw.GoalList is from_module
    assert from_module._ADCSStateMachine is subsystem_backend.ADCSStateMachine
    assert from_module._ADCSMode is subsystem_backend.ADCSMode


def test_goal_list_builds_native_state_machine(subsystem_backend_name: str) -> None:
    hw = _hardware(subsystem_backend_name)
    goals = _goals(subsystem_backend_name)
    qa, qb, qc = np.eye(4)[:3]
    a, b, c = (goals.QuaternionGoal(q) for q in (qa, qb, qc))
    controller = hw.NoController()
    gl = hw.GoalList(
        {JD0 - 5.0 * SECOND_DAY: a, JD0 + 2.0 * SECOND_DAY: b, JD0 + 2.5 * SECOND_DAY: c},
        time_units="julian_date",
    )

    sm = gl.adcs_state_machine(controller, JD0, mode_name="pointing")

    assert isinstance(sm, hw.ADCSStateMachine)
    assert sm.initial == "pointing"
    assert len(sm.modes) == 1
    mode = sm.modes[0]
    assert isinstance(mode, hw.ADCSMode)
    assert mode.name == "pointing"
    assert isinstance(mode.goal, goals.QuaternionGoal)
    np.testing.assert_array_equal(np.asarray(mode.goal.quaternion), qa)
    timeline = list(sm.timeline)
    assert [float(t) for t, _ in timeline] == [2.0, 2.5]
    for (_, goal), q in zip(timeline, (qb, qc)):
        assert isinstance(goal, goals.QuaternionGoal)
        np.testing.assert_array_equal(np.asarray(goal.quaternion), q)


def test_empty_goal_list_uses_native_no_goal(subsystem_backend_name: str) -> None:
    hw = _hardware(subsystem_backend_name)
    goals = _goals(subsystem_backend_name)
    gl = hw.GoalList()
    assert isinstance(gl.get_active_goal(0.0), goals.NoGoal)
    sm = gl.adcs_state_machine()
    assert isinstance(sm.modes[0].goal, goals.NoGoal)
    assert list(sm.timeline) == []


def test_native_state_machine_rejects_bad_mode_name(subsystem_backend_name: str) -> None:
    hw = _hardware(subsystem_backend_name)
    goals = _goals(subsystem_backend_name)
    with pytest.raises(ValueError):
        hw.GoalList({0.0: goals.NadirGoal()}).adcs_state_machine(mode_name="")


def test_centuries_use_backend_tt_to_utc(subsystem_backend_name: str) -> None:
    # 0.2.2 centuries are TT. 0 cy = 2000-01-01 12:00 TT, and
    # TT - UTC = 32.184 s + 32 leap seconds = 64.184 s then; 0.25 cy is in
    # 2025, where TT - UTC = 32.184 s + 37 s = 69.184 s.
    hw = _hardware(subsystem_backend_name)
    goals = _goals(subsystem_backend_name)
    time_module = import_module(f"GenADCS.backends.{subsystem_backend_name}.helpers.math.time")
    assert hw.GoalList._tt_jd_to_utc_jd is time_module.tt_jd_to_utc_jd
    gl = hw.GoalList({0.0: goals.NadirGoal(), 0.25: goals.NadirGoal()}, time_units="centuries")
    assert gl.times[0] == pytest.approx(-64.184, abs=1e-9)
    assert gl.times[1] == pytest.approx(0.25 * 36525.0 * 86400.0 - 69.184, abs=1e-6)
    with pytest.raises(ValueError):
        hw.GoalList({-0.3: goals.NadirGoal()}, time_units="centuries")
