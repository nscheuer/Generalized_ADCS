"""Timed OBC transitions: one clock per After / Completion / Mode.duration.

The runtime is stepped by hand every 0.5 s from t = 0. The expected switch
times are worked out from the scenario, not taken from a run.
"""

from __future__ import annotations

import numpy as np
import pytest

from GenADCS.backends.python.hardware import (
    After,
    Completion,
    HoldFor,
    MissionTimeAfter,
    Mode,
    OBCStateMachine,
    OBCSubsystem,
    RateBelow,
    Telecommand,
    Transition,
)
from GenADCS.backends.python.hardware.OBC_subsystem.runtime import (
    init_obc_work,
    prepare_obc,
    step_obc,
)

_EPOCH_JD = 2_461_000.5
_DT = 0.5
# Always true / never true for the state below (at rest).
_TRUE = RateBelow(10.0)
_NEVER = MissionTimeAfter(1.0e9)


def _switches(sm: OBCStateMachine, tf: float, timeline=()) -> list[tuple[float, str]]:
    """(time, new leaf) for every change of the OBC leaf, ticks at 0, 0.5, ..., tf."""
    rt = prepare_obc(OBCSubsystem(state_machine=sm, timeline=list(timeline)))
    work = init_obc_work(rt)
    y = np.zeros(13)
    y[0] = 1.0
    y[7] = 6_878_137.0
    y[11] = 7_600.0
    out = []
    prev = rt.initial_state
    for k in range(int(round(tf / _DT)) + 1):
        t = k * _DT
        st, _, _ = step_obc(y, t, _EPOCH_JD, _DT, rt, work)
        if st != prev:
            out.append((t, rt.mode_names[st]))
            prev = st
    return out


def _toggling_parent(**parent_kw) -> list[Mode]:
    return [
        Mode("n", submodes=[Mode("x"), Mode("y")], initial_submode="x", **parent_kw),
        Mode("safe"),
    ]


_TOGGLE = [Transition("n.x", "n.y", After(1.0)), Transition("n.y", "n.x", After(1.0))]


@pytest.mark.parametrize("parent_first", (True, False))
def test_parent_after_runs_across_submode_switches(parent_first: bool) -> None:
    # The leaves toggle at 1, 2, 3; the parent clock started at 0 and no leaf
    # switch is due at 3.5.
    parent = [Transition("n", "safe", After(3.5))]
    transitions = parent + _TOGGLE if parent_first else _TOGGLE + parent
    sm = OBCStateMachine(initial="n", modes=_toggling_parent(), transitions=transitions)
    assert _switches(sm, 6.0) == [(1.0, "n.y"), (2.0, "n.x"), (3.0, "n.y"), (3.5, "safe")]


def test_parent_after_is_not_restarted_by_a_telecommanded_submode_switch() -> None:
    sm = OBCStateMachine(
        initial="n",
        modes=_toggling_parent(),
        transitions=[
            Transition("n.x", "n.y", Telecommand("Y")),
            Transition("n.y", "n.x", Telecommand("X")),
            Transition("n", "safe", After(3.5)),
        ],
    )
    got = _switches(sm, 8.0, timeline=[(1.0, "Y"), (2.0, "X"), (3.0, "Y")])
    assert got == [(1.0, "n.y"), (2.0, "n.x"), (3.0, "n.y"), (3.5, "safe")]


def test_parent_after_restarts_when_the_parent_is_entered_again() -> None:
    # n at 0 -> safe at 2 -> n (n.x) at 3 -> safe at 5: the second stay also
    # lasts 2 s. The leaves toggle every 1.5 s inside n (1.5, 4.5).
    sm = OBCStateMachine(
        initial="n",
        modes=_toggling_parent(),
        transitions=[
            Transition("n.x", "n.y", After(1.5)),
            Transition("n.y", "n.x", After(1.5)),
            Transition("n", "safe", After(2.0)),
            Transition("safe", "n", After(1.0)),
        ],
    )
    assert _switches(sm, 5.0) == [
        (1.5, "n.y"), (2.0, "safe"), (3.0, "n.x"), (4.5, "n.y"), (5.0, "safe"),
    ]


def test_two_after_transitions_on_one_mode_keep_their_own_clocks() -> None:
    modes = [Mode("a"), Mode("b"), Mode("c")]
    # Both plain: the shorter one fires.
    sm = OBCStateMachine(
        initial="a", modes=modes,
        transitions=[Transition("a", "b", After(2.0)), Transition("a", "c", After(5.0))],
    )
    assert _switches(sm, 7.0) == [(2.0, "b")]
    # The shorter one is blocked by a guard: the longer one still fires at 5.
    sm = OBCStateMachine(
        initial="a", modes=modes,
        transitions=[Transition("a", "b", After(2.0) & _NEVER), Transition("a", "c", After(5.0))],
    )
    assert _switches(sm, 7.0) == [(5.0, "c")]
    # After(2) and a condition first true at the 3.5 s tick: 3.5, before After(5).
    sm = OBCStateMachine(
        initial="a", modes=modes,
        transitions=[
            Transition("a", "c", After(5.0)),
            Transition("a", "b", After(2.0) & MissionTimeAfter(3.2)),
        ],
    )
    assert _switches(sm, 7.0) == [(3.5, "b")]


def test_timed_transitions_due_together_follow_priority_then_declaration() -> None:
    modes = [Mode("a"), Mode("b"), Mode("c")]
    for transitions, expected in (
        ([Transition("a", "b", After(2.0), priority=5), Transition("a", "c", After(2.0))], "b"),
        ([Transition("a", "b", After(2.0)), Transition("a", "c", After(2.0), priority=5)], "c"),
        ([Transition("a", "b", After(2.0)), Transition("a", "c", After(2.0))], "b"),
    ):
        sm = OBCStateMachine(initial="a", modes=modes, transitions=transitions)
        assert _switches(sm, 4.0) == [(2.0, expected)]


def test_after_completion_and_mode_duration_do_not_share_a_slot() -> None:
    # After(2) -> c and Completion (duration 3) -> b: c at 2.
    sm = OBCStateMachine(
        initial="a",
        modes=[Mode("a", duration=3.0), Mode("b"), Mode("c")],
        transitions=[Transition("a", "c", After(2.0)), Transition("a", "b", Completion())],
    )
    assert _switches(sm, 6.0) == [(2.0, "c")]
    # duration 3 with auto_target b, and After(5) -> c: b at 3.
    sm = OBCStateMachine(
        initial="a",
        modes=[Mode("a", duration=3.0, auto_target="b"), Mode("b"), Mode("c")],
        transitions=[Transition("a", "c", After(5.0))],
    )
    assert _switches(sm, 6.0) == [(3.0, "b")]
    # A Completion on a mode replaces that mode's auto_target (same clock).
    sm = OBCStateMachine(
        initial="a",
        modes=[Mode("a", duration=3.0, auto_target="b"), Mode("b"), Mode("c")],
        transitions=[Transition("a", "c", Completion())],
    )
    assert _switches(sm, 6.0) == [(3.0, "c")]


def test_parent_duration_with_auto_target() -> None:
    # Leaves toggle at 1, 2, 3. At 4.0 the parent's duration and a leaf's
    # After(1) are both due: the parent's clock started first, so it fires.
    sm = OBCStateMachine(
        initial="n",
        modes=_toggling_parent(duration=4.0, auto_target="safe"),
        transitions=_TOGGLE,
    )
    assert _switches(sm, 6.0) == [(1.0, "n.y"), (2.0, "n.x"), (3.0, "n.y"), (4.0, "safe")]


def test_completion_from_a_parent_uses_the_parent_duration() -> None:
    sm = OBCStateMachine(
        initial="n",
        modes=_toggling_parent(duration=4.0),
        transitions=_TOGGLE + [Transition("n", "safe", Completion())],
    )
    assert _switches(sm, 6.0) == [(1.0, "n.y"), (2.0, "n.x"), (3.0, "n.y"), (4.0, "safe")]


def test_leaf_after_restarts_on_each_entry() -> None:
    sm = OBCStateMachine(
        initial="a",
        modes=[Mode("a"), Mode("b")],
        transitions=[Transition("a", "b", After(2.0)), Transition("b", "a", After(1.0))],
    )
    assert _switches(sm, 8.0) == [(2.0, "b"), (3.0, "a"), (5.0, "b"), (6.0, "a"), (8.0, "b")]


def test_after_inside_a_parent_condition_uses_the_parent_clock() -> None:
    # Leaves toggle at 1 and 2; After(2.5) on the parent is first true at 2.5,
    # which is not an entry tick.
    sm = OBCStateMachine(
        initial="n",
        modes=_toggling_parent(),
        transitions=_TOGGLE + [Transition("n", "safe", After(2.5) & _TRUE)],
    )
    assert _switches(sm, 5.0) == [(1.0, "n.y"), (2.0, "n.x"), (2.5, "safe")]


def test_a_fired_transition_restarts_its_own_timers() -> None:
    # A parent-level After whose target is one of the parent's own leaves:
    # n.y at 0.5 (telecommand), back to n.x at 2.0, n.y at 2.5 (telecommand),
    # back to n.x 2 s after the last firing, at 4.0.
    sm = OBCStateMachine(
        initial="n",
        modes=_toggling_parent(),
        transitions=[
            Transition("n.x", "n.y", Telecommand("Y")),
            Transition("n", "n.x", After(2.0)),
        ],
    )
    got = _switches(sm, 5.5, timeline=[(0.5, "Y"), (2.5, "Y")])
    assert got == [(0.5, "n.y"), (2.0, "n.x"), (2.5, "n.y"), (4.0, "n.x")]
    # The same with HoldFor(always true, 2) and with After(2) in a condition.
    for trig in (HoldFor(_TRUE, 2.0), After(2.0) & _TRUE):
        sm = OBCStateMachine(
            initial="n",
            modes=_toggling_parent(),
            transitions=[
                Transition("n.x", "n.y", Telecommand("Y")),
                Transition("n", "n.x", trig),
            ],
        )
        got = _switches(sm, 5.5, timeline=[(0.5, "Y"), (2.5, "Y")])
        assert got == [(0.5, "n.y"), (2.0, "n.x"), (2.5, "n.y"), (4.0, "n.x")], trig


def test_completion_without_a_duration_names_the_mode() -> None:
    modes = [Mode("n", submodes=[Mode("x", duration=1.0), Mode("y")]), Mode("safe")]
    for source, leaf in (("n", "n.y"), ("n.*", "n.y"), ("safe", "safe")):
        sm = OBCStateMachine(
            initial="n", modes=modes, transitions=[Transition(source, "safe", Completion())]
        )
        with pytest.raises(ValueError) as err:
            prepare_obc(OBCSubsystem(state_machine=sm))
        msg = str(err.value)
        assert f"mode {leaf!r}" in msg and "has no duration" in msg
        assert "After(seconds)" in msg
        if leaf != source:
            assert f"source {source!r}" in msg
