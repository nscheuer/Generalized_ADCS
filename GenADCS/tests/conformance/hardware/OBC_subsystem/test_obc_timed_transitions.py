"""Switch times of the timed OBC transitions through ``simulate``.

``After``, ``Completion`` and ``Mode.duration`` with ``auto_target`` each keep
their own clock. Every case runs in Python, C++ and Rust with the split,
coupled RK4 and coupled DOP853 solvers (default dt = 0.5 s, OBC every step). The
expected switch times are derived by hand from the rules below; none is taken
from a backend.

Rules:

* A clock starts when the mode its transition is declared on is entered. For a
  parent mode (source ``"n"`` or ``"n.*"``) that is the entry of the parent from
  outside: the clock keeps running while the submodes switch. A clock on a leaf
  restarts each time the leaf is entered.
* A timed transition fires on the first OBC tick at or after its deadline. When
  several are due on one tick, the highest priority fires; ties go to the
  earlier deadline, then to the clock that started first (the outer mode), then
  to declaration order, with ``Mode.auto_target`` last.
* A transition that fires restarts its own clock, also when its target lies
  inside its own source set.
* ``After`` inside a condition (``After(t) & other``) reads the same clock and
  fires with the condition transitions, which never fire on a tick the mode
  was entered.
"""

from __future__ import annotations

import pytest

from GenADCS import DynamicsConfig, OnboardInputs, ResultsFormat, simulate
from GenADCS.backends.python.hardware.OBC_subsystem import (
    After,
    Completion,
    HoldFor,
    MissionTimeAfter,
    Mode,
    OBCSubsystem,
    StateMachine,
    Telecommand,
    Transition,
)
from GenADCS.tests.conformance.hardware.OBC_subsystem.test_obc_condition_timing import (
    _BACKENDS,
    _ENV_DE421,
    _SOLVERS,
    _TRUE,
    _modes,
    _obc_modes,
    _sat,
    _solver,
    _state,
)

# Never true within a run.
_NEVER = MissionTimeAfter(1.0e9)

# Leaf indices: parent layout n.x = 0, n.y = 1, safe = 2; flat layout a = 0,
# b = 1, c = 2.
_X, _Y, _SAFE = 0, 1, 2
_A, _B, _C = 0, 1, 2


def _parent(**parent_kw) -> list[Mode]:
    return [
        Mode("n", initial_submode="x", submodes=_modes("free", ("x", "y")), **parent_kw),
        Mode("safe", bindings={"adcs": "free"}),
    ]


def _flat(**a_kw) -> list[Mode]:
    return [
        Mode("a", bindings={"adcs": "free"}, **a_kw),
        Mode("b", bindings={"adcs": "free"}),
        Mode("c", bindings={"adcs": "free"}),
    ]


def _toggle(period: float = 1.0) -> list[Transition]:
    return [Transition("n.x", "n.y", After(period)), Transition("n.y", "n.x", After(period))]


_TC_TOGGLE = [
    Transition("n.x", "n.y", Telecommand("Y")),
    Transition("n.y", "n.x", Telecommand("X")),
]

# The leaves toggle at 1, 2, 3 and the parent leaves for "safe" at 3.5 / 4.0.
_TOGGLE_THEN_SAFE_3_5 = [(1.0, _Y), (2.0, _X), (3.0, _Y), (3.5, _SAFE)]
_TOGGLE_THEN_SAFE_4_0 = [(1.0, _Y), (2.0, _X), (3.0, _Y), (4.0, _SAFE)]
# n.y at 0.5 and 2.5 by telecommand; the parent-level timer (2 s) sends the
# satellite back to n.x at 2.0 and then 2 s after that firing, at 4.0.
_BACK_TO_X = [(0.5, _Y), (2.0, _X), (2.5, _Y), (4.0, _X)]
_Y_TWICE = [(0.5, "Y"), (2.5, "Y")]

# name: (initial, modes, transitions, telecommand timeline, tf, expected switches)
_CASES = {
    # Parent-level After: the clock starts at 0 and runs across the toggles; no
    # leaf switch is due at 3.5. The declaration order does not matter.
    "parent_after-declared_last": (
        "n", _parent(), _toggle() + [Transition("n", "safe", After(3.5))], [], 5.0,
        _TOGGLE_THEN_SAFE_3_5,
    ),
    "parent_after-declared_first": (
        "n", _parent(), [Transition("n", "safe", After(3.5))] + _toggle(), [], 5.0,
        _TOGGLE_THEN_SAFE_3_5,
    ),
    "parent_after-wildcard_source": (
        "n", _parent(), _toggle() + [Transition("n.*", "safe", After(3.5))], [], 5.0,
        _TOGGLE_THEN_SAFE_3_5,
    ),
    # The same with the submodes switched by telecommand at 1, 2, 3.
    "parent_after-telecommand_toggles": (
        "n", _parent(), _TC_TOGGLE + [Transition("n", "safe", After(3.5))],
        [(1.0, "Y"), (2.0, "X"), (3.0, "Y")], 5.0, _TOGGLE_THEN_SAFE_3_5,
    ),
    # n at 0 -> safe at 2 -> n (n.x) at 3 -> safe at 5: the parent clock restarts
    # when the parent is entered again. The leaves toggle every 1.5 s inside n.
    "parent_after-parent_reentered": (
        "n", _parent(),
        _toggle(1.5) + [Transition("n", "safe", After(2.0)), Transition("safe", "n", After(1.0))],
        [], 5.5, [(1.5, _Y), (2.0, _SAFE), (3.0, _X), (4.5, _Y), (5.0, _SAFE)],
    ),
    # After inside a condition on the parent: first true at 2.5, not an entry tick.
    "parent_after-inside_condition": (
        "n", _parent(), _toggle() + [Transition("n", "safe", After(2.5) & _TRUE)], [], 4.0,
        [(1.0, _Y), (2.0, _X), (2.5, _SAFE)],
    ),
    # Two After transitions on one mode.
    "two_after-shorter_fires": (
        "a", _flat(), [Transition("a", "b", After(2.0)), Transition("a", "c", After(5.0))],
        [], 7.0, [(2.0, _B)],
    ),
    "two_after-shorter_guarded": (
        "a", _flat(),
        [Transition("a", "b", After(2.0) & _NEVER), Transition("a", "c", After(5.0))],
        [], 7.0, [(5.0, _C)],
    ),
    # After(2) and a condition first true at the 3.5 s tick.
    "two_after-condition_and_time": (
        "a", _flat(),
        [Transition("a", "c", After(5.0)), Transition("a", "b", After(2.0) & MissionTimeAfter(3.2))],
        [], 7.0, [(3.5, _B)],
    ),
    # Both due on the same tick: priority, then declaration order.
    "same_tick-priority_on_first": (
        "a", _flat(),
        [Transition("a", "b", After(2.0), priority=5), Transition("a", "c", After(2.0))],
        [], 4.0, [(2.0, _B)],
    ),
    "same_tick-priority_on_second": (
        "a", _flat(),
        [Transition("a", "b", After(2.0)), Transition("a", "c", After(2.0), priority=5)],
        [], 4.0, [(2.0, _C)],
    ),
    "same_tick-declaration_order": (
        "a", _flat(), [Transition("a", "b", After(2.0)), Transition("a", "c", After(2.0))],
        [], 4.0, [(2.0, _B)],
    ),
    # After, Completion and Mode.duration on one mode.
    "mixed-after_2_before_completion_3": (
        "a", _flat(duration=3.0),
        [Transition("a", "c", After(2.0)), Transition("a", "b", Completion())],
        [], 5.0, [(2.0, _C)],
    ),
    "mixed-auto_target_3_before_after_5": (
        "a", _flat(duration=3.0, auto_target="b"), [Transition("a", "c", After(5.0))],
        [], 7.0, [(3.0, _B)],
    ),
    "mixed-completion_replaces_auto_target": (
        "a", _flat(duration=3.0, auto_target="b"), [Transition("a", "c", Completion())],
        [], 5.0, [(3.0, _C)],
    ),
    # Parent duration. At 4.0 a leaf's After(1) is due too; the parent's clock
    # started first, so the parent leaves.
    "parent_duration-auto_target": (
        "n", _parent(duration=4.0, auto_target="safe"), _toggle(), [], 6.0,
        _TOGGLE_THEN_SAFE_4_0,
    ),
    "parent_duration-completion": (
        "n", _parent(duration=4.0), _toggle() + [Transition("n", "safe", Completion())],
        [], 6.0, _TOGGLE_THEN_SAFE_4_0,
    ),
    # Leaf-level After restarts on each entry of the leaf.
    "leaf_after-reentry": (
        "a", _flat(), [Transition("a", "b", After(2.0)), Transition("b", "a", After(1.0))],
        [], 8.5, [(2.0, _B), (3.0, _A), (5.0, _B), (6.0, _A), (8.0, _B)],
    ),
    # A fired transition restarts its own timers.
    "fired_restart-after": (
        "n", _parent(),
        [Transition("n.x", "n.y", Telecommand("Y")), Transition("n", "n.x", After(2.0))],
        _Y_TWICE, 5.5, _BACK_TO_X,
    ),
    "fired_restart-after_in_condition": (
        "n", _parent(),
        [Transition("n.x", "n.y", Telecommand("Y")), Transition("n", "n.x", After(2.0) & _TRUE)],
        _Y_TWICE, 5.5, _BACK_TO_X,
    ),
    "fired_restart-holdfor": (
        "n", _parent(),
        [Transition("n.x", "n.y", Telecommand("Y")), Transition("n", "n.x", HoldFor(_TRUE, 2.0))],
        _Y_TWICE, 5.5, _BACK_TO_X,
    ),
    # Source "*": one clock for the whole machine, so the telecommanded switch
    # a -> b at 1.0 does not restart it.
    "star_source-one_clock": (
        "a", _flat(),
        [Transition("a", "b", Telecommand("B")), Transition("*", "c", After(3.0))],
        [(1.0, "B")], 5.0, [(1.0, _B), (3.0, _C)],
    ),
}


@pytest.mark.parametrize("kind", _SOLVERS)
@pytest.mark.parametrize("case", sorted(_CASES))
def test_timed_transition_switch_times(case: str, kind: str):
    initial, modes, transitions, timeline, tf, expected = _CASES[case]
    obc = OBCSubsystem(
        state_machine=StateMachine(initial=initial, modes=modes, transitions=transitions),
        timeline=list(timeline),
    )
    for backend, (times, leaf) in _obc_modes(_sat(obc), _state(), kind, tf).items():
        switches = [
            (float(times[i]), int(leaf[i])) for i in range(1, len(leaf)) if leaf[i] != leaf[i - 1]
        ]
        assert int(leaf[0]) == 0, f"{backend}: starts in leaf {leaf[0]}"
        assert len(switches) == len(expected), f"{backend}: {switches}"
        for (t, s), (t_exp, s_exp) in zip(switches, expected):
            assert s == s_exp and abs(t - t_exp) < 1e-9, f"{backend}: {switches}"


@pytest.mark.parametrize("kind", _SOLVERS)
@pytest.mark.parametrize(
    ("leaf_duration", "priority", "winner"),
    [(0.6, 0, _SAFE), (0.5996, 0, _X), (0.6, 1, _X)],
)
def test_decimal_timed_tie(kind: str, leaf_duration: float, priority: int, winner: int):
    # Parent starts at 0, leaf y at 300 ms. The parent wins the 900 ms tie
    # unless the leaf has higher priority. A deadline at 899.6 ms wins outright.
    machine = StateMachine(
        initial="n", modes=_parent(),
        transitions=[
            Transition("n.x", "n.y", After(0.3)),
            Transition("n.y", "n.x", After(leaf_duration), priority=priority),
            Transition("n", "safe", After(0.9)),
        ],
    )
    sat = _sat(OBCSubsystem(state_machine=machine))
    for backend, (_, leaf) in _obc_modes(sat, _state(), kind, 1.2, dt=0.3).items():
        assert leaf.tolist() == [_X, _Y, _Y, winner, _SAFE], backend


# Completion needs a duration on the mode it is declared on (or, for a parent
# without one and for "n.*", on every matched leaf). n.x has one, n.y and safe
# do not.
_COMPLETION_ERRORS = {"parent": ("n", "n.y"), "wildcard": ("n.*", "n.y"), "leaf": ("safe", "safe")}


@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize("case", sorted(_COMPLETION_ERRORS))
def test_completion_without_a_duration_is_rejected(case: str, backend: str):
    source, leaf = _COMPLETION_ERRORS[case]
    modes = [
        Mode(
            "n",
            submodes=[
                Mode("x", duration=1.0, bindings={"adcs": "free"}),
                Mode("y", bindings={"adcs": "free"}),
            ],
        ),
        Mode("safe", bindings={"adcs": "free"}),
    ]
    obc = OBCSubsystem(
        state_machine=StateMachine(
            initial="n", modes=modes, transitions=[Transition(source, "safe", Completion())]
        )
    )
    with pytest.raises(Exception) as err:
        simulate(
            _sat(obc), _ENV_DE421, DynamicsConfig(forces=[], torques=[]), _state(),
            _solver("split", 1.0), backend=backend,
            onboard_inputs=OnboardInputs(wheel_momentum="ideal"),
            resultsformat=ResultsFormat(N=1, obc_mode=True),
        )
    msg = str(err.value)
    assert f"mode '{leaf}'" in msg and "has no duration" in msg, msg
    assert "After(seconds)" in msg, msg
    if leaf != source:
        assert f"source '{source}'" in msg, msg
