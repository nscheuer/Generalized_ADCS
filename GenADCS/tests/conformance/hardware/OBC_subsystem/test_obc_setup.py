"""One OBC configuration gives the same mission on every backend.

Each backend turns the state machine, monitors and timelines into arrays before
a run. These tests build random machines that mix submodes, inherited bindings,
device masks, priorities, every kind of trigger, monitors and both timelines,
and compare the recorded modes, goals and wheel momenta. A difference in the
order of states, rows, timers or goals changes at least one of them.
"""

from __future__ import annotations

import random

import numpy as np
import pytest

from GenADCS import DynamicsConfig, OnboardInputs, ResultsFormat, simulate
from GenADCS.backends.python.hardware.ADCS_subsystem.goals import QuaternionGoal
from GenADCS.backends.python.hardware.OBC_subsystem import (
    ACEMonitor,
    After,
    And,
    AngularRateMonitor,
    Completion,
    CovarianceBelow,
    EstimatorValid,
    FDIR,
    FDIRTriggered,
    HoldFor,
    InEclipse,
    InFOV,
    MissionTimeAfter,
    Mode,
    Not,
    OBCSubsystem,
    Or,
    RateAbove,
    RateErrorBelow,
    StateMachine,
    SunAngleBelow,
    Telecommand,
    Transition,
    WheelAbove,
    WheelSaturationMonitor,
)
from GenADCS.tests.conformance.hardware.OBC_subsystem.test_obc_condition_timing import (
    _ENV_DE421,
    _mekf,
    _sat,
    _solver,
    _state,
)

_TF = 12.0
_FIELDS = ("obc_mode", "adcs_mode", "adcs_goal", "satellite_wheel_momenta")


def _goal(rng: random.Random) -> QuaternionGoal:
    quaternion = np.array([1.0, *(rng.uniform(-0.2, 0.2) for _ in range(3))])
    return QuaternionGoal(quaternion / np.linalg.norm(quaternion))


def _bindings(rng: random.Random) -> dict[str, object]:
    mode = rng.choice(["hold", "point", "free"])
    bindings: dict[str, object] = {}
    adcs = rng.choice([None, mode, _goal(rng), (mode, _goal(rng))])
    if adcs is not None:
        bindings["adcs"] = adcs
    if rng.random() < 0.3:
        bindings["sensors"] = {"*": rng.random() < 0.5}
    if rng.random() < 0.3:
        bindings["actuators"] = {"reaction_wheels": rng.random() < 0.7}
    return bindings


def _condition(rng: random.Random, depth: int = 0) -> object:
    kind = rng.choice(["and", "or", "not", "hold"]) if depth < 2 and rng.random() < 0.6 else ""
    if kind in ("and", "or"):
        parts = [_condition(rng, depth + 1) for _ in range(rng.randint(2, 3))]
        return And(parts) if kind == "and" else Or(parts)
    if kind == "not":
        return Not(_condition(rng, depth + 1))
    if kind == "hold":
        return HoldFor(_condition(rng, depth + 1), rng.choice([0.6, 1.1]))
    return rng.choice(
        [
            After(rng.choice([0.7, 1.8])),
            MissionTimeAfter(rng.choice([2.2, 6.3])),
            RateAbove(rng.choice([0.001, 0.02])),
            RateErrorBelow(0.5),
            WheelAbove(0.001),
            CovarianceBelow(0.5),
            InEclipse(negate=rng.random() < 0.5),
            EstimatorValid(negate=rng.random() < 0.5),
            SunAngleBelow((1.0, 0.5, 0.0), rng.choice([60.0, 120.0])),
        ]
    )


def _obc(seed: int) -> OBCSubsystem:
    rng = random.Random(seed)
    submodes = {name: rng.choice([[], ["x", "y"], ["x", "y", "z"]]) for name in "abc"}
    leaves = [f"{m}.{s}" if s else m for m, subs in submodes.items() for s in subs or [""]]
    targets = leaves + list(submodes)

    def mode(name: str, subs: tuple[Mode, ...] = ()) -> Mode:
        timed = rng.random() < 0.4
        return Mode(
            name,
            submodes=subs,
            bindings=_bindings(rng),
            # Completion needs a duration on every mode it can leave.
            duration=rng.choice([2.3, 3.4, 5.1]),
            auto_target=rng.choice(targets) if timed else None,
        )

    modes = [mode(m, tuple(mode(s) for s in subs)) for m, subs in submodes.items()]

    def trigger() -> object:
        return rng.choice(
            [
                lambda: Telecommand(
                    rng.choice(["go", "stop"]),
                    goal=rng.choice([None, _goal(rng)]),
                    actuators=rng.choice([None, {"*": False}, {"*": True}]),
                ),
                lambda: InFOV(0.0, 0.0, 0.0, 40.0, negate=True),
                lambda: After(rng.choice([1.3, 2.9])),
                lambda: Completion(),
                lambda: FDIRTriggered(rng.choice([None, "rate", "pointing"])),
                lambda: _condition(rng),
                lambda: _condition(rng),
            ]
        )()

    sources = ["*", *targets, *(f"{m}.*" for m, subs in submodes.items() if subs)]
    transitions = [
        Transition(rng.choice(sources), rng.choice(targets), trigger(), priority=rng.randint(0, 2))
        for _ in range(rng.randint(3, 8))
    ]

    def timeline() -> list[tuple[object, ...]]:
        # Unsorted on purpose, with equal times in both timelines.
        return [
            (rng.choice([4.0, 1.5, 4.0, 8.5]), rng.choice(["go", "stop"]), rng.choice([None, _goal(rng)]))
            for _ in range(rng.randint(0, 3))
        ]

    pointing_modes = ("a", "x") if any("x" in subs for subs in submodes.values()) else ("a",)
    monitors = (
        AngularRateMonitor(0.2, name="rate"),
        ACEMonitor(0.15, name="pointing", duration=1.2, modes=pointing_modes),
        WheelSaturationMonitor(0.9, name="wheels", target_mode=rng.choice(targets)),
        ACEMonitor(0.3, name="lost", duration=2.1, target_mode=rng.choice(targets)),
    )
    fdir = FDIR(monitors=monitors, safe_mode="c")
    machine = StateMachine(rng.choice(targets), modes, transitions, timeline=timeline())
    return OBCSubsystem(state_machine=machine, fdir=fdir, timeline=timeline())


def _run(seed: int, backend: str) -> dict[str, np.ndarray]:
    result = simulate(
        _sat(_obc(seed), estimator=_mekf(1e-2)),
        _ENV_DE421,
        DynamicsConfig(),
        _state(q=(0.995, 0.05, -0.08, 0.03), w=(0.01, -0.02, 0.005)),
        _solver("rk4", _TF),
        backend=backend,
        onboard_inputs=OnboardInputs(orbit="ideal", wheel_momentum="ideal", on_missing="inhibit"),
        seed=7,
        resultsformat=ResultsFormat(**{name: True for name in _FIELDS}),
    ).satellites["sat_000"]
    return {name: np.asarray(getattr(result, name), dtype=float) for name in _FIELDS}


@pytest.mark.parametrize("backend", ("C", "Rust"))
@pytest.mark.parametrize("seed", range(40))
def test_random_machine_matches_python(seed: int, backend: str) -> None:
    expected = _run(seed, "Python")
    actual = _run(seed, backend)
    for name in ("obc_mode", "adcs_mode", "adcs_goal"):
        np.testing.assert_array_equal(actual[name], expected[name], err_msg=name)
    np.testing.assert_allclose(
        actual["satellite_wheel_momenta"], expected["satellite_wheel_momenta"], rtol=0.0, atol=1e-9
    )


def test_random_machines_switch_modes() -> None:
    # Guard the cases above: they must reach many modes, not sit in one.
    switches = [np.count_nonzero(np.diff(_run(s, "Python")["obc_mode"].ravel())) for s in range(40)]
    assert np.median(switches) >= 2
