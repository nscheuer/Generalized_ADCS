"""Validate nested mode guards including missing data and equality boundaries."""

import numpy as np
import pytest

from GenADCS.backends.python.hardware.OBC_subsystem import (
    ACEBelow,
    After,
    CovarianceBelow,
    InEclipse,
    Mode,
    OBCSubsystem,
    RateBelow,
    StateMachine,
    Transition,
    WheelBelow,
)
from GenADCS.backends.python.hardware.OBC_subsystem.runtime import (
    _step_obc_core,
    init_obc_work,
    prepare_obc,
)


@pytest.mark.parametrize(
    ("time", "spin", "momentum", "ace", "trace", "eclipse", "allow"),
    [
        (2.0, 0.05, 0.04, 0.01, 0.1, False, True),
        (1.9, 0.05, 0.04, 0.01, 0.1, False, False),
        (2.0, 0.10, 0.04, 0.01, 0.1, False, False),
        (2.0, 0.05, 0.05, 0.01, 0.1, False, False),
        (2.0, 0.05, 0.0, 0.01, 0.1, False, True),
        (2.0, 0.05, None, 0.01, 0.1, False, False),
        (2.0, 0.05, 0.04, 0.01, 0.1, True, False),
        (2.0, 0.05, 0.04, 0.02, 0.2, False, False),
        (2.0, 0.05, 0.04, np.nan, np.nan, False, False),
        (2.0, 0.05, 0.04, np.nan, 0.1, False, True),
        (2.0, 0.05, 0.04, 0.01, np.nan, False, True),
    ],
)
def test_combined_dispatch_guard(time, spin, momentum, ace, trace, eclipse, allow):
    guard = (
        After(2.0)
        & RateBelow(0.1)
        & WheelBelow(0.05)
        & (ACEBelow(0.02) | CovarianceBelow(0.2))
        & ~InEclipse()
    )
    machine = StateMachine(
        initial="wait",
        modes=[Mode("wait"), Mode("observe")],
        transitions=[Transition("wait", "observe", guard)],
    )
    runtime = prepare_obc(OBCSubsystem(state_machine=machine))
    y = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, spin, 7e6, 0.0, 0.0, 0.0, 7500.0, 0.0])
    if momentum is not None:
        y = np.append(y, -momentum)
    mode, *_ = _step_obc_core(
        y, time, 2451545.0, 0.1, runtime, init_obc_work(runtime), ace, trace, eclipse
    )
    assert runtime.mode_names[mode] == ("observe" if allow else "wait")
