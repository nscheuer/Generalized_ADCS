"""AngularRateMonitor compares the rate norm strictly to its threshold."""

import numpy as np
import pytest

from GenADCS.backends.python.hardware import (
    FDIR,
    AngularRateMonitor,
    Mode,
    OBCStateMachine,
    OBCSubsystem,
)
from GenADCS.backends.python.hardware.OBC_subsystem.runtime import (
    init_obc_work,
    prepare_obc,
    step_obc,
)


@pytest.mark.parametrize(
    ("rates", "expected"),
    [
        ((0.0, 0.0, 0.125), "nominal"),
        ((0.0, 0.0, -np.nextafter(0.125, 1.0)), "safe_mode"),
        ((0.08, -0.08, 0.08), "safe_mode"),
        ((-0.08, 0.08, 0.0), "nominal"),
    ],
)
def test_fdir_angular_rate_threshold(rates, expected) -> None:
    obc = OBCSubsystem(
        state_machine=OBCStateMachine(
            initial="nominal", modes=[Mode("nominal"), Mode("safe_mode")]
        ),
        fdir=FDIR(monitors=[AngularRateMonitor(max_rate=0.125)]),
    )
    runtime = prepare_obc(obc)
    state = np.array([1.0, 0.0, 0.0, 0.0, *rates, 7e6, 0.0, 0.0, 0.0, 7500.0, 0.0])
    mode, _, _ = step_obc(state, 0.0, 2451545.0, 0.5, runtime, init_obc_work(runtime))
    assert runtime.mode_names[mode] == expected
