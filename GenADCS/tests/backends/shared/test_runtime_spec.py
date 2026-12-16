"""Catch stale generated interfaces without importing native extensions."""

from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from GenADCS.backends.python.hardware.OBC_subsystem import runtime
from GenADCS.backends.shared import _runtime_spec as spec


def test_compiled_tables_match_the_specification():
    root = Path(__file__).resolve().parents[4]
    subprocess.run(
        [sys.executable, str(root / "tools/generate_runtime_spec.py"), "--check"], check=True
    )


def test_stable_opcodes_and_sensor_widths():
    assert runtime._COND_IN_FOV == 13
    assert runtime._COND_AFTER == 14
    assert spec.SENSOR_CLASSES[2] == "AutonomousStarTracker"
    assert spec.WIDTHS[2] == 4
    assert spec.SENSOR_CLASSES[7] == "Accelerometer"
    assert spec.WIDTHS[7] == 3
    with pytest.raises(ValueError, match="unknown OBC condition opcode"):
        runtime._check_condition_stack([runtime._COND_EST_VALID, 123456], 0, 2)


def test_wheel_count_does_not_change_body_state_offsets():
    state = np.arange(17)
    assert state[spec.QUATERNION].tolist() == [0, 1, 2, 3]
    assert state[spec.RATES].tolist() == [4, 5, 6]
    assert state[spec.POSITION].tolist() == [7, 8, 9]
    assert state[spec.VELOCITY].tolist() == [10, 11, 12]
    assert state[spec.WHEEL_MOMENTUM].tolist() == [13, 14, 15, 16]
