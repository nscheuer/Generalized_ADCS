"""Catch stale generated interfaces without importing native extensions."""

import json
import runpy
import subprocess
import sys
from pathlib import Path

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


def test_new_condition_updates_opcode_bounds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Generate a synthetic next leaf without modifying the checked-in tables."""
    tools = Path(__file__).resolve().parents[4] / "tools"
    generate = runpy.run_path(str(tools / "generate_runtime_spec.py"))["generated_files"]
    data = json.loads((tools / "runtime_spec.json").read_text())
    added = max(data["conditions"].values()) + 1
    # Deliberately put the largest code first to test order independence.
    data["conditions"] = {"NEW_LEAF": added, **data["conditions"]}
    source = tmp_path / "runtime_spec.json"
    source.write_text(json.dumps(data))
    files = dict(generate(source))
    cpp = files["cpp/hardware/OBC_subsystem/condition_codes.hpp"]
    rust = files["rust/hardware/OBC_subsystem/condition_codes.rs"]
    python = files["shared/_runtime_spec.py"]
    for name, value in (("CONDITION_CODE_MIN", 1), ("CONDITION_CODE_MAX", added)):
        assert f"{name} = {value}" in python
        assert f"inline constexpr int {name} = {value};" in cpp
        assert f"pub const {name}: i64 = {value};" in rust
        monkeypatch.setattr(runtime, name, value)

    check_stack = vars(runtime)["_check_condition_stack"]
    check_stack([added], 0, 1)
    for invalid in (0, added + 1):
        with pytest.raises(ValueError, match="unknown OBC condition opcode"):
            check_stack([invalid], 0, 1)


@pytest.mark.parametrize("invalid", [{}, {"A": True}, {"A": 1.0}, {"A": 1, "B": 3}])
def test_invalid_condition_codes_are_rejected(tmp_path: Path, invalid: dict[str, object]) -> None:
    tools = Path(__file__).resolve().parents[4] / "tools"
    generate = runpy.run_path(str(tools / "generate_runtime_spec.py"))["generated_files"]
    data = json.loads((tools / "runtime_spec.json").read_text())
    data["conditions"] = invalid
    source = tmp_path / "runtime_spec.json"
    source.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="condition"):
        list(generate(source))


@pytest.mark.parametrize(
    ("section", "index", "key", "value"),
    [
        ("sensors", 0, "kind", False),
        ("sensors", 1, "kind", 1.0),
        ("sensors", 2, "width", 0),
        ("sensors", 1, "width", -1),
        ("sensors", 1, "width", True),
        ("sensors", 1, "name", "gyroscope"),
        ("sensors", 1, "cls", "Gyroscope"),
        ("state", None, "POSITION", -3),
        ("state", None, "RATES", 3.0),
        ("magnetic", None, "IGRF14", 3),
        ("magnetic", None, "WMM", True),
    ],
)
def test_invalid_runtime_layout_fails_before_writing(
    tmp_path: Path, section: str, index: int | None, key: str, value: object
) -> None:
    tools = Path(__file__).resolve().parents[4] / "tools"
    generate = runpy.run_path(str(tools / "generate_runtime_spec.py"))["generated_files"]
    data = json.loads((tools / "runtime_spec.json").read_text())
    block = data[section]
    if index is not None:
        block = block[index]
    block[key] = value
    source = tmp_path / "runtime_spec.json"
    source.write_text(json.dumps(data))
    with pytest.raises(ValueError, match=section):
        next(generate(source))
