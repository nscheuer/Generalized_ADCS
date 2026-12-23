"""Catch stale generated interfaces without importing native extensions."""

import importlib
import json
import re
import runpy
import subprocess
import sys
from pathlib import Path
from typing import Any, cast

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
    assert spec.COND_IN_FOV == 13
    assert spec.COND_AFTER == 14
    assert spec.SENSOR_CLASSES[2] == "AutonomousStarTracker"
    assert spec.WIDTHS[2] == 4
    assert spec.SENSOR_CLASSES[7] == "Accelerometer"
    assert spec.WIDTHS[7] == 3
    with pytest.raises(ValueError, match="unknown OBC condition opcode"):
        vars(runtime)["_check_condition_stack"]([spec.COND_EST_VALID, 123456], 0, 2)


def test_wheel_count_does_not_change_body_state_offsets():
    state = np.arange(17)
    assert state[spec.QUATERNION].tolist() == [0, 1, 2, 3]
    assert state[spec.RATES].tolist() == [4, 5, 6]
    assert state[spec.POSITION].tolist() == [7, 8, 9]
    assert state[spec.VELOCITY].tolist() == [10, 11, 12]
    assert state[spec.ORBIT].tolist() == [7, 8, 9, 10, 11, 12]
    assert state[spec.WHEEL_MOMENTUM].tolist() == [13, 14, 15, 16]


def test_new_condition_updates_opcode_bounds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Generate a synthetic next leaf without modifying the checked-in tables."""
    tools = Path(__file__).resolve().parents[4] / "tools"
    generate = runpy.run_path(str(tools / "generate_runtime_spec.py"))["generated_files"]
    data = json.loads((tools / "runtime_spec.json").read_text(encoding="utf-8"))
    added = max(data["conditions"].values()) + 1
    # Deliberately put the largest code first to test order independence.
    data["conditions"] = {"NEW_LEAF": added, **data["conditions"]}
    source = tmp_path / "runtime_spec.json"
    source.write_text(json.dumps(data), encoding="utf-8")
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
    data = json.loads((tools / "runtime_spec.json").read_text(encoding="utf-8"))
    data["conditions"] = invalid
    source = tmp_path / "runtime_spec.json"
    source.write_text(json.dumps(data), encoding="utf-8")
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
        ("sensors", 2, "residual_width", 0),
        ("earth", None, "EARTH_MU_M3_S2", 0.0),
        ("earth", None, "EARTH_EQUATORIAL_RADIUS_M", 6378137),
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
    data = json.loads((tools / "runtime_spec.json").read_text(encoding="utf-8"))
    block = data[section]
    if index is not None:
        block = block[index]
    block[key] = value
    source = tmp_path / "runtime_spec.json"
    source.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match=section):
        next(generate(source))


def test_controller_goal_and_estimator_codes_are_stable():
    """These integers are stored in run records and compared across backends."""
    assert (spec.CTRL_NONE, spec.CTRL_MAGSPIN, spec.CTRL_CUSTOM) == (0, 6, 7)
    assert spec.CTRL_WISNIEWSKI_PD == 8
    assert spec.CTRL_PARAM_WIDTH == 8
    assert (spec.GOAL_NONE, spec.GOAL_QUATERNION, spec.GOAL_PERP_BFIELD) == (0, 9, 15)
    assert (spec.EST_NONE, spec.EST_QUEST, spec.EST_REQUEST, spec.EST_CUSTOM) == (0, 9, 11, 100)
    assert (
        spec.SATURATION_AS_REPORTED,
        spec.SATURATION_DISCARD,
        spec.SATURATION_CENSORED,
        spec.SATURATION_INFLATE,
    ) == (0, 1, 2, 3)
    assert (spec.ATMOSPHERE_NRLMSISE00, spec.ATMOSPHERE_SMAD) == (1, 2)
    assert (spec.ESTIMATOR_FAILED_SLOT, spec.OBC_WORK_BASE) == (5, 6)
    assert spec.SENSOR_AUTONOMOUS_STAR_TRACKER == 2
    assert spec.SENSOR_ACCELEROMETER == 7


@pytest.mark.parametrize(
    ("section", "key", "value"),
    [
        ("controllers", "BDOT", 0),
        ("controllers", "BDOT", -1),
        ("controllers", "BDOT", True),
        ("controllers", "bdot", 9),
        ("goals", "NADIR", 1.0),
        ("estimators", "MEKF", 2),
        ("saturation_policies", "AS_REPORTED", 4),
        ("saturation_policies", "DISCARD", 2),
        ("saturation_policies", "INFLATE", 256),
        ("atmosphere", "SMAD", 1),
        ("controller_param_width", None, 0),
        ("goal_param_width", None, 2.0),
        ("obc_work", "ESTIMATOR_FAILED_SLOT", -1),
    ],
)
def test_invalid_code_families_fail_before_writing(
    tmp_path: Path, section: str, key: str | None, value: object
) -> None:
    tools = Path(__file__).resolve().parents[4] / "tools"
    generate = runpy.run_path(str(tools / "generate_runtime_spec.py"))["generated_files"]
    data = json.loads((tools / "runtime_spec.json").read_text(encoding="utf-8"))
    if key is None:
        data[section] = value
    else:
        data[section][key] = value
    source = tmp_path / "runtime_spec.json"
    source.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match=section):
        next(generate(source))


def test_new_controller_code_reaches_every_backend(tmp_path: Path) -> None:
    tools = Path(__file__).resolve().parents[4] / "tools"
    generate = runpy.run_path(str(tools / "generate_runtime_spec.py"))["generated_files"]
    data = json.loads((tools / "runtime_spec.json").read_text(encoding="utf-8"))
    data["controllers"]["NEXT_LAW"] = 42
    source = tmp_path / "runtime_spec.json"
    source.write_text(json.dumps(data), encoding="utf-8")
    files = dict(generate(source))
    assert "CTRL_NEXT_LAW = 42" in files["shared/_runtime_spec.py"]
    assert (
        "inline constexpr int CTRL_NEXT_LAW = 42;"
        in files["cpp/hardware/ADCS_subsystem/runtime_codes.hpp"]
    )
    assert (
        "pub const CTRL_NEXT_LAW: i32 = 42;"
        in files["rust/hardware/ADCS_subsystem/runtime_codes.rs"]
    )


def test_unknown_goal_and_controller_codes_raise():
    """A code with no evaluator branch is an error, not NaN or a missing command."""
    from GenADCS.backends.python.environment import Earth, Environment
    from GenADCS.backends.python.hardware.ADCS_subsystem.controllers.runtime import (
        init_controller_work,
        prepare_controllers,
        step_controller,
    )
    from GenADCS.backends.python.hardware.ADCS_subsystem.sensors.sensor_sampling import (
        prepare_sensors,
    )

    state_machine = importlib.import_module(
        "GenADCS.backends.python.hardware.ADCS_subsystem.state_machine"
    )
    unknown = 99
    goal = getattr(state_machine.evaluate_goal, "py_func", state_machine.evaluate_goal)
    kinds = np.array([spec.GOAL_NONE, unknown])
    with pytest.raises(ValueError, match="unknown goal code"):
        goal(1, kinds, np.zeros((2, 10)), np.zeros(13), 2451545.0, None)

    rt = prepare_controllers([], [], np.eye(3), np.ones(3))
    rt.kinds[0] = unknown
    step = getattr(step_controller, "py_func", step_controller)
    sensors = prepare_sensors([], Environment(planetary_body=Earth()))
    identity = np.array([1.0, 0.0, 0.0, 0.0])
    with pytest.raises(ValueError, match="unknown controller code"):
        step(
            0,
            0.1,
            identity,
            np.zeros(3),
            identity,
            np.zeros(3),
            np.zeros(0),
            np.zeros(0),
            sensors,
            rt,
            init_controller_work(),
            np.zeros(0),
            np.zeros(3),
        )


def test_unknown_condition_code_raises_when_evaluated():
    """A condition code without an evaluator branch is an error, not a skipped operand."""
    evaluate = vars(runtime)["_eval_cond_rpn"]
    evaluate = getattr(evaluate, "py_func", evaluate)
    obc = vars(runtime)["_disabled_runtime"]()._replace(
        cond_op_kind=np.array([99], dtype=np.int64), cond_op_param=np.zeros(1)
    )
    with pytest.raises(ValueError, match="unknown OBC condition opcode"):
        evaluate(
            0,
            1,
            np.zeros(13),
            0.0,
            2451545.0,
            obc,
            runtime.init_obc_work(obc),
            0.0,
            0.0,
            False,
            0.0,
            np.nan,
            np.nan,
            np.nan,
            True,
            0.0,
            runtime.PendingReadings(),
        )


def test_unknown_sensor_kind_and_record_raise():
    """A sensor kind without a sampling branch is an error, not another kind's reading."""
    from types import SimpleNamespace

    from GenADCS.backends.python.environment import Earth, Environment
    from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import sensor_sampling
    from GenADCS.backends.python.hardware.ADCS_subsystem.sensors.gnss import GNSS

    environment = Environment(planetary_body=Earth())
    config = sensor_sampling.prepare_sensors([GNSS(np.eye(6), np.zeros(6))], environment)
    config.code[0] = 99
    sample = getattr(sensor_sampling.sample_sensors, "py_func", sensor_sampling.sample_sensors)
    # The kind is checked before any model data is read.
    model = cast(Any, SimpleNamespace(ephemeris_segments=np.empty((0, 5), np.int64)))
    state = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 7.0e6, 0.0, 0.0, 0.0, 7.5e3, 0.0])
    with pytest.raises(ValueError, match="unknown sensor kind"):
        sample(state, 2451545.0, model, config, np.zeros(6), np.zeros(6))

    class NextRecord:
        kind = spec.SENSOR_GNSS
        enabled = True
        orientation = misalignment = (1.0, 0.0, 0.0, 0.0)
        bias = (0.0,) * 6
        noise_cholesky = np.eye(6)

    def one_record(sensors: object) -> list[NextRecord]:
        return [NextRecord()]

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(sensor_sampling, "lower_sensors", one_record)
        with pytest.raises(TypeError, match="unknown sensor record NextRecord"):
            sensor_sampling.prepare_sensors([object()], environment)


def _plain(function: Any) -> Any:
    """The Python body of a compiled kernel."""
    return getattr(function, "py_func", function)


def test_unknown_magnetic_and_atmosphere_kinds_raise_in_the_kernels():
    """A model kind without a branch is an error, not another model's field or density."""
    from types import SimpleNamespace

    from GenADCS.backends.python.environment import Earth, Environment
    from GenADCS.backends.python.hardware.ADCS_subsystem.estimator import runtime as estimator
    from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import sensor_sampling
    from GenADCS.backends.python.hardware.ADCS_subsystem.sensors.gnss import GNSS
    from GenADCS.backends.python.propagation.coupled_propagators import _coupled_dynamics

    unknown = 99
    position, velocity = np.array([7.0e6, 0.0, 0.0]), np.array([0.0, 7.5e3, 0.0])
    state = np.concatenate(([1.0, 0.0, 0.0, 0.0], np.zeros(3), position, velocity))
    empty = np.empty((0, 5), np.int64)

    config = sensor_sampling.prepare_sensors(
        [GNSS(np.eye(6), np.zeros(6))], Environment(planetary_body=Earth())
    )
    config.code[0] = spec.SENSOR_MAGNETOMETER
    model = cast(Any, SimpleNamespace(ephemeris_segments=empty, magnetic_kind=unknown))
    with pytest.raises(ValueError, match="unknown magnetic field kind"):
        _plain(sensor_sampling.sample_sensors)(
            state, 2451545.0, model, config, np.zeros(6), np.zeros(6)
        )
    with pytest.raises(ValueError, match="unknown magnetic field kind"):
        _plain(sensor_sampling.attitude_references)(position, 2451545.0, model, config)

    drag = SimpleNamespace(
        drag_force=True,
        drag_torque=False,
        srp_force=False,
        srp_torque=False,
        third_body=False,
        residual_dipole=False,
        dipole_commands=np.zeros(0),
        magnetic_kind=spec.MAGNETIC_NONE,
        atmosphere_kind=unknown,
    )
    conditions = _plain(vars(_coupled_dynamics)["_environment_conditions"])
    # No atmosphere with drag is as much an error as an unknown one, as in C++.
    for kind in (unknown, spec.ATMOSPHERE_NONE):
        drag.atmosphere_kind = kind
        with pytest.raises(ValueError, match="drag requires NRLMSISE00 or SMADAtmosphere"):
            conditions(position, velocity, 2451545.0, drag)

    inputs = _plain(estimator.estimator_inputs)
    filter_drag = SimpleNamespace(atmosphere_kind=unknown)
    with pytest.raises(ValueError, match="drag requires NRLMSISE00 or SMADAtmosphere"):
        inputs((np.array([1, estimator.DRAG]),), state, 2451545.0, filter_drag, np.zeros(0))
    filter_dipole = SimpleNamespace(mtq_axes=np.zeros((0, 3)), magnetic_kind=unknown)
    with pytest.raises(ValueError, match="unknown magnetic field kind"):
        inputs(
            (np.array([1, estimator.RESIDUAL_DIPOLE]),),
            state,
            2451545.0,
            filter_dipole,
            np.zeros(0),
        )


def test_magnetic_kind_names_every_model_and_rejects_others():
    """Every backend takes the compiled field kind from this one table."""
    from GenADCS.backends.shared.magnetic_setup import magnetic_kind

    def named(name: str) -> object:
        return type(name, (), {})()

    assert magnetic_kind(None) == spec.MAGNETIC_NONE
    assert magnetic_kind(named("IGRF14")) == spec.MAGNETIC_IGRF14
    assert magnetic_kind(named("CHAOS8")) == spec.MAGNETIC_CHAOS8
    assert magnetic_kind(named("WMM")) == spec.MAGNETIC_WMM
    with pytest.raises(ValueError, match="environment.magnetic_field must be IGRF14"):
        magnetic_kind(named("NextField"))
    root = Path(__file__).resolve().parents[3] / "backends"
    for backend in ("python", "cpp", "rust"):
        source = (
            root / backend / "propagation/coupled_propagators/_coupled_dynamics.py"
        ).read_text(encoding="utf-8")
        assert "magnetic_kind(" in source


# Variables that hold a generated code. A comparison against a bare integer
# would hide a code from the specification.
# An index may hold one nested index (``code[block[j]]``), and the owner may be
# indexed too (``sensors[block[0]].code``).
_INDEX = r"\[(?:[^\[\]]|\[[^\[\]]*\])*\]"
_OWNER = r"(?:[A-Za-z_]\w*(?:" + _INDEX + r")*\.)*"
_CODE = _OWNER + r"(?:\w*_)?(?:kind|kinds|code|codes|policy)(?:_i)?(?:" + _INDEX + r")?"
_LITERAL_CODE = [
    re.compile(r"(?<![\w.])" + _CODE + r"\s*(?:==|!=)\s*-?\d+\b"),
    re.compile(r"\b\d+\s*(?:==|!=)\s*" + _CODE + r"(?![\w(])"),
    re.compile(r"(?<![\w.])" + _CODE + r"\s+(?:not\s+)?in\s+[(\[]\s*\d"),
    re.compile(r"(?<![\w.])\d+\s+(?:not\s+)?in\s+" + _CODE + r"(?![\w(])"),
    re.compile(r"matches!\(\s*\*?" + _CODE + r"\s*,\s*\d"),
    re.compile(r"\[\s*\d+(?:\s*,\s*\d+)+\s*\]\.contains\(&\*?" + _CODE + r"\)"),
]
_BRANCH = re.compile(r"\b(?:switch\s*\(|match\s+)\*?" + _CODE + r"\)?\s*\{\s*$")
_LITERAL_ARM = re.compile(r"^\s*(?:case\s+)?\d+(?:\s*\|\s*\d+)*\s*(?:if\b.*)?(?:=>|:)")
# Integers named kind or code that are not runtime codes.
_NOT_RUNTIME_CODES = {
    # Attitude parametrization of a sensor Jacobian: quaternion, MRP, rotation vector.
    "cpp/hardware/ADCS_subsystem/sensors/kernels.cpp",
    "python/hardware/ADCS_subsystem/sensors/kernels.py",
    "python/helpers/math/rotations/sensor_kernels.py",
    # SGP4 and TLE status codes.
    "cpp/propagation/orbital_propagators/sgp4_orbit_propagator.cpp",
    "cpp/propagation/orbital_propagators/tle.cpp",
    "python/propagation/orbital_propagators/sgp4_orbital_propagator.py",
    "python/propagation/uncoupled.py",
    "rust/propagation/orbital_propagators/sgp4_orbital_propagator.rs",
    "rust/propagation/orbital_propagators/tle.rs",
    # SPK ephemeris segment types.
    "rust/environment/ephemeris/ephemeris_model.rs",
}


def _literal_code_uses(root: Path) -> list[str]:
    found: list[str] = []
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root).as_posix()
        if (
            path.suffix not in {".py", ".cpp", ".hpp", ".rs"}
            or relative in _NOT_RUNTIME_CODES
            or "viewer" in path.parts
        ):
            continue
        depth = None
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            code = re.sub(r"(#|//).*", "", line)
            if depth is not None:
                depth += code.count("{") - code.count("}")
                if depth <= 0:
                    depth = None
                elif _LITERAL_ARM.search(code):
                    found.append(f"{relative}:{number}: {line.strip()}")
            elif _BRANCH.search(code):
                depth = 1
            if any(pattern.search(code) for pattern in _LITERAL_CODE):
                found.append(f"{relative}:{number}: {line.strip()}")
    return found


def test_backends_compare_codes_by_name():
    """Fail when a bare integer code comparison reappears in backend sources."""
    root = Path(__file__).resolve().parents[3] / "backends"
    assert _literal_code_uses(root) == []


def test_literal_code_scan_flags_each_form(tmp_path: Path) -> None:
    samples = {
        "python/a.py": "if kind == 3:\n    pass\nok = kinds[i] in (4, 5)\n",
        "cpp/b.cpp": "if (sensor.code != 1) {}\nswitch (code) {\ncase 2:\n  break;\n}\n",
        "rust/c.rs": "let w = match kind {\n    0 | 1 => 3,\n    _ => 2,\n};\n"
        "let f = matches!(kind, 4 | 5);\n",
        "python/d.py": "if kind == SENSOR_GNSS:\n    pass\n",
        "python/e.py": "if code[block_sensor[j]] == 0:\n    pass\n",
        "cpp/f.cpp": "if (sensors[block[0]].code == 0) {}\n",
        "cpp/g.cpp": "if (sensor.saturation_policy == 3) {}\n",
        "rust/h.rs": "if self.policy == 2.0 {}\n",
        "python/i.py": "if 1 in code or SENSOR_GNSS in code:\n    pass\n",
        "python/j.py": "if SENSOR_GNSS in code:\n    pass\nfound = 3 in codebook\n",
    }
    for name, text in samples.items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(text, encoding="utf-8")
    lines = [hit.split(": ", 1)[0] for hit in _literal_code_uses(tmp_path)]
    assert lines == [
        "cpp/b.cpp:1",
        "cpp/b.cpp:3",
        "cpp/f.cpp:1",
        "cpp/g.cpp:1",
        "python/a.py:1",
        "python/a.py:3",
        "python/e.py:1",
        "python/i.py:1",
        "rust/c.rs:2",
        "rust/c.rs:5",
        "rust/h.rs:1",
    ]


def test_earth_constants_are_stable():
    """These values are the ones every backend used before the spec held them."""
    assert spec.EARTH_MU_M3_S2 == 3.986004415e14
    assert spec.EARTH_EQUATORIAL_RADIUS_M == 6378137.0
    assert spec.EARTH_GRAVITY_RADIUS_M == 6378136.3
    assert spec.WGS84_INVERSE_FLATTENING == 298.257223563
    assert spec.EARTH_ROTATION_RATE_RAD_S == 7.292115e-5


def test_sensor_width_tables_agree():
    """Readings and residuals differ only for the star tracker (quaternion vs rotation)."""
    assert spec.SENSOR_WIDTHS == spec.WIDTHS
    for kind, (reading, residual) in enumerate(
        zip(spec.SENSOR_WIDTHS, spec.SENSOR_RESIDUAL_WIDTHS, strict=True)
    ):
        expected = 3 if kind == spec.SENSOR_AUTONOMOUS_STAR_TRACKER else reading
        assert residual == expected


_GENERATED = Path(__file__).resolve().parents[3] / "backends"
_CPP_TABLES = (
    "cpp/hardware/ADCS_subsystem/runtime_codes.hpp",
    "cpp/hardware/ADCS_subsystem/state_layout.hpp",
    "cpp/hardware/OBC_subsystem/condition_codes.hpp",
    "cpp/helpers/earth_constants.hpp",
)
_RUST_TABLES = (
    "rust/hardware/ADCS_subsystem/runtime_codes.rs",
    "rust/hardware/ADCS_subsystem/state_layout.rs",
    "rust/hardware/OBC_subsystem/condition_codes.rs",
    "rust/helpers/earth_constants.rs",
)


def _native_table(files: tuple[str, ...], pattern: str) -> dict[str, object]:
    table: dict[str, object] = {}
    for file in files:
        for name, value in re.findall(pattern, (_GENERATED / file).read_text(encoding="utf-8")):
            values = [float(v) for v in value.strip("[]{} ").split(",")]
            table[name] = values if value.lstrip()[0] in "[{" else values[0]
    return table


def test_backends_export_the_same_tables():
    """Drift detector: the three backends' tables hold the same names and values."""
    cpp = _native_table(
        _CPP_TABLES,
        r"inline constexpr (?:int|double|std::size_t|std::array<int, \d+>) (\w+) = ([^;]+);",
    )
    rust = _native_table(_RUST_TABLES, r"pub const (\w+): [^=]+ = ([^;]+);")
    python: dict[str, object] = {}
    for name, value in vars(spec).items():
        entry = cast(object, value)
        if not name.isupper() or isinstance(entry, bool):
            continue
        if isinstance(entry, (int, float)):
            python[name] = float(entry)
        elif isinstance(entry, tuple):
            items = cast(tuple[object, ...], entry)
            if all(isinstance(item, int) for item in items):
                python[name] = [float(cast(int, item)) for item in items]
    shared = set(cpp) & set(rust)
    for name in ("QUATERNION", "RATES", "POSITION", "VELOCITY", "WHEEL_MOMENTUM"):
        key = "BASE_SIZE" if name == "WHEEL_MOMENTUM" else name
        assert cpp[key] == rust[key] == getattr(spec, name).start
    # Every family is exported by every backend.
    for prefix in ("SENSOR_", "CTRL_", "GOAL_", "EST_", "ATMOSPHERE_", "MAGNETIC_", "COND_"):
        names = {name for name in python if name.startswith(prefix)}
        assert names <= shared, sorted(names - shared)
    for name in ("FDIR_COV", "OBC_WORK_BASE", "ESTIMATOR_FAILED_SLOT", "R_EARTH_M"):
        assert name in shared
    for name in [n for n in python if n.startswith(("EARTH_", "WGS84_"))]:
        assert name in shared
    for name in sorted(shared):
        assert cpp[name] == rust[name], name
        if name in python:
            assert python[name] == cpp[name], name
    assert cpp["R_EARTH_M"] == python["EARTH_EQUATORIAL_RADIUS_M"]
    assert cpp["SENSOR_WIDTHS"] == python["SENSOR_WIDTHS"]


# Earth constants written as literals instead of the generated names.
_EARTH_LITERAL = re.compile(
    r"(?<![\w.])(?:6_?378_?137(?:\.0*)?(?![\d_])|6378\.137|6_?378_?136\.3|3\.986004415e14"
    r"|3\.986004418e14|298\.257223563|7\.292115e-0?5)"
)
_EARTH_GENERATED = {
    "shared/_runtime_spec.py",
    "cpp/helpers/earth_constants.hpp",
    "rust/helpers/earth_constants.rs",
    "cpp/hardware/OBC_subsystem/condition_codes.hpp",
    "rust/hardware/OBC_subsystem/condition_codes.rs",
}


def _earth_literal_uses(root: Path) -> list[str]:
    found: list[str] = []
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root).as_posix()
        if (
            path.suffix not in {".py", ".cpp", ".hpp", ".rs"}
            or relative in _EARTH_GENERATED
            or "viewer" in path.parts
            or "target" in path.parts
        ):
            continue
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            code = re.sub(r"(#|//).*", "", line)
            if _EARTH_LITERAL.search(code):
                found.append(f"{relative}:{number}: {line.strip()}")
    return found


def test_backends_use_generated_earth_constants():
    """Fail when an Earth constant literal reappears outside the generated tables."""
    assert _earth_literal_uses(_GENERATED) == []


def test_earth_literal_scan_flags_each_form(tmp_path: Path) -> None:
    samples = {
        "python/a.py": "R = 6378137.0\nMU = 3.986004415e14  # comment 6378137.0\n",
        "cpp/b.cpp": "// 6378137.0 m\nconst double w = 7.292115e-5;\n",
        "rust/c.rs": "let a = 6_378_137.;\nlet f = 1.0 / 298.257223563;\nlet x = 16378137.0;\n",
    }
    for name, text in samples.items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(text, encoding="utf-8")
    lines = [hit.split(": ", 1)[0] for hit in _earth_literal_uses(tmp_path)]
    assert lines == ["cpp/b.cpp:2", "python/a.py:1", "python/a.py:2", "rust/c.rs:1", "rust/c.rs:2"]
