"""Native readers still find every optional Python field they probe (issue #1072).

The C++ and Rust code that reads Python objects often asks ``hasattr`` first and
falls back to a default when the attribute is missing. If the Python field is
renamed, the native run quietly loses that feature. This test collects every
field name those probes use and checks that the Python side still defines it.

Pure source scan: no native build is needed.
"""

import ast
import re
from pathlib import Path

import GenADCS

BACKENDS = Path(GenADCS.__file__).parent / "backends"
NATIVE_SUFFIXES = (".cpp", ".hpp", ".h", ".rs")

# ``py::hasattr(obj, "name")`` (C++), ``obj.hasattr("name")`` (Rust), and the
# Rust helpers that wrap a probe: ``optional_attr(obj, "name")`` in
# simulate_py.rs and the ``optional("name")`` closure in sensor_py.rs.
PROBE = re.compile(
    r'\b(?:hasattr|optional_attr|optional)\s*\(\s*(?:[^()"]*?,\s*)?'
    r'"([A-Za-z_][A-Za-z0-9_]*)"\s*\)',
    re.DOTALL,
)

# Names the Python side never defines on purpose.
ALLOWED = {
    # C++ OrbitalState memo it sets on its own dynamic attributes (orbital_state_py.cpp).
    "_cached_python_positions",
    # Duck-typing probe for a NumPy array versus a nested list (control_loop_py.rs).
    "tolist",
}


def _native_probes() -> list[tuple[str, Path, int]]:
    probes: list[tuple[str, Path, int]] = []
    for path in sorted(BACKENDS.rglob("*")):
        if path.suffix not in NATIVE_SUFFIXES:
            continue
        text = path.read_text(encoding="utf-8")
        for match in PROBE.finditer(text):
            line = text.count("\n", 0, match.start()) + 1
            probes.append((match.group(1), path.relative_to(BACKENDS), line))
    return probes


def _class_body_names(node: ast.ClassDef) -> set[str]:
    names: set[str] = set()
    for statement in node.body:
        if isinstance(statement, ast.AnnAssign) and isinstance(statement.target, ast.Name):
            names.add(statement.target.id)
        elif isinstance(statement, ast.Assign):
            for target in statement.targets:
                if not isinstance(target, ast.Name):
                    continue
                names.add(target.id)
                if target.id == "__slots__":
                    names.update(
                        item.value
                        for item in ast.walk(statement.value)
                        if isinstance(item, ast.Constant) and isinstance(item.value, str)
                    )
        elif isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef)):
            names.add(statement.name)
    return names


def _python_names() -> set[str]:
    """Attribute names the Python backends define.

    Class-body fields, methods, properties and ``__slots__``; attribute
    assignments (``obj.name = ...``); ``setattr(obj, "name", ...)``; and
    ``SimpleNamespace(name=...)`` keywords, which build the runtime objects the
    native code reads.
    """
    names: set[str] = set()
    for path in BACKENDS.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef):
                names |= _class_body_names(node)
            elif isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Store):
                names.add(node.attr)
            elif isinstance(node, ast.Call):
                func = node.func
                called = func.id if isinstance(func, ast.Name) else getattr(func, "attr", None)
                if called == "setattr" and len(node.args) >= 2:
                    key = node.args[1]
                    if isinstance(key, ast.Constant) and isinstance(key.value, str):
                        names.add(key.value)
                elif called == "SimpleNamespace":
                    names.update(keyword.arg for keyword in node.keywords if keyword.arg)
    return names


def test_native_probes_are_found() -> None:
    probes = _native_probes()
    assert len(probes) > 50, "the probe pattern no longer matches the native sources"


def test_every_native_probe_names_a_python_field() -> None:
    defined = _python_names()
    missing = [
        f"{name!r} at GenADCS/backends/{path}:{line}"
        for name, path, line in _native_probes()
        if name not in defined and name not in ALLOWED
    ]
    assert not missing, (
        "Native code probes attributes the Python side no longer defines, so the "
        "native run silently uses its default:\n  " + "\n  ".join(missing)
    )


def test_allowlist_entries_are_still_probed() -> None:
    probed = {name for name, _, _ in _native_probes()}
    assert ALLOWED <= probed, f"stale allowlist entries: {sorted(ALLOWED - probed)}"
