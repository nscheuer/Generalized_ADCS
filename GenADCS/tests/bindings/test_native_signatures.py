"""Every C++ and Rust binding must show its argument names in its signature."""

from __future__ import annotations

import inspect
import re
from collections.abc import Iterable, Iterator
from importlib import import_module
from importlib.machinery import EXTENSION_SUFFIXES
from pathlib import Path
from types import ModuleType
from typing import Any, cast

import pytest

import GenADCS.backends

BACKENDS = Path(GenADCS.backends.__file__).parent

# pybind11 writes ``arg0`` for an argument without ``py::arg``. A leading
# underscore is a Rust parameter that the binding does not use.
PLACEHOLDER = re.compile(r"arg\d+|_\w*")
# OrbitalState takes these two names in the Python backend as well.
PRIVATE_BY_DESIGN = frozenset({"_position", "_velocity"})
PYBIND_ARGUMENT = re.compile(r"(?:\(|, )\*{0,2}(\w+)(?=: |[,)])")

# Rust bindings that still fail, as (module, name). Fix the binding and delete
# its entry: the test fails for an entry that passes, so this list only shrinks.
RUST_KNOWN: frozenset[tuple[str, str]] = frozenset(
    {
        ("environment.magnetic_field_model._magnetic_field_model", "MagneticFieldModel.field"),
        (
            "environment.magnetic_field_model._magnetic_field_model",
            "MagneticFieldModel.field_and_rate_inertial_tesla",
        ),
        (
            "environment.magnetic_field_model._magnetic_field_model",
            "MagneticFieldModel.field_inertial_tesla",
        ),
        ("hardware.ADCS_subsystem._subsystem", "AttitudeController.validate_sensors"),
        ("hardware.ADCS_subsystem._subsystem", "NoController.validate_sensors"),
    }
)


def extension_modules(backend: str) -> list[str]:
    """Return the built extension modules of one backend, relative to its package."""
    root = BACKENDS / backend
    found: set[str] = set()
    for suffix in EXTENSION_SUFFIXES:
        for path in root.rglob(f"*{suffix}"):
            relative = path.relative_to(root)
            # Cargo keeps its own libraries under target/.
            if "target" not in relative.parts:
                stem = path.name.removesuffix(suffix).partition(".")[0]
                found.add(".".join((*relative.parent.parts, stem)))
    return sorted(found)


def built(backend: str) -> list[Any]:
    """Parametrize over the built modules, or skip when the backend is not built."""
    reason = f"the {backend} extensions are not built"
    return extension_modules(backend) or [pytest.param("", marks=pytest.mark.skip(reason=reason))]


def members(owner: Any, prefix: str, seen: set[int]) -> Iterator[tuple[str, Any]]:
    """Yield each function, class and method below a module or class.

    Private helpers are included because the wrapper modules call them. Special
    methods are not, because Python calls those by position.
    """
    attributes = cast(dict[str, Any], vars(owner))
    for key in sorted(attributes):
        value = attributes[key]
        if isinstance(value, ModuleType):
            if value.__name__.startswith(owner.__name__ + ".") and id(value) not in seen:
                seen.add(id(value))
                yield from members(value, f"{prefix}{key}.", seen)
        elif isinstance(value, type):
            yield prefix + key, value
            if id(value) not in seen:
                seen.add(id(value))
                yield from members(value, f"{prefix}{key}.", seen)
        elif isinstance(value, (staticmethod, classmethod)):
            yield prefix + key, cast(Any, value).__func__
        elif callable(value) and not key.startswith(("__", "_pybind11_")):
            yield prefix + key, value


def placeholder(arguments: Iterable[str]) -> str | None:
    for argument in arguments:
        if PLACEHOLDER.fullmatch(argument) and argument not in PRIVATE_BY_DESIGN:
            return f"shows the placeholder {argument}"
    return None


def inspect_problem(value: Any) -> str | None:
    """PyO3 gives inspect a text signature for functions, methods and #[new]."""
    try:
        parameters = inspect.signature(value).parameters
    except (TypeError, ValueError):
        if isinstance(value, type):
            try:
                value()
            except TypeError as error:
                if "No constructor defined" in str(error):
                    return None
        return "shows no signature"
    return placeholder(parameters)


def pybind_problem(value: Any) -> str | None:
    """pybind11 writes each overload's signature in the docstring."""
    if inspect.isfunction(value):
        return inspect_problem(value)  # a Python function set on a bound class
    if isinstance(value, type):
        value = vars(value).get("__init__")
        if not (getattr(value, "__doc__", None) or "").startswith("__init__("):
            return None  # the class has no constructor
    name = re.escape(value.__name__)
    signatures = re.findall(rf"^(?:\d+\. )?{name}\((.*)$", value.__doc__ or "", re.MULTILINE)
    if not signatures:
        return "shows no signature"
    for signature in signatures:
        problem = placeholder(PYBIND_ARGUMENT.findall("(" + signature.rpartition(" -> ")[0]))
        if problem is not None:
            return problem
    return None


def problems(backend: str, module: str) -> dict[str, str]:
    """Return {name: what is wrong} for the bindings of one extension module."""
    api = import_module(f"GenADCS.backends.{backend}.{module}")
    check = pybind_problem if backend == "cpp" else inspect_problem
    result: dict[str, str] = {}
    for name, value in members(api, "", {id(api)}):
        problem = check(value)
        if problem is not None:
            result[name] = problem
    return result


@pytest.mark.parametrize("module", built("cpp"))
def test_cpp_signatures_name_every_argument(module: str) -> None:
    assert problems("cpp", module) == {}


@pytest.mark.parametrize("module", built("rust"))
def test_rust_signatures_name_every_argument(module: str) -> None:
    found = {(module, name) for name in problems("rust", module)}
    known = {entry for entry in RUST_KNOWN if entry[0] == module}
    assert found - known == set(), "new Rust bindings without readable argument names"
    assert known - found == set(), "these now pass: delete them from RUST_KNOWN"


def test_rust_known_entries_name_built_modules() -> None:
    modules = extension_modules("rust")
    if not modules:
        pytest.skip("the rust extensions are not built")
    assert {module for module, _ in RUST_KNOWN} <= set(modules)
