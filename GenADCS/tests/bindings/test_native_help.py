"""Every C++ and Rust binding must explain itself in help(), not only show a signature.

A class, a constructor, a method or a function passes when its docstring has at
least one line that is neither a generated signature nor Python's generic text.
Properties are not checked: most are plain values that are named after what
they hold.
"""

from __future__ import annotations

import re
from importlib import import_module
from typing import Any

import pytest

from GenADCS.tests.bindings.native_help_known import CPP_KNOWN, RUST_KNOWN, SENSORS_PENDING
from GenADCS.tests.bindings.test_native_signatures import built, extension_modules, members

# pybind11 writes "Overloaded function." above the overloads. Python writes the
# other two for a class without its own constructor text.
GENERIC = ("Overloaded function.", "Initialize self.", "Create and return a new object.")


def explanation(value: Any) -> list[str]:
    """Return the docstring lines that are left without signatures and generic text."""
    name = re.escape(getattr(value, "__name__", ""))
    signature = re.compile(rf"(?:\d+\. )?{name}\(")
    text = getattr(value, "__doc__", None)
    lines = [line.strip() for line in (text if isinstance(text, str) else "").splitlines()]
    return [
        line
        for line in lines
        if line and not signature.match(line) and not line.startswith(GENERIC)
    ]


def unexplained(backend: str, module: str) -> set[str]:
    """Return the bindings of one extension module that have no explanatory line.

    pybind11 gives a constructor its own docstring, so it is listed as
    ``Class.__init__``. PyO3 shows the ``///`` text of a class for the class and
    its ``#[new]`` alike, so a Rust class is one entry.
    """
    api = import_module(f"GenADCS.backends.{backend}.{module}")
    result: set[str] = set()
    for name, value in members(api, "", {id(api)}):
        if not explanation(value):
            result.add(name)
        if backend == "cpp" and isinstance(value, type):
            constructor = vars(value).get("__init__")
            bound = (getattr(constructor, "__doc__", None) or "").startswith("__init__(")
            if bound and not explanation(constructor):
                result.add(name + ".__init__")
    return result


def check(backend: str, module: str, known: dict[str, frozenset[str]]) -> None:
    found = unexplained(backend, module)
    listed = known.get(module, frozenset())
    pending = SENSORS_PENDING.get(backend, {}).get(module, frozenset())
    assert found - listed - pending == set(), "bindings without help text"
    assert listed - found == set(), "these now have help text: delete them from the known list"


@pytest.mark.parametrize("module", built("cpp"))
def test_cpp_bindings_have_help_text(module: str) -> None:
    check("cpp", module, CPP_KNOWN)


@pytest.mark.parametrize("module", built("rust"))
def test_rust_bindings_have_help_text(module: str) -> None:
    check("rust", module, RUST_KNOWN)


@pytest.mark.parametrize("backend", ["cpp", "rust"])
def test_known_entries_name_built_modules(backend: str) -> None:
    modules = extension_modules(backend)
    if not modules:
        pytest.skip(f"the {backend} extensions are not built")
    known = CPP_KNOWN if backend == "cpp" else RUST_KNOWN
    assert set(known) | set(SENSORS_PENDING.get(backend, {})) <= set(modules)
