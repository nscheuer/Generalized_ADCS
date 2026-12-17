"""Keep independent references optional locally and mandatory in integration CI."""

import os
from importlib import import_module
from types import ModuleType

import pytest


def import_oracle(name: str) -> ModuleType:
    if os.environ.get("GENADCS_REQUIRE_ORACLES") != "1":
        return pytest.importorskip(name)
    try:
        return import_module(name)
    except ImportError as exc:
        pytest.fail(f"Cannot import required reference {name}. Install .[test-oracles]. {exc}")
