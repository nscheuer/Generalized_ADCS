"""ADCS classes are importable from the ``GenADCS`` package top level."""

from __future__ import annotations

import sys

import GenADCS
from GenADCS.backends.python.hardware.ADCS_subsystem import (
    controllers,
    estimator,
    goals,
    sensors,
)


def _public_classes(module) -> list[str]:
    return [name for name in module.__all__ if name[:1].isupper()]


def test_adcs_classes_are_top_level_exports() -> None:
    for module in (controllers, estimator, sensors, goals):
        names = _public_classes(module)
        assert names, module.__name__
        for name in names:
            assert getattr(GenADCS, name) is getattr(module, name), name
            assert name in GenADCS.__all__, name


def test_top_level_exports_are_unique_and_resolve() -> None:
    assert len(GenADCS.__all__) == len(set(GenADCS.__all__))
    for name in GenADCS.__all__:
        assert hasattr(GenADCS, name), name


def test_random_circular_orbital_state_is_exported() -> None:
    from GenADCS.backends.shared.orbit_factory import random_circular_orbital_state

    assert GenADCS.random_circular_orbital_state is random_circular_orbital_state
    assert "random_circular_orbital_state" in GenADCS.__all__


def test_no_module_aliases_are_installed() -> None:
    for alias in ("GenADCS.controllers", "GenADCS.estimators", "GenADCS.sensors", "GenADCS.goals"):
        assert alias not in sys.modules
