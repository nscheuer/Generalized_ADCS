"""Validate magnetic model selection before entering a compiled integrator."""

import sys
from typing import Any

from GenADCS.backends.shared._runtime_spec import (
    MAGNETIC_CHAOS8,
    MAGNETIC_IGRF14,
    MAGNETIC_NONE,
    MAGNETIC_WMM,
)

_UNKNOWN_MODEL = "environment.magnetic_field must be IGRF14, CHAOS8 or WMM"
# Class name of each built-in model and the kind the compiled code selects.
_MAGNETIC_KINDS = {
    "IGRF14": MAGNETIC_IGRF14,
    "CHAOS8": MAGNETIC_CHAOS8,
    "WMM": MAGNETIC_WMM,
}


def magnetic_kind(field: object | None) -> int:
    """Runtime kind of a magnetic model, by class name. No model gives the none kind."""
    if field is None:
        return MAGNETIC_NONE
    kind = _MAGNETIC_KINDS.get(type(field).__name__)
    if kind is None:
        raise ValueError(_UNKNOWN_MODEL)
    return kind


def check_magnetic_model(adcs: Any, field: object | None, *, native: bool) -> None:
    """Native runtimes also accept built-in models from the Python configuration."""
    if field is None:
        # A standalone step skips sensors. Each backend checks for a field
        # when it prepares a magnetometer for sampling.
        # An installed torquer can receive a command at any later step.
        if adcs.magnetorquers:
            raise ValueError(
                "magnetorquers require environment.magnetic_field (IGRF14, CHAOS8 or WMM)"
            )
        return

    # Python needs the actual coefficient arrays. Native code selects a
    # bundled model from the kind, so never match a user class by name alone.
    cls = type(field)
    backends = ("python", "cpp", "rust") if native else ("python",)
    if cls.__name__ not in _MAGNETIC_KINDS or not any(
        getattr(
            sys.modules.get(f"GenADCS.backends.{name}.environment"), cls.__name__, None
        )
        is cls
        for name in backends
    ):
        raise ValueError(_UNKNOWN_MODEL)
