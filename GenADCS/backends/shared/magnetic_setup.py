"""Validate magnetic model selection before entering a compiled integrator."""

import sys
from typing import Any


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
    if cls.__name__ not in ("IGRF14", "CHAOS8", "WMM") or not any(
        getattr(
            sys.modules.get(f"GenADCS.backends.{name}.environment"), cls.__name__, None
        )
        is cls
        for name in backends
    ):
        raise ValueError("environment.magnetic_field must be IGRF14, CHAOS8 or WMM")
