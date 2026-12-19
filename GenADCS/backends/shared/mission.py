"""Configuration shared by the Python, C++ and Rust mission bindings.

This code runs during setup. Each simulation compiles its own command table.
"""

from __future__ import annotations

import math
import sys
from collections.abc import Iterable, Mapping
from typing import Any

Command = tuple[float, str] | tuple[float, str, Any]


def trigger_kind(trigger: object) -> str:
    """Return the registered trigger name without loading optional extensions.

    A subclass can override the condition in Python. The compiled tables have
    no way to run that override, even when its name matches a built-in class.
    """
    cls = type(trigger)
    for backend in ("python", "cpp", "rust"):
        module = sys.modules.get(f"GenADCS.backends.{backend}.hardware.OBC_subsystem")
        if module is None or not isinstance(trigger, module.Trigger):
            continue
        if (
            cls is not module.Trigger
            and cls.__name__ in module.__all__
            and getattr(module, cls.__name__, None) is cls
        ):
            return cls.__name__
        raise NotImplementedError(f"Unsupported OBC trigger: {cls.__name__}")
    raise TypeError(f"Expected an OBC trigger, got {cls.__name__}")


class _Bindings(dict):
    """Read-only dictionary compatible with the native dict parsers and workers."""

    __slots__ = ()

    def _readonly(self, *args, **kwargs):
        raise TypeError("mission bindings are read-only; construct a new mode to change them")

    __setitem__ = __delitem__ = clear = pop = popitem = setdefault = update = __ior__ = _readonly

    def __reduce__(self):
        # Worker processes must rebuild the mapping without calling __setitem__.
        return freeze_mapping, (dict(self),)


def _freeze(value: Any) -> Any:
    # Copy containers, never the device objects used as keys or the goal objects.
    if isinstance(value, Mapping):
        return freeze_mapping(value)
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(item) for item in value)
    return value


def freeze_mapping(value: Mapping | None) -> dict:
    """Snapshot mode bindings, including nested sensor and actuator masks."""
    if value is None:
        return _Bindings()
    if not isinstance(value, Mapping):
        raise TypeError("mission bindings and device masks must be mappings")
    return _Bindings((key, _freeze(item)) for key, item in value.items())


def freeze_mask(value: Mapping | None) -> dict | None:
    """An omitted telecommand mask leaves the current hardware state alone."""
    return None if value is None else freeze_mapping(value)


def adcs_timeline(entries: Iterable | None) -> tuple:
    """The direct ADCS mode/goal table is part of the fixed state machine."""
    return () if entries is None else tuple(tuple(item) for item in entries)


def _command(entry: Command) -> Command:
    if not isinstance(entry, (tuple, list)) or len(entry) not in (2, 3):
        raise ValueError("timeline entries must be (time, command) or (time, command, goal)")
    t, name = entry[:2]
    if not math.isfinite(t) or t < 0.0:
        raise ValueError("timeline times must be finite and nonnegative")
    if not isinstance(name, str) or not name:
        raise ValueError("timeline telecommand names must be nonempty strings")
    # Use the command text, even when str(enum_member) would include the class name.
    name = str.__str__(name)
    return (float(t), name) if len(entry) == 2 else (float(t), name, entry[2])


class _CommandTimeline(list[Command]):
    """A validated, editable schedule for the next run, in insertion order."""

    def append(self, entry):
        super().append(_command(entry))

    def insert(self, index, entry):
        super().insert(index, _command(entry))

    def extend(self, entries):
        # Validate the complete edit before changing the schedule.
        super().extend([_command(item) for item in entries])

    def __setitem__(self, index, value):
        if isinstance(index, slice):
            super().__setitem__(index, [_command(item) for item in value])
        else:
            super().__setitem__(index, _command(value))

    def __iadd__(self, entries):
        # Augmented assignment would edit the list before attempting to
        # rebind a read-only property. Reject it before either step.
        raise TypeError("use timeline.extend(entries) to add telecommands")

    def __imul__(self, count):
        raise TypeError("use timeline[:] to replace scheduled telecommands")


def command_timeline(entries: Iterable[Command] | None = None) -> list[Command]:
    """Own an independent schedule, including when the constructor omitted it."""
    timeline = _CommandTimeline()
    if entries is not None:
        timeline.extend(entries)
    return timeline
