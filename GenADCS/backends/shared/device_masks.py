"""Device keys of ``sensors={...}`` and ``actuators={...}`` masks, resolved once.

An ADCS mode, an OBC mode binding and a ``Telecommand`` switch devices with a
dict whose keys name the devices. Every backend resolves those keys here, so a
key means the same devices on Python, C++ and Rust. Whole-inventory wildcards
are harmless on an empty inventory. Other keys must match at least one device
or they raise ``ValueError``.

A sensor key is one of

- the sensor object itself,
- a sensor class (every sensor of that class),
- an integer index into ``ADCSSubsystem.sensors``,
- a string: ``"*"``, ``"all"`` or ``"sensors"`` (every sensor), a class name,
  or the ``name`` of a device.

An actuator key is one of

- a ``("reaction_wheel", i)``, ``("magnetorquer", i)`` or ``("thruster", i)``
  tuple,
- an actuator class,
- a string: ``"*"``, ``"all"`` or ``"actuators"``, a group
  (``"reaction_wheels"``, ``"magnetorquers"``, ``"thrusters"``), a class name,
  or the ``name`` of a device,
- the actuator object itself, where it is hashable. The built-in
  ``ReactionWheel``, ``Magnetorquer`` and ``Thruster`` compare by value and are
  not hashable, so they cannot be dict keys.

A bare integer is not an actuator key, because it does not say which list it
indexes. Keys apply in dict order, so a later key overrides an earlier one.

The Python backend uses the resolved ``-1``/``0``/``1`` masks directly. The
compiled backends receive the same masks as dicts keyed by one canonical name
per device (``DeviceMaskResolver``), which their parsers match exactly.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

_SENSOR_GROUPS = ("*", "all", "sensors")
_ACTUATOR_GROUPS = ("*", "all", "actuators")
# (tuple-key kind and canonical-name prefix, group names)
_ACTUATORS = (
    ("reaction_wheel", (*_ACTUATOR_GROUPS, "reaction_wheels", "ReactionWheel")),
    ("magnetorquer", (*_ACTUATOR_GROUPS, "magnetorquers", "Magnetorquer")),
    ("thruster", (*_ACTUATOR_GROUPS, "thrusters", "Thruster")),
)


def _is_index(key: object) -> bool:
    return isinstance(key, (int, np.integer)) and not isinstance(key, (bool, np.bool_))


def _matches_device(key: object, idx: int, device: object, groups: tuple[str, ...]) -> bool:
    if key is device:
        return True
    if isinstance(key, type):
        # The class name also matches, so a class of one backend names the
        # same device built with another backend's class.
        return isinstance(device, key) or key.__name__ == type(device).__name__
    if _is_index(key):
        return int(key) == idx  # type: ignore[call-overload]
    if isinstance(key, str):
        if key in groups or key == type(device).__name__:
            return True
        name = getattr(device, "name", None)
        return name is not None and key == name
    return False


def _items(spec: object, what: str) -> list[tuple[object, bool]]:
    if not isinstance(spec, Mapping):
        raise TypeError(f"{what} mask in state machine must be a dict, got {type(spec).__name__}")
    return [(key, bool(value)) for key, value in spec.items()]


def resolve_sensor_mask(spec: Mapping[object, Any] | None, sensors: Sequence[object]) -> list[int]:
    """One entry per sensor: ``-1`` unchanged, ``0`` off, ``1`` on."""
    mask = [-1] * len(sensors)
    if not spec:
        return mask
    for key, value in _items(spec, "sensor"):
        matched = isinstance(key, str) and key in _SENSOR_GROUPS
        for i, sensor in enumerate(sensors):
            if _matches_device(key, i, sensor, _SENSOR_GROUPS):
                mask[i] = int(value)
                matched = True
        if not matched:
            raise ValueError(f"unknown sensor reference in state machine: {key!r}")
    return mask


def resolve_actuator_masks(
    spec: Mapping[object, Any] | None,
    reaction_wheels: Sequence[object],
    magnetorquers: Sequence[object],
    thrusters: Sequence[object] = (),
    *,
    strict: bool = True,
) -> tuple[list[int], list[int], list[int]]:
    """``(reaction wheel, magnetorquer, thruster)`` masks: ``-1`` unchanged, ``0`` off, ``1`` on.

    With ``strict`` a non-wildcard key that names no actuator raises ``ValueError``.
    """
    devices = (reaction_wheels, magnetorquers, thrusters)
    masks = tuple([-1] * len(group) for group in devices)
    if not spec:
        return masks  # type: ignore[return-value]
    for key, value in _items(spec, "actuator"):
        matched = isinstance(key, str) and key in _ACTUATOR_GROUPS
        for (kind, groups), group, mask in zip(_ACTUATORS, devices, masks):
            for i, device in enumerate(group):
                if isinstance(key, tuple):
                    hit = len(key) == 2 and key[0] == kind and _is_index(key[1]) and int(key[1]) == i
                else:
                    hit = not _is_index(key) and _matches_device(key, i, device, groups)
                if hit:
                    mask[i] = int(value)
                    matched = True
        if strict and not matched:
            raise ValueError(f"unknown actuator reference in state machine: {key!r}")
    return masks  # type: ignore[return-value]


def wildcard_enabled_thrusters(
    spec: Mapping[object, Any] | None, thrusters: Sequence[object]
) -> list[int]:
    """Find thrusters whose final on command comes from an all-actuator key."""
    if not thrusters or not spec:
        return []
    items = _items(spec, "actuator")
    for index in range(len(items) - 1, -1, -1):
        key, enabled = items[index]
        if not isinstance(key, str) or key not in _ACTUATOR_GROUPS:
            continue
        if not enabled:
            return []
        # Any later explicit instruction takes ownership of its thrusters.
        later = dict(items[index + 1 :])
        mask = resolve_actuator_masks(later, (), (), thrusters, strict=False)[2]
        return [i for i, value in enumerate(mask) if value == -1]
    return []


def _names(prefix: str, count: int) -> tuple[str, ...]:
    return tuple(f"{prefix}[{i}]" for i in range(count))


class DeviceMaskResolver:
    """Masks of one ``ADCSSubsystem`` in the form the compiled backends parse.

    Each device gets one canonical name (``"sensor[0]"``,
    ``"reaction_wheel[2]"``, ...). ``sensors(spec)`` and ``actuators(spec)``
    turn a user's mask into a dict keyed by those names, holding only the
    devices the mask switches. ``None`` stays ``None`` (no mask given).

    ``adcs.source_sensors``, when present, is the user's sensor list: a
    backend that converts sensors to its own classes keeps it there so object
    and class keys still resolve.
    """

    def __init__(self, adcs: object) -> None:
        def devices(attr: str) -> tuple[object, ...]:
            value = getattr(adcs, attr, None)
            return () if value is None else tuple(value)

        source = getattr(adcs, "source_sensors", None)
        self._sensors = devices("sensors") if source is None else tuple(source)
        self._actuators = (devices("reaction_wheels"), devices("magnetorquers"), devices("thrusters"))
        self.sensor_names = _names("sensor", len(self._sensors))
        self.reaction_wheel_names = _names("reaction_wheel", len(self._actuators[0]))
        self.magnetorquer_names = _names("magnetorquer", len(self._actuators[1]))
        self.thruster_names = _names("thruster", len(self._actuators[2]))

    def sensors(self, spec: Mapping[object, Any] | None) -> dict[str, bool] | None:
        if spec is None:
            return None
        mask = resolve_sensor_mask(spec, self._sensors)
        return {name: bool(code) for name, code in zip(self.sensor_names, mask) if code >= 0}

    def actuators(self, spec: Mapping[object, Any] | None) -> dict[str, bool] | None:
        if spec is None:
            return None
        masks = resolve_actuator_masks(spec, *self._actuators)
        names = (self.reaction_wheel_names, self.magnetorquer_names, self.thruster_names)
        return {
            name: bool(code)
            for group, mask in zip(names, masks)
            for name, code in zip(group, mask)
            if code >= 0
        }
