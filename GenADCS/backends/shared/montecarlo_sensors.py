"""Keep mission masks attached to the installed sensors after a bias draw."""

from dataclasses import replace
from typing import Any


def rebind_sensor_masks(satellite: Any, adcs_updates: dict[str, Any]) -> Any:
    """Retain mask order and replace only selectors that refer to a changed device."""
    before = satellite.adcs.sensors
    after = adcs_updates["sensors"]
    changed = {id(old) for old, new in zip(before, after, strict=True) if old is not new}
    if not changed:
        return satellite

    # A device installed at multiple indices can acquire different offsets.
    # Its original selector still addresses every one of those slots.
    replacements: dict[int, list[Any]] = {}
    for old, new in zip(before, after, strict=True):
        if id(old) in changed:
            replacements.setdefault(id(old), []).append(new)

    def mask(spec: Any) -> Any:
        if not spec or not any(id(key) in changed for key in spec):
            return spec
        return {
            sensor: enabled
            for key, enabled in spec.items()
            for sensor in replacements.get(id(key), (key,))
        }

    def with_sensors(obj: Any) -> Any:
        original = getattr(obj, "sensors", None)
        updated = mask(original)
        return obj if updated is original else replace(obj, sensors=updated)

    def obc_mode(mode: Any) -> Any:
        children = mode.submodes
        subs = tuple(obc_mode(child) for child in children)
        original = mode.bindings.get("sensors")
        updated = mask(original)
        if original is updated and all(a is b for a, b in zip(children, subs, strict=True)):
            return mode
        bindings = dict(mode.bindings)
        if original is not updated:
            bindings["sensors"] = updated
        return replace(mode, submodes=subs, bindings=bindings)

    sm = adcs_updates.get("state_machine", satellite.adcs.state_machine)
    if sm is not None:
        original_modes = sm.modes
        modes = [with_sensors(m) for m in original_modes]
        if any(a is not b for a, b in zip(original_modes, modes, strict=True)):
            adcs_updates["state_machine"] = replace(sm, modes=modes)

    obc = satellite.obc
    if obc is None or obc.state_machine is None:
        return satellite
    mission = obc.state_machine
    previous = mission.modes
    modes = [obc_mode(m) for m in previous]
    transitions = []
    changed_mission = any(a is not b for a, b in zip(previous, modes, strict=True))
    for tr in mission.transitions:
        original = tr.trigger
        trigger = with_sensors(original)
        if trigger is not original:
            tr = replace(tr, trigger=trigger)
            changed_mission = True
        transitions.append(tr)
    if not changed_mission:
        return satellite
    mission = replace(mission, modes=modes, transitions=transitions)
    return replace(satellite, obc=replace(obc, state_machine=mission))
