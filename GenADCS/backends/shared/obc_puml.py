"""PlantUML (.puml) state-diagram exporter for OBC state machines."""

from __future__ import annotations

from pathlib import Path
from typing import Any


def format_trigger(trigger: Any) -> str:
    """Return a concise human-readable label for an OBC transition trigger."""
    name = type(trigger).__name__
    if name == "Telecommand":
        return f"TC: {trigger.command}"
    if name == "After":
        return f"after {trigger.duration:g}s"
    if name == "Completion":
        return "completion"
    if name == "FDIRTriggered":
        mon = getattr(trigger, "monitor", None)
        return f"FDIR({mon})" if mon else "FDIR"
    if name == "InFOV":
        prefix = "~" if getattr(trigger, "negate", False) else ""
        return f"{prefix}InFOV({trigger.lat:.2f}, {trigger.lon:.2f}, {trigger.max_off_nadir_deg:g}deg)"
    if name == "InEclipse":
        return "~InEclipse" if getattr(trigger, "negate", False) else "InEclipse"
    if name in ("EstimatorValid", "EstimatorFailed"):
        return ("~" if getattr(trigger, "negate", False) else "") + name
    if name == "GroundStationElevationAbove":
        prefix = "~" if getattr(trigger, "negate", False) else ""
        return f"{prefix}GSElev({trigger.lat:.2f}, {trigger.lon:.2f}, >= {trigger.min_el_deg:g}deg)"
    if name == "HoldFor":
        return f"hold({format_trigger(trigger.trigger)}, {trigger.duration:g}s)"
    if name == "MissionTimeAfter":
        return f"t >= {trigger.time_s:g}s"
    if name in ("SunAngleBelow", "SunAngleAbove"):
        deg = trigger.max_deg if name == "SunAngleBelow" else trigger.min_deg
        op = "<" if name == "SunAngleBelow" else ">"
        b = trigger.boresight
        return f"SunAngle({b[0]:g}, {b[1]:g}, {b[2]:g}) {op} {deg:g}deg"
    if name in ("AltitudeBelow", "AltitudeAbove"):
        op = "<" if name == "AltitudeBelow" else ">"
        return f"Alt {op} {trigger.alt_m:g}m"
    if name in ("WheelSaturationBelow", "WheelSaturationAbove"):
        op = "<" if name == "WheelSaturationBelow" else ">"
        return f"WheelSat {op} {trigger.fraction:g}"
    if name in (
        "RateBelow", "RateAbove",
        "ACEBelow", "ACEAbove",
        "WheelAbove", "WheelBelow",
        "CovarianceAbove", "CovarianceBelow",
        "RateErrorBelow", "RateErrorAbove",
    ):
        return f"{name}({trigger.threshold:g})"
    if name == "Unavailable":
        return f"Unavailable({format_trigger(trigger.trigger)})"
    if name == "Not":
        return f"!({format_trigger(trigger.trigger)})"
    if name == "And":
        return " && ".join(format_trigger(t) for t in trigger.triggers)
    if name == "Or":
        return " || ".join(f"({format_trigger(t)})" if type(t).__name__ == "And" else format_trigger(t) for t in trigger.triggers)
    return name


def _safe_id(path: str) -> str:
    return path.replace(".", "_").replace("*", "ALL")


def automatic_target(parent: Any, target: str) -> str:
    """Unqualified automatic targets prefer a sibling over a top-level mode."""
    if parent is not None and "." not in target and any(m.name == target for m in parent.submodes):
        return f"{parent.name}.{target}"
    return target


def _emit_mode(lines: list[str], mode: Any, prefix: str, indent: str, parent: Any = None) -> None:
    full = f"{prefix}.{mode.name}" if prefix else mode.name
    sid = _safe_id(full)
    submodes = list(getattr(mode, "submodes", ()) or ())
    bindings = dict(getattr(mode, "bindings", {}) or {})
    duration = getattr(mode, "duration", None)

    if submodes:
        lines.append(f'{indent}state "{mode.name}" as {sid} {{')
        init_sub = getattr(mode, "initial_submode", None) or submodes[0].name
        lines.append(f"{indent}  [*] --> {_safe_id(f'{full}.{init_sub}')}")
        for sub in submodes:
            _emit_mode(lines, sub, full, indent + "  ", mode)
        lines.append(f"{indent}}}")
    else:
        lines.append(f'{indent}state "{mode.name}" as {sid}')

    notes: list[str] = []
    if duration is not None:
        notes.append(f"duration: {duration:g}s")
    if "adcs" in bindings:
        notes.append(f"adcs: {bindings['adcs']}")
    if "goal" in bindings:
        notes.append(f"goal: {type(bindings['goal']).__name__}")
    for note in notes:
        lines.append(f"{indent}{sid} : {note}")

    auto_target = getattr(mode, "auto_target", None)
    if auto_target:
        target = automatic_target(parent, auto_target)
        lines.append(f"{indent}{sid} --> {_safe_id(target)} : completion")


def state_machine_to_puml(sm: Any, title: str | None = None) -> str:
    """Render an OBC ``StateMachine`` as a PlantUML state diagram."""
    lines = ["@startuml"]
    if title:
        lines.append(f"title {title}")
    lines.append(f"[*] --> {_safe_id(sm.initial)}")
    for mode in sm.modes:
        _emit_mode(lines, mode, "", "")
    for tr in sm.transitions:
        src = "[*]" if tr.source == "*" else _safe_id(tr.source)
        tgt = _safe_id(tr.target)
        label = format_trigger(tr.trigger)
        if tr.source == "*":
            # Wildcard transitions apply from any mode; represent as note/from-any
            for mode in sm.modes:
                lines.append(f"{_safe_id(mode.name)} --> {tgt} : {label}")
        else:
            lines.append(f"{src} --> {tgt} : {label}")
    lines.append("@enduml")
    return "\n".join(lines) + "\n"


def export_state_machine_puml(sm: Any, path: str | Path, title: str | None = None) -> Path:
    """Write an OBC ``StateMachine`` PlantUML diagram to ``path``."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(state_machine_to_puml(sm, title=title), encoding="utf-8")
    return out
