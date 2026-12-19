"""Bind estimator-specific hardware to Monte Carlo design slots before drawing."""

from __future__ import annotations

from typing import Any, NamedTuple

from .montecarlo_model import _fixed_model, with_model_dipole
from .validation import member_estimator_models, predicts_fixed_dipole, resolve_estimator_models


class Override(NamedTuple):
    """A filter may be shared by the subsystem and several named ADCS modes."""

    slots: tuple[str | None, ...]
    kind: str
    model: Any
    design_moment: Any


def estimator_slots(satellite: Any) -> dict[str | None, Any]:
    """Bind the subsystem (None) and named ADCS modes to their estimator objects."""
    adcs = satellite.adcs
    slots: dict[str | None, Any] = {None: getattr(adcs, "estimator", None)}
    machine = getattr(adcs, "state_machine", None)
    for mode in getattr(machine, "modes", ()) or ():
        slots[mode.name] = getattr(mode, "estimator", None)
    return slots


def prepare_overrides(
    satellites: list, dynamics: list, configs: list, overrides: Any, backend: str
) -> tuple[tuple[Override, ...], ...]:
    """Check membership by identity before copies, prior draws or process serialization."""
    if overrides is None:
        return ()
    members = member_estimator_models(overrides, len(satellites))
    plans = []
    for sat, dyn, cfg, pairs in zip(satellites, dynamics, configs, members, strict=True):
        resolve_estimator_models(sat, estimator_models=pairs, backend=backend)
        slots = estimator_slots(sat)
        plan = []
        for estimator, model in pairs:
            names = tuple(name for name, entry in slots.items() if entry is estimator)
            # As for simulate(), a named None selects the physical hardware.
            fixed = None if model is None else _fixed_model(sat, dyn, cfg, model)
            # A hardware calibration does not disclose the drawn dynamics.
            moment = None
            if model is None and predicts_fixed_dipole(estimator):
                moment = with_model_dipole(sat, dyn).model_residual_dipole
            plan.append(Override(names, type(estimator).__name__, fixed, moment))
        plans.append(tuple(plan))
    return tuple(plans) if any(plans) else ()


def _member_pairs(plan: tuple[Override, ...], satellite: Any) -> list:
    """Rebind to this draw's objects and reject a changed or ambiguous assignment."""
    slots = estimator_slots(satellite)
    pairs = []
    for entry in plan:
        # A prior draw can replace the subsystem estimator but keep a mode
        # that originally referred to the same filter. Cover both copies.
        for slot in entry.slots:
            estimator = slots.get(slot)
            if estimator is None or type(estimator).__name__ != entry.kind:
                raise ValueError(f"estimator_models target changed in ADCS slot {slot!r}")
            if any(item is estimator and name not in entry.slots for name, item in slots.items()):
                raise ValueError(
                    "estimator_models target now also belongs to a different ADCS slot"
                )
            if any(item is estimator for item, _ in pairs):
                continue
            model = entry.model
            if entry.design_moment is not None:
                model = with_model_dipole(satellite, entry.design_moment)
            pairs.append((estimator, model))
    return pairs


def override_arguments(plans: tuple, satellites: Any, fleet: bool) -> dict:
    if not plans:
        return {}
    if not fleet:
        return {"estimator_models": _member_pairs(plans[0], satellites)}
    return {
        "estimator_models": [
            _member_pairs(plan, sat) for plan, sat in zip(plans, satellites, strict=True)
        ]
    }
