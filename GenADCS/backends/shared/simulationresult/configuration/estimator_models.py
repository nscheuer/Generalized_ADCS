"""Replay per-filter model assignments (run configuration v4).

A model reference indexes the plants followed by extra hardware in order of
first use. Fixed moments refer back to their design hardware. Each estimator
is identified by its subsystem and named ADCS mode slots. A missing override
means inherit the controller model, while an explicit None means use the plant.
"""

from __future__ import annotations

from typing import Any

from ...estimator_overrides import estimator_slots
from ...montecarlo_model import SatelliteWithDipole, with_model_dipole
from ...validation import resolve_estimator_models, run_estimators
from . import satellite_codec
from .codecs import CodecError, NotStoredError


def materialize(overrides: Any, fleet: bool) -> list:
    """Consume each member, mapping and pair once for recording and integration."""

    def pairs(items):
        if items is None:
            return []
        if hasattr(items, "items"):
            items = items.items()
        try:
            return [(estimator, model) for estimator, model in items]
        except (TypeError, ValueError) as exc:
            raise TypeError(
                "estimator_models must be a mapping or (estimator, model satellite) pairs"
            ) from exc

    if not fleet:
        return pairs(overrides)
    if hasattr(overrides, "items"):
        raise TypeError("fleet estimator_models needs one mapping or None per member")
    return [pairs(member) for member in overrides]


def _bindings(plant):
    """Map every filter, including shared ones, to all its slots. None is the subsystem."""
    slots = estimator_slots(plant)
    for estimator in run_estimators(plant.adcs):
        names = [name for name, obj in slots.items() if obj is estimator]
        yield estimator, {"slots": names, "kind": type(estimator).__name__}


def encode(plants: list, defaults, overrides: list, backend: str, fleet: bool) -> dict:
    """Preserve shared objects and keep equal but distinct hardware independent."""
    if fleet and len(plants) not in (1, len(overrides)):
        raise NotStoredError("invalid number of estimator model overrides")
    hardware = []
    indices = {id(plant): i for i, plant in enumerate(plants)}
    wrappers = {}

    def reference(model, member=None):
        if model is None:
            return None
        # A fleet can repeat one design. Its separate member blocks become
        # independently editable on read, as in version 3.
        if member is not None and member < len(plants) and model is plants[member]:
            return member
        if isinstance(model, SatelliteWithDipole):
            design = reference(model.design_satellite, member)
            key = id(model), design
            if key not in wrappers:
                wrappers[key] = len(plants) + len(hardware)
                hardware.append({"design": design, "moment": model.model_residual_dipole.copy()})
            return wrappers[key]
        if id(model) not in indices:
            indices[id(model)] = len(plants) + len(hardware)
            try:
                hardware.append({"satellite": satellite_codec.encode_satellite(model, backend)})
            except NotStoredError as exc:
                raise NotStoredError(f"cannot save model satellite: {exc}") from exc
        return indices[id(model)]

    if fleet and isinstance(defaults, (list, tuple)):
        default = [reference(model, i) for i, model in enumerate(defaults)]
    elif (
        fleet
        and sum(plant is getattr(defaults, "design_satellite", defaults) for plant in plants) > 1
    ):
        # A broadcast model can also be the plant of several members. Their
        # recorded satellite blocks become independent when reconstructed.
        default = [reference(defaults, i) for i in range(len(plants))]
    else:
        default = reference(defaults)
    members = []
    for i, pairs in enumerate(overrides if fleet else [overrides]):
        plant = plants[0 if len(plants) == 1 else i]
        models = {id(estimator): model for estimator, model in pairs}
        rows = []
        for estimator, row in _bindings(plant):
            if id(estimator) in models:
                row["model"] = reference(models.pop(id(estimator)), i)
            else:
                row["inherit"] = True
            rows.append(row)
        if models:
            raise NotStoredError("model satellite override names an unknown estimator")
        members.append(rows)
    return {"hardware": hardware, "default": default, "members": members}


def restore(block, plants, backend, fleet, count, common):
    """Check references and all filter aliases before exposing the rebuilt inputs."""
    if not isinstance(block, dict) or set(block) != {"hardware", "default", "members"}:
        raise CodecError("invalid estimator model configuration")
    if len(plants) not in (1, count) or not isinstance(block["hardware"], list):
        raise CodecError("invalid estimator model hardware")
    models = list(plants)
    used = set()

    def resolve(index):
        if index is None:
            return None
        if type(index) is not int or not 0 <= index < len(models):
            raise CodecError("invalid estimator model reference")
        used.add(index)
        return models[index]

    for entry in block["hardware"]:
        if isinstance(entry, dict) and set(entry) == {"satellite"}:
            model = satellite_codec.decode_satellite(
                entry["satellite"], backend, default_backend=backend
            )
        elif isinstance(entry, dict) and set(entry) == {"design", "moment"}:
            design = resolve(entry["design"])
            if design is None or isinstance(design, SatelliteWithDipole):
                raise CodecError("invalid fixed dipole design reference")
            model = with_model_dipole(design, entry["moment"])
        else:
            raise CodecError("invalid estimator model hardware entry")
        models.append(model)

    defaults = block["default"]
    if fleet and isinstance(defaults, list):
        if len(defaults) != count:
            raise CodecError("missing fleet model satellite entries")
        default = [resolve(ref) for ref in defaults]
    else:
        default = resolve(defaults)
    if default is not None:
        common["model_satellites" if fleet else "model_satellite"] = default

    members = block["members"]
    if not isinstance(members, list) or len(members) != count:
        raise CodecError("invalid estimator model member count")
    overrides = []
    for i, rows in enumerate(members):
        plant = plants[0 if len(plants) == 1 else i]
        bindings = list(_bindings(plant))
        if not isinstance(rows, list) or len(rows) != len(bindings):
            raise CodecError("invalid estimator model slot count")
        pairs = []
        for row, (estimator, expected) in zip(rows, bindings, strict=True):
            if not isinstance(row, dict):
                raise CodecError("invalid estimator model entry")
            if row.get("slots") != expected["slots"] or row.get("kind") != expected["kind"]:
                raise CodecError("estimator model slots do not match the saved spacecraft")
            if set(row) == {"kind", "slots", "model"}:
                pairs.append((estimator, resolve(row["model"])))
            elif set(row) != {"kind", "slots", "inherit"} or row["inherit"] is not True:
                raise CodecError("missing or ambiguous estimator model selection")
        assumed = default[i] if isinstance(default, list) else default
        resolve_estimator_models(plant, assumed, pairs, backend)
        overrides.append(pairs)
    if not any(overrides) or not used.issuperset(range(len(plants), len(models))):
        raise CodecError("missing estimator model assignments")
    common["estimator_models"] = overrides if fleet else overrides[0]
