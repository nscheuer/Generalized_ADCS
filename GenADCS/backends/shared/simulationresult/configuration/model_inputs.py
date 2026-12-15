"""Run configuration for the hardware assumed by the flight software.

A model reference indexes the run's plants followed by any extra model
satellites. This keeps a shared model shared and a plant reference distinct
from a separate but equal model. None means the estimator should use truth.
"""

from __future__ import annotations

from GenADCS.backends.shared.validation import run_estimators

from . import satellite_codec, tree
from .codecs import CodecError, NotStoredError


def materialize(arguments: dict) -> None:
    """Make one-shot inputs available to both recording and integration."""
    models = arguments.get("model_satellites")
    if models is not None and not hasattr(models, "adcs"):
        arguments["model_satellites"] = list(models)
    overrides = arguments.get("estimator_models")
    if overrides is not None:
        items = overrides.items() if hasattr(overrides, "items") else overrides
        try:
            arguments["estimator_models"] = [(estimator, model) for estimator, model in items]
        except (TypeError, ValueError) as exc:
            raise TypeError("estimator_models must be a mapping or (estimator, model satellite) pairs") from exc


def encode(arguments: dict, plants: list, backend: str) -> dict | None:
    """Save model arguments and bind each override to its estimator table slot."""
    default = arguments.get("model_satellite")
    overrides = arguments.get("estimator_models")
    fleet = arguments.get("model_satellites")
    if default is None and overrides is None and fleet is None:
        return None
    hardware = []
    indices: dict[int, int] = {}
    # Equal but distinct hardware must remain independently editable.
    plant_indices = [indices.setdefault(id(plant), i) for i, plant in enumerate(plants)]

    def reference(model):
        if model is None:
            return None
        if id(model) not in indices:
            indices[id(model)] = len(plants) + len(hardware)
            try:
                hardware.append(satellite_codec.encode_satellite(model, backend))
            except NotStoredError as exc:
                raise NotStoredError(f"the model satellite cannot be stored: {exc}") from exc
        return indices[id(model)]

    block = {"hardware": hardware}
    if fleet is not None:
        if len(indices) != len(plants):
            block["plant_indices"] = plant_indices
        block["model_satellites"] = [reference(m) for m in fleet] if isinstance(fleet, list) else reference(fleet)
        return block

    block["model_satellite"] = reference(default)
    entries = None
    if overrides is not None:
        estimators = run_estimators(plants[0].adcs)
        slots = {id(estimator): i for i, estimator in enumerate(estimators)}
        entries = []
        for estimator, model in overrides:
            if id(estimator) not in slots:
                # The simulation reports an invalid argument in its usual validation.
                raise NotStoredError("the model satellite override names an unknown estimator")
            entries.append({"index": slots[id(estimator)], "model": reference(model)})
    block["estimator_models"] = entries
    return block


def restore_shared_plants(block: dict, configs: list, plants: list) -> None:
    """Restore repeated fleet objects before resolving indices into the plant list."""
    if not isinstance(block, dict) or "plant_indices" not in block:
        return
    refs = block["plant_indices"]
    if not isinstance(refs, list) or len(refs) != len(plants):
        raise CodecError("invalid plant reference count")
    for i, ref in enumerate(refs):
        if type(ref) is not int or not 0 <= ref <= i or refs[ref] != ref:
            raise CodecError("invalid plant reference")
        if ref != i:
            # The extra residual_dipole record is sampled per spacecraft.
            if _initial_hardware(configs[i]) != _initial_hardware(configs[ref]):
                raise CodecError("shared plant reference has inconsistent hardware")
            plants[i] = plants[ref]


def _initial_hardware(config: dict) -> str:
    return tree.canonical({k: v for k, v in config.items() if k != "residual_dipole"})


def decode(block: dict, plants: list, backend: str, constellation: bool, n_states: int) -> dict:
    """Rebind each estimator slot to the actual object on the rebuilt satellite."""
    keys = {"model_satellites"} if constellation else {"model_satellite", "estimator_models"}
    if constellation and isinstance(block, dict) and "plant_indices" in block:
        keys.add("plant_indices")
    if not isinstance(block, dict) or set(block) != keys | {"hardware"} or not isinstance(block["hardware"], list):
        raise CodecError("invalid model satellite configuration")
    models = plants + [satellite_codec.decode_satellite(item, backend) for item in block["hardware"]]

    def resolve(index):
        if index is None:
            return None
        if type(index) is not int or not 0 <= index < len(models):
            raise CodecError("invalid model satellite reference")
        return models[index]

    if constellation:
        refs = block["model_satellites"]
        if isinstance(refs, list):
            if len(refs) != n_states:
                raise CodecError("model satellite count differs from the number of states")
            return {"model_satellites": [resolve(ref) for ref in refs]}
        return {"model_satellites": resolve(refs)}

    result = {"model_satellite": resolve(block["model_satellite"])}
    entries = block["estimator_models"]
    if entries is not None:
        if not isinstance(entries, list):
            raise CodecError("invalid estimator model list")
        estimators = run_estimators(plants[0].adcs)
        used = set()
        pairs = []
        for entry in entries:
            if not isinstance(entry, dict) or set(entry) != {"index", "model"}:
                raise CodecError("invalid estimator model entry")
            slot = entry["index"]
            if type(slot) is not int or not 0 <= slot < len(estimators) or slot in used:
                raise CodecError("invalid or duplicate estimator model index")
            used.add(slot)
            pairs.append((estimators[slot], resolve(entry["model"])))
        result["estimator_models"] = pairs
    return result
