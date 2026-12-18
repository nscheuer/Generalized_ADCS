"""The configuration of one run, as a result holds it.

A run is the argument set of ``simulate()`` (or ``simulate_constellation()``).
Its configuration has two parts, both configuration trees (:mod:`.tree`):

* the run part, ``SimulationResult.configuration``: environment, dynamics,
  initial states, solver, results format, backend, seed and optional hardware models;
* one satellite block per satellite, ``SatelliteResult.satellite_config``:
  geometry, actuators, sensors, estimators, controller, state machines, OBC.

:func:`records_configuration` takes both when ``simulate()`` is entered, before
anything is integrated. :func:`inputs` rebuilds the argument set.
"""

from __future__ import annotations

import functools
import inspect
import threading
import warnings
from dataclasses import asdict, fields
from importlib.metadata import PackageNotFoundError, version
from typing import Any

from GenADCS.backends.shared.backend_names import normalize_backend
from GenADCS.backends.shared.onboard_inputs import (
    DEFAULT_INPUTS,
    LEGACY_INPUTS,
    OnboardInputs,
)

from . import codecs, satellite_codec
from .codecs import NotStoredError

__all__ = ["ConfigurationWarning", "NotStoredError", "inputs", "records_configuration", "rerun"]

# A v1 reader must reject a run with a separate hardware model. Otherwise it
# would silently substitute the plant while replaying it.
VERSION = 1
MODEL_VERSION = 2
# Readers without onboard input policies must refuse to replay them.
INPUTS_VERSION = 3
# Earlier readers would silently drop individual filter hardware assignments.
OVERRIDES_VERSION = 4
PARTS = ("environment", "dynamics", "states", "solver", "resultsformat")


class ConfigurationWarning(UserWarning):
    r"""``simulate()`` could not record its configuration for an unexpected reason."""


def _version() -> str:
    try:
        return version("GenADCS")
    except PackageNotFoundError:
        return "unknown"


def object_backend(environment, default: str) -> str:
    """The backend whose classes built ``environment`` (``default`` if unknown).

    ``GenADCS.simulate(..., backend="C")`` accepts Python objects, so the
    classes of a run and the backend that integrates it can differ.
    """
    module = type(environment).__module__
    for name, package in codecs._PACKAGES.items():
        if module.startswith(f"GenADCS.backends.{package}."):
            return name
    return default


def _as_list(value) -> list:
    return list(value) if isinstance(value, (list, tuple)) else [value]


def _header(backend: str, objects: str, constellation: bool, seed) -> dict:
    return {
        "version": VERSION,
        "genadcs_version": _version(),
        "backend": backend,
        "object_backend": objects,
        "constellation": bool(constellation),
        "seed": int(seed),
        "rerunnable": True,
    }


def encode_run(
    environment,
    dynamics,
    states,
    solver,
    backend="Python",
    resultsformat=None,
    seed=0,
    constellation=False,
    one_satellite=True,
    model_is_satellite=False,
) -> dict:
    """Return the run part of the configuration for one ``simulate`` argument set.

    ``model_is_satellite`` records a call with ``model_satellite=satellite``.
    """
    backend = normalize_backend(backend)
    block = _header(backend, object_backend(environment, backend), constellation, seed)
    block["one_satellite"] = bool(one_satellite)
    block["model_is_satellite"] = bool(model_is_satellite)
    block["explicit_dipoles"] = True
    block["environment"] = codecs.encode_environment(environment)
    block["dynamics"] = [codecs.encode_dynamics(d, environment) for d in _as_list(dynamics)]
    block["states"] = [codecs.encode_state(s, environment) for s in _as_list(states)]
    block["solver"] = codecs.encode_solver(solver, environment)
    block["resultsformat"] = codecs.encode_resultsformat(resultsformat)
    return block


def not_rerunnable(block: dict, reason: str) -> dict:
    """Mark ``block`` as not rerunnable for ``reason``."""
    block["rerunnable"] = False
    block["reason"] = str(reason)
    return block


def check(configuration: Any) -> dict:
    """Validate the version of the run part."""
    if not isinstance(configuration, dict):
        raise ValueError("this result holds no run configuration: it was not made by simulate(), "
                         "or its file was saved without one")
    version = configuration.get("version")
    if type(version) is not int or version not in (
        VERSION,
        MODEL_VERSION,
        INPUTS_VERSION,
        OVERRIDES_VERSION,
    ):
        raise ValueError(
            f"Unsupported run configuration version {configuration.get('version')!r}; "
            f"this GenADCS reads versions {VERSION}, {MODEL_VERSION}, {INPUTS_VERSION} and {OVERRIDES_VERSION}"
        )
    if ("estimator_models" in configuration) != (version == OVERRIDES_VERSION):
        raise NotStoredError("estimator model selection does not match the saved run version")
    if version == OVERRIDES_VERSION:
        legacy = ("model_satellite", "model_satellites", "model_is_satellite", "has_model_block")
        if (
            any(name in configuration for name in legacy)
            or configuration.get("explicit_dipoles") is not True
        ):
            raise NotStoredError("conflicting estimator model configuration")
    if version < INPUTS_VERSION and (
        "onboard_inputs" in configuration or "has_model_block" in configuration
    ):
        raise NotStoredError("source selection does not match the saved run version")
    return configuration


def _encode_models(models, plants, backend: str):
    """Preserve broadcasts, uncalibrated members and explicit references to the plant."""
    plants = _as_list(plants)
    indices = {id(plant): i for i, plant in enumerate(plants)}

    def encode(model, member=None):
        if model is None:
            return None
        # A repeated plant becomes one object per member on replay. Preserve
        # each own-plant reference, including inside a fixed dipole model.
        if member is not None and member < len(plants) and model is plants[member]:
            return {"plant_index": member}
        if id(model) in indices:
            return {"plant_index": indices[id(model)]}
        dipole = getattr(model, "model_residual_dipole", None)
        if dipole is not None:
            from GenADCS.backends.shared.montecarlo_model import with_model_dipole

            design = model.design_satellite
            return {
                "design_satellite": encode(design, member),
                "model_residual_dipole": with_model_dipole(design, dipole).model_residual_dipole,
            }
        try:
            return satellite_codec.encode_satellite(model, backend)
        except NotStoredError as exc:
            raise NotStoredError(f"cannot save model satellite: {exc}") from exc

    if isinstance(models, (list, tuple)):
        return [encode(model, i) for i, model in enumerate(models)]
    return encode(models)


def _restore_models(configuration, satellites, target, common) -> None:
    """Add the original model argument to the rebuilt call, including legacy calibration."""
    fleet = configuration["constellation"]
    name = "model_satellites" if fleet else "model_satellite"
    if configuration["version"] == VERSION:
        # Before the flag existed, a run always knew its plant's sensor calibration.
        if configuration.get("model_is_satellite", True):
            common[name] = satellites[0] if len(satellites) == 1 else satellites
        return

    def decode(entry):
        if not isinstance(entry, dict):
            raise NotStoredError("invalid model satellite configuration")
        if "design_satellite" in entry:
            from GenADCS.backends.shared.montecarlo_model import with_model_dipole

            design = decode(entry["design_satellite"])
            return with_model_dipole(design, entry.get("model_residual_dipole"))
        if "plant_index" in entry:
            index = entry["plant_index"]
            if type(index) is not int or not 0 <= index < len(satellites):
                raise NotStoredError("invalid model satellite reference")
            return satellites[index]
        return satellite_codec.decode_satellite(entry, target, default_backend=target)

    if configuration["version"] == INPUTS_VERSION:
        # Early v3 snapshots only stored this key when a model was present.
        expected = configuration.get("has_model_block", name in configuration)
        if expected is not (name in configuration):
            raise NotStoredError("inconsistent model satellite configuration")
        if not expected:
            return
    models = configuration.get(name)
    if fleet and isinstance(models, list):
        if len(models) != len(configuration["states"]):
            raise NotStoredError("missing model satellite entries for the constellation")
        common[name] = [None if entry is None else decode(entry) for entry in models]
    else:
        common[name] = decode(models)


def _restore_legacy_dipoles(satellites, dynamics, count, fleet, common):
    """Old fixed predictors inherited the recorded dynamics, even with a separate model."""
    from ...montecarlo_model import _hardware, _predicts_dipole, with_model_dipole

    key = "model_satellites" if fleet else "model_satellite"
    models = common.get(key)
    models = list(models) if isinstance(models, list) else [models] * count
    restored = False
    for i in range(count):
        sat = satellites[0 if len(satellites) == 1 else i]
        model = models[i]
        if hasattr(model, "model_residual_dipole") or not _predicts_dipole(sat):
            continue
        if model is None:
            model = _hardware(sat, calibrated=False)
        models[i] = with_model_dipole(model, dynamics[0 if len(dynamics) == 1 else i])
        restored = True
    if restored:
        warnings.warn(
            "Replaying legacy residual_dipole prediction with the saved dynamics moment.",
            ConfigurationWarning,
            stacklevel=3,
        )
        common[key] = models if fleet else models[0]


def _restore_onboard_inputs(configuration):
    """Reject incomplete source selections instead of inventing defaults."""
    value = configuration.get("onboard_inputs")
    keys = {field.name for field in fields(OnboardInputs)}

    def decode(entry):
        if not isinstance(entry, dict) or entry.keys() != keys:
            raise NotStoredError("invalid onboard_inputs configuration")
        try:
            return OnboardInputs(**entry)
        except (TypeError, ValueError) as exc:
            raise NotStoredError(f"invalid onboard_inputs configuration: {exc}") from exc

    if configuration["constellation"] and isinstance(value, list):
        if len(value) != len(configuration["states"]):
            raise NotStoredError("missing onboard_inputs for constellation members")
        return [decode(entry) for entry in value]
    return decode(value)


def inputs(result, backend: str | None = None) -> dict:
    """Rebuild the keyword arguments of the call that made ``result``."""
    configuration = check(result.configuration)
    missing = [part for part in PARTS if part not in configuration]
    if missing:
        raise NotStoredError(
            "this result does not hold its whole configuration: "
            + configuration.get("reason", f"{missing} are missing")
        )
    if backend is None:
        run_backend = normalize_backend(configuration["backend"])
        target = normalize_backend(configuration.get("object_backend", run_backend))
    else:
        run_backend = target = normalize_backend(backend)
    environment = codecs.decode_environment(configuration["environment"], target)
    cache: dict[str, Any] = {}
    dynamics = []
    for block in configuration["dynamics"]:
        key = codecs.canonical(block)
        if key not in cache:
            cache[key] = codecs.decode_dynamics(block, environment, target)
        dynamics.append(cache[key])
    solver = codecs.decode_solver(configuration["solver"], environment, target, cache)
    states = [codecs.decode_state(block, environment, target) for block in configuration["states"]]
    # By satellite number, not key text: sat_1000 is the 1001st satellite.
    from ..simulationresult import key_index

    blocks = [result.satellites[key].satellite_config for key in sorted(result.satellites, key=key_index)]
    if configuration["version"] == OVERRIDES_VERSION and (
        type(configuration.get("one_satellite")) is not bool
        or type(configuration.get("constellation")) is not bool
        or len(blocks) != len(states)
        or not states
        or (not configuration["constellation"] and len(states) != 1)
        or len(dynamics) not in (1, len(states))
    ):
        raise NotStoredError("invalid estimator model fleet configuration")
    if configuration.get("one_satellite", False):
        blocks = blocks[:1]
    satellites = [satellite_codec.decode_satellite(block, target, default_backend=target) for block in blocks]
    common = {"environment": environment, "solver": solver, "backend": run_backend,
              "resultsformat": codecs.decode_resultsformat(configuration["resultsformat"]),
              "seed": int(configuration["seed"])}
    if configuration["version"] >= INPUTS_VERSION:
        common["onboard_inputs"] = _restore_onboard_inputs(configuration)
    else:
        # Preserve the pre-policy sources on rerun and simulate(**to_inputs()).
        common["onboard_inputs"] = LEGACY_INPUTS
    if configuration["version"] == OVERRIDES_VERSION:
        from . import estimator_models

        estimator_models.restore(
            configuration["estimator_models"],
            satellites,
            target,
            configuration["constellation"],
            len(states),
            common,
        )
    else:
        _restore_models(configuration, satellites, target, common)
        if not configuration["constellation"] and configuration.get("model_is_satellite", False):
            common["model_satellite"] = satellites[0]
    if not configuration.get("explicit_dipoles", False):
        _restore_legacy_dipoles(
            satellites, dynamics, len(states), configuration["constellation"], common
        )
    if not configuration["constellation"]:
        return {"satellite": satellites[0], "dynamics": dynamics[0], "state": states[0], **common}
    return {
        "satellites": satellites[0] if len(satellites) == 1 else satellites,
        "dynamics": dynamics[0] if len(dynamics) == 1 else dynamics,
        "states": states, **common,
    }


def rerun(result, backend: str | None = None):
    """Run the configuration of ``result`` again and return the new result."""
    configuration = check(result.configuration)
    if not configuration.get("rerunnable", False):
        raise NotStoredError(f"this result cannot rerun itself: {configuration.get('reason', 'no reason was saved')}")
    arguments = inputs(result, backend)
    target = backend if backend is not None else configuration.get("object_backend", configuration["backend"])
    package = codecs._PACKAGES[normalize_backend(target)]
    name = "simulate_constellation" if configuration["constellation"] else "simulate"
    module = __import__(f"GenADCS.backends.{package}.{name}", fromlist=[name])
    return getattr(module, name)(**arguments)


# --------------------------------------------------------------------------
# Recording inside simulate()
# --------------------------------------------------------------------------

_ACTIVE = threading.local()


def first_binding_check(mission: Any) -> bool:
    """Check each mission once when public entry points dispatch to one another."""
    if not getattr(_ACTIVE, "depth", 0):
        return True
    if id(mission) in _ACTIVE.binding_checks:
        return False
    _ACTIVE.binding_checks.add(id(mission))
    return True


def snapshot_taken() -> bool:
    """Whether the running ``simulate()`` call already holds its satellite blocks."""
    return bool(getattr(_ACTIVE, "depth", 0)) and bool(getattr(_ACTIVE, "taken", False))


def share_recording() -> Any:
    """A thread initializer, so that nested ``simulate()`` calls there take no new snapshot."""
    state = dict(_ACTIVE.__dict__)
    return lambda: _ACTIVE.__dict__.update(state)


def _needs_reattachment(block) -> str | None:
    """Name the first saved callback entry in ``block``, if any."""
    if isinstance(block, dict):
        if block.get("requires_reattachment") is True:
            return str(block.get("name"))
        block = list(block.values())
    if isinstance(block, list):
        for item in block:
            found = _needs_reattachment(item)
            if found:
                return found
    return None


def _snapshot(arguments: dict, constellation: bool) -> tuple[dict | None, list | None]:
    """``(run part, satellite blocks)`` for the arguments of one call."""
    from GenADCS.backends.shared.preparation import run_options

    try:
        backend, seed = run_options(arguments["backend"], arguments["seed"])
    except ValueError:
        return None, None  # The entry point reports an invalid backend or seed first.
    given = arguments["satellites" if constellation else "satellite"]
    try:
        blocks = [satellite_codec.snapshot(s, backend, arguments["environment"]) for s in _as_list(given)]
    except Exception as exc:  # noqa: BLE001 - recording must never stop a simulation
        warnings.warn(f"simulate() did not record its satellite configuration: {exc}", ConfigurationWarning,
                      stacklevel=4)
        blocks = None
    environment = arguments["environment"]
    header = _header(backend, object_backend(environment, backend), constellation, seed)
    policy = arguments.get("onboard_inputs")
    if policy is None:
        policy = DEFAULT_INPUTS
    if policy is not LEGACY_INPUTS:
        # Only serialize here. Each entry point validates the selection
        # against its normalized members after checking backend and seed.
        if isinstance(policy, OnboardInputs):
            header["onboard_inputs"] = asdict(policy)
        elif (
            constellation
            and isinstance(policy, (tuple, list))
            and all(isinstance(item, OnboardInputs) for item in policy)
        ):
            header["onboard_inputs"] = [asdict(item) for item in policy]
        else:
            return None, None
        header["version"] = INPUTS_VERSION
    try:
        overrides = arguments.get("estimator_models")
        # Public entry points materialize one-shot iterables before recording.
        if overrides is not None and not isinstance(overrides, list):
            return not_rerunnable(header, "unprepared model satellite overrides"), blocks
        run = encode_run(
            environment,
            arguments["dynamics"],
            arguments["states" if constellation else "state"],
            arguments["solver"],
            backend,
            arguments["resultsformat"],
            seed,
            constellation,
            one_satellite=not isinstance(given, (list, tuple)) or len(given) == 1,
            model_is_satellite=arguments.get("model_satellite") is given,
        )
        name = "model_satellites" if constellation else "model_satellite"
        models = arguments.get(name)
        if overrides and (not constellation or any(overrides)):
            from . import estimator_models

            if policy is LEGACY_INPUTS:
                return not_rerunnable(
                    header, "new model overrides need explicit onboard inputs for replay"
                ), blocks
            # The v4 assignment table includes even the same-plant reference.
            del run["model_is_satellite"]
            run["version"] = OVERRIDES_VERSION
            run["onboard_inputs"] = header["onboard_inputs"]
            run["estimator_models"] = estimator_models.encode(
                _as_list(given), models, overrides, backend, constellation
            )
        else:
            if models is not None and not run["model_is_satellite"]:
                run[name] = _encode_models(models, given, backend)
                run["version"] = MODEL_VERSION
            if policy is not LEGACY_INPUTS:
                run["has_model_block"] = name in run
                run["version"] = INPUTS_VERSION
                run["onboard_inputs"] = header["onboard_inputs"]
    except NotStoredError as exc:
        return not_rerunnable(header, str(exc)), blocks
    except Exception as exc:  # noqa: BLE001 - recording must never stop a simulation
        # Python's default warning filter shows each message once per call site.
        warnings.warn(f"simulate() did not record its configuration: {exc}", ConfigurationWarning, stacklevel=4)
        return not_rerunnable(header, f"unexpected error while recording: {exc}"), blocks
    if blocks is None:
        return not_rerunnable(run, "the satellite configuration could not be recorded"), blocks
    unsaved = [block["unsaved"] for block in blocks if "unsaved" in block]
    if unsaved:
        return not_rerunnable(run, f"the satellite holds a part that cannot be stored exactly: {unsaved[0]}"), blocks
    callback = next((name for name in map(_needs_reattachment, blocks) if name), None)
    if callback:
        return not_rerunnable(
            run, f"the {callback} law is Python code, which a result does not hold; attach the original "
                 f"{callback} to the satellite that to_inputs() rebuilds and pass the inputs to simulate()"), blocks
    return run, blocks


def _attach_satellite_blocks(result, blocks) -> None:
    """Give each satellite result the block of its satellite as it was passed in."""
    satellites = getattr(result, "satellites", None)
    if not blocks or not isinstance(satellites, dict):
        return
    from ..simulationresult import key_index

    for key, satellite_result in satellites.items():
        index = key_index(key)  # sat_NNN holds satellite NNN of the call
        block = dict(blocks[index] if index < len(blocks) else blocks[0])
        recorded = getattr(satellite_result, "satellite_config", None) or {}
        if "residual_dipole" in recorded:
            block["residual_dipole"] = recorded["residual_dipole"]
        satellite_result.satellite_config = block


def records_configuration(constellation: bool = False):
    r"""
    Record the configuration at entry, before integration. Nested backend calls share one
    snapshot. Each satellite result keeps its own initial hardware configuration.

    :param constellation: Record the plural arguments used by ``simulate_constellation``.
    :type constellation: bool
    :return: Entry point decorator.
    :rtype: Callable

    """

    def decorate(function):
        signature = inspect.signature(function)

        @functools.wraps(function)
        def run(*args, **kwargs):
            if getattr(_ACTIVE, "depth", 0):
                return function(*args, **kwargs)
            try:
                bound = signature.bind(*args, **kwargs)
                bound.apply_defaults()
            except TypeError:
                return function(*args, **kwargs)  # the call itself reports its arguments
            models = bound.arguments.get("model_satellites")
            overrides = bound.arguments.get("estimator_models")
            if models is not None or overrides is not None:
                # Preserve the entry point's validation order before consuming
                # one-shot inputs. Only the Python wrapper can change backends.
                from ...preparation import run_options

                default = signature.parameters["backend"].default
                run_options(
                    bound.arguments["backend"],
                    bound.arguments["seed"],
                    expected=default if default in ("C", "Rust") else None,
                )
            # Recording and simulation must see the same one-shot member list.
            if (
                models is not None
                and not hasattr(models, "adcs")
                and not isinstance(models, (list, tuple))
            ):
                bound.arguments["model_satellites"] = list(models)
                args, kwargs = bound.args, bound.kwargs
            if overrides is not None:
                from . import estimator_models

                bound.arguments["estimator_models"] = estimator_models.materialize(
                    overrides, constellation
                )
                args, kwargs = bound.args, bound.kwargs
            configuration, blocks = _snapshot(bound.arguments, constellation)
            _ACTIVE.depth, _ACTIVE.taken = 1, blocks is not None
            _ACTIVE.binding_checks = set()
            try:
                result = function(*args, **kwargs)
            finally:
                _ACTIVE.depth, _ACTIVE.taken = 0, False
                del _ACTIVE.binding_checks
            if blocks is not None:
                _attach_satellite_blocks(result, blocks)
            if hasattr(result, "configuration"):
                result.configuration = configuration
            return result

        return run

    return decorate
