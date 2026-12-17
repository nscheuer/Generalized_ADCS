"""The configuration of one run, as a result holds it.

A run is the argument set of ``simulate()`` (or ``simulate_constellation()``).
Its configuration has two parts, both configuration trees (:mod:`.tree`):

* the run part, ``SimulationResult.configuration``: environment, dynamics,
  initial states, solver, results format, backend, seed and any model satellites;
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
from typing import Any

from GenADCS.backends.shared.backend_names import normalize_backend

from . import codecs, model_inputs, satellite_codec
from .codecs import NotStoredError

__all__ = ["ConfigurationWarning", "NotStoredError", "inputs", "records_configuration", "rerun"]

VERSION = 1
MODEL_VERSION = 2
PARTS = ("environment", "dynamics", "states", "solver", "resultsformat")


class ConfigurationWarning(UserWarning):
    r"""``simulate()`` could not record its configuration for an unexpected reason."""


def _version() -> str:
    try:
        from importlib.metadata import version

        return version("GenADCS")
    except Exception:  # noqa: BLE001 - informational only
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


def encode_run(environment, dynamics, states, solver, backend="Python", resultsformat=None,
               seed=0, constellation=False, one_satellite=True) -> dict:
    """Return the run part of the configuration for one ``simulate`` argument set."""
    backend = normalize_backend(backend)
    block = _header(backend, object_backend(environment, backend), constellation, seed)
    block["one_satellite"] = bool(one_satellite)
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
    if type(configuration.get("version")) is not int or configuration["version"] not in (VERSION, MODEL_VERSION):
        raise ValueError(
            f"Unsupported run configuration version {configuration.get('version')!r}; "
            f"this GenADCS reads versions {VERSION} and {MODEL_VERSION}"
        )
    if (configuration["version"] == MODEL_VERSION) != ("models" in configuration):
        raise codecs.CodecError("model satellite configuration does not match the run version")
    return configuration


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
    if configuration.get("one_satellite", False):
        blocks = blocks[:1]
    satellites = [satellite_codec.decode_satellite(block, target, default_backend=target) for block in blocks]
    common = {"environment": environment, "solver": solver, "backend": run_backend,
              "resultsformat": codecs.decode_resultsformat(configuration["resultsformat"]),
              "seed": int(configuration["seed"])}
    if configuration["version"] == MODEL_VERSION:
        if configuration["constellation"]:
            model_inputs.restore_shared_plants(configuration["models"], blocks, satellites)
        common.update(model_inputs.decode(configuration["models"], satellites, target,
                                          configuration["constellation"], len(states)))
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


def snapshot_taken() -> bool:
    """Whether the running ``simulate()`` call already holds its satellite blocks."""
    return bool(getattr(_ACTIVE, "depth", 0)) and bool(getattr(_ACTIVE, "taken", False))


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
    try:
        backend = normalize_backend(arguments["backend"])
    except ValueError:
        return None, None  # simulate() itself reports the unknown backend
    given = arguments["satellites" if constellation else "satellite"]
    try:
        blocks = [satellite_codec.snapshot(s, backend, arguments["environment"]) for s in _as_list(given)]
    except Exception as exc:  # noqa: BLE001 - recording must never stop a simulation
        warnings.warn(f"simulate() did not record its satellite configuration: {exc}", ConfigurationWarning,
                      stacklevel=4)
        blocks = None
    environment = arguments["environment"]
    header = _header(backend, object_backend(environment, backend), constellation, 0)
    try:
        header["seed"] = int(arguments["seed"])
        run = encode_run(
            environment, arguments["dynamics"], arguments["states" if constellation else "state"],
            arguments["solver"], backend, arguments["resultsformat"], arguments["seed"], constellation,
            one_satellite=not isinstance(given, (list, tuple)) or len(given) == 1,
        )
        models = model_inputs.encode(arguments, _as_list(given), backend)
        if models is not None:
            # Readers that only support version 1 must reject a replay that
            # would silently use the plant in place of a separate model.
            run["version"] = MODEL_VERSION
            run["models"] = models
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
    callback = _needs_reattachment(blocks) or _needs_reattachment(models)
    if callback:
        return not_rerunnable(
            run,
            f"the {callback} law is Python code, which a result does not hold; attach the original "
            f"{callback} to its owner in the inputs rebuilt by to_inputs(). If an estimator "
            "is replaced, reconnect its estimator_models entries to the new instance "
            "before calling simulate()",
        ), blocks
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
            model_inputs.materialize(bound.arguments)
            configuration, blocks = _snapshot(bound.arguments, constellation)
            _ACTIVE.depth, _ACTIVE.taken = 1, blocks is not None
            try:
                result = function(*bound.args, **bound.kwargs)
            finally:
                _ACTIVE.depth, _ACTIVE.taken = 0, False
            if blocks is not None:
                _attach_satellite_blocks(result, blocks)
            if hasattr(result, "configuration"):
                result.configuration = configuration
            return result

        return run

    return decorate
