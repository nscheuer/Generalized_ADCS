"""Save, load and rerun the complete configuration of a simulation.

A run is the argument set of ``simulate()`` (or ``simulate_constellation()``):
satellite(s), environment, dynamics, initial state(s), solver, backend,
results format and seed. :class:`RunConfig` writes it as one versioned JSON
document and rebuilds the objects of any backend from it.
"""

from __future__ import annotations

import functools
import inspect
import json
import threading
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from GenADCS.backends.shared.backend_names import normalize_backend
from GenADCS.backends.shared.simulationresult import satellite_configuration
from GenADCS.backends.shared.simulationresult.satellite_configuration import from_satellite, to_satellite

from . import codecs

SCHEMA = "GenADCS.RunConfig"
VERSION = 1

# Satellite-block entries the current satellite codec stores as pickles.
_PICKLED_KEYS = ("sensors", "estimator", "state_machine", "adcs_state_machine", "obc")


class RunConfigWarning(UserWarning):
    """``simulate()`` could not record its run configuration for an unexpected reason."""


class NotSavedYetError(TypeError):
    """The satellite holds a part that the satellite codec does not save yet.

    ``simulate()`` records such a run silently: ``run_config`` is ``None`` and
    ``run_config_skipped`` says which parts were not saved.
    """


def _version() -> str:
    try:
        from importlib.metadata import version

        return version("GenADCS")
    except Exception:  # noqa: BLE001 - informational only
        return "unknown"


def _plain_bias(sensor) -> bool:
    """True when a native sensor's bias is the fixed vector the codec saves."""
    import numpy as np

    model = getattr(sensor, "bias_model", None)
    if model is None:
        return True
    lower, upper = model.bounds
    return (np.array_equal(np.asarray(model.bias, dtype=float), np.asarray(sensor.bias, dtype=float))
            and not np.any(np.asarray(model.std_bias, dtype=float))
            and not np.any(np.asarray(getattr(model, "drift_rate", 0.0), dtype=float))
            and not np.any(np.asarray(getattr(model, "scale_factor_error", 0.0), dtype=float))
            and np.all(np.isneginf(np.asarray(lower, dtype=float)))
            and np.all(np.isposinf(np.asarray(upper, dtype=float))))


def _satellite_losses(satellite, backend: str) -> list[str]:
    """Parts of ``satellite`` that the satellite codec does not save yet."""
    adcs = satellite.adcs
    lost = []
    if getattr(adcs, "controller", None) is not None:
        lost.append("adcs.controller")
    if getattr(adcs, "state_machine", None) is not None:
        lost.append("adcs.state_machine")
    if getattr(satellite, "obc", None) is not None:
        lost.append("obc")
    estimator = getattr(adcs, "estimator", None)
    if estimator is not None and (backend == "C" or (backend == "Rust" and type(estimator).__name__ != "AttitudeMEKF")):
        lost.append(f"adcs.estimator ({type(estimator).__name__} on the {backend} backend)")
    # Wheels and magnetorquers are saved without their ``enabled`` flag.
    for kind in ("reaction_wheels", "magnetorquers"):
        for index, device in enumerate(getattr(adcs, kind, None) or ()):
            if not getattr(device, "enabled", True):
                lost.append(f"a disabled device (adcs.{kind}[{index}])")
    # Native sensors are saved by their constructor arguments, which hold the
    # current bias vector only, not a bias model (random walk, drift, ...).
    if backend in ("C", "Rust"):
        for index, sensor in enumerate(getattr(adcs, "sensors", None) or ()):
            if not _plain_bias(sensor):
                lost.append(f"the bias model of adcs.sensors[{index}] ({type(sensor).__name__})")
    return lost


def encode_satellite(satellite, backend: str) -> dict:
    """Return the satellite block, refusing parts the codec would drop."""
    lost = _satellite_losses(satellite, backend)
    if lost:
        raise NotSavedYetError(
            "the satellite codec does not save " + ", ".join(lost)
            + " yet, so this run could not be rerun exactly"
        )
    config = from_satellite(satellite, backend)
    json.dumps(config)
    return config


def rebuild_satellite(config: dict, backend: str):
    """Rebuild a satellite block with ``to_satellite`` for ``backend``.

    The Python ``Satellite`` takes ``obc`` before ``state_machine``, while
    ``to_satellite`` passes the state machine third, so for Python it is set
    by name here.
    """
    if backend != "Python" or config.get("state_machine") is None:
        return to_satellite(config, backend)
    satellite = to_satellite({**config, "state_machine": None}, backend)
    satellite.state_machine = satellite_configuration._unpacked(config["state_machine"])
    return satellite


def _has_pickles(config: dict) -> bool:
    return any(isinstance(config.get(key), str) for key in _PICKLED_KEYS) or any(
        "legacy_rw" in wheel for wheel in config.get("reaction_wheels", ()))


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


def encode_run(satellites, environment, dynamics, states, solver, backend="Python", resultsformat=None,
               seed=0, constellation=False) -> dict:
    """Return the run document for one ``simulate`` argument set."""
    backend = normalize_backend(backend)
    objects = object_backend(environment, backend)
    satellite_list = list(satellites) if isinstance(satellites, (list, tuple)) else [satellites]
    dynamics_list = list(dynamics) if isinstance(dynamics, (list, tuple)) else [dynamics]
    state_list = list(states) if isinstance(states, (list, tuple)) else [states]
    return {
        "schema": SCHEMA,
        "version": VERSION,
        "genadcs_version": _version(),
        "backend": backend,
        "object_backend": objects,
        "constellation": bool(constellation),
        "satellites": [encode_satellite(s, objects) for s in satellite_list],
        "environment": codecs.encode_environment(environment),
        "dynamics": [codecs.encode_dynamics(d, environment) for d in dynamics_list],
        "states": [codecs.encode_state(s, environment) for s in state_list],
        "solver": codecs.encode_solver(solver, environment),
        "resultsformat": codecs.encode_resultsformat(resultsformat),
        "seed": int(seed),
    }


def check_document(document: Any) -> dict:
    """Validate the schema tag and version of a run document."""
    if not isinstance(document, dict) or document.get("schema") != SCHEMA:
        raise ValueError(f"not a {SCHEMA} JSON document")
    if document.get("version") != VERSION:
        raise ValueError(
            f"Unsupported {SCHEMA} JSON version {document.get('version')!r}; this GenADCS reads version {VERSION}"
        )
    return document


@dataclass
class RunConfig:
    """The full argument set of one ``simulate()`` or ``simulate_constellation()`` call.

    ``satellites``, ``dynamics`` and ``states`` are lists. A single run holds
    one of each. A constellation that broadcast one satellite or one
    ``DynamicsConfig`` to every state holds a one-element list for it.

    ``backend`` integrates the run. ``object_backend`` is the backend whose
    classes the objects are (``None``: the same); it differs when Python
    objects were run with ``backend="C"`` or ``"Rust"``.
    """

    satellites: list
    environment: Any
    dynamics: list
    states: list
    solver: Any
    backend: str = "Python"
    resultsformat: Any = None
    seed: int = 0
    constellation: bool = False
    object_backend: str | None = None
    _document: dict | None = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        self.backend = normalize_backend(self.backend)
        self.object_backend = normalize_backend(self.object_backend or self.backend)
        for name in ("satellites", "dynamics", "states"):
            value = getattr(self, name)
            setattr(self, name, list(value) if isinstance(value, (list, tuple)) else [value])
        if not self.constellation and not (len(self.satellites) == len(self.dynamics) == len(self.states) == 1):
            raise ValueError("a single run holds one satellite, one DynamicsConfig and one state")

    @classmethod
    def from_objects(cls, satellite, environment, dynamics, state, solver, backend="Python",
                     resultsformat=None, seed=0, constellation=False) -> RunConfig:
        """Collect a ``simulate`` argument set (no copy is made)."""
        backend = normalize_backend(backend)
        return cls(satellite, environment, dynamics, state, solver, backend, resultsformat, int(seed), constellation,
                   object_backend(environment, backend))

    def to_document(self) -> dict:
        """Return the run document as a JSON-compatible dict."""
        document = encode_run(self.satellites, self.environment, self.dynamics, self.states, self.solver,
                              self.backend, self.resultsformat, self.seed, self.constellation)
        if document["object_backend"] != self.object_backend:
            raise TypeError(f"the objects are {document['object_backend']} objects, not {self.object_backend}")
        return document

    def to_json(self, indent: int | None = None) -> str:
        """Return the versioned ``GenADCS.RunConfig`` JSON text."""
        return json.dumps(self.to_document(), indent=indent)

    @classmethod
    def from_document(cls, document: dict, backend: str | None = None, allow_custom: bool = False,
                      allow_pickle: bool = False) -> RunConfig:
        """Rebuild the objects of a run document for ``backend``.

        By default the objects are rebuilt with the classes they had and run
        on the saved backend, which reproduces the run bit for bit. Naming a
        ``backend`` rebuilds that backend's objects and runs there; that
        does not promise the same numbers.

        ``allow_custom`` lets custom models named in the file be imported and
        run (Python backend only). ``allow_pickle`` lets the satellite block's
        pickled sensors, estimator and state machine be unpickled; both run
        code from the file, so pass them only for files you trust.
        """
        document = check_document(document)
        if backend is None:
            run_backend = normalize_backend(document["backend"])
            target = normalize_backend(document.get("object_backend", run_backend))
        else:
            run_backend = target = normalize_backend(backend)
        satellites = document["satellites"]
        if not allow_pickle and any(_has_pickles(s) for s in satellites):
            raise ValueError(
                "the satellite block holds pickled Python objects (sensors, estimator or state machine); "
                "unpickling runs code from the file, so pass allow_pickle=True only for files you trust"
            )
        environment = codecs.decode_environment(document["environment"], target, allow_custom)
        cache: dict[str, Any] = {}
        dynamics = []
        for block in document["dynamics"]:
            key = codecs.canonical(block)
            if key not in cache:
                cache[key] = codecs.decode_dynamics(block, environment, target, allow_custom)
            dynamics.append(cache[key])
        solver = codecs.decode_solver(document["solver"], environment, target, cache, allow_custom)
        states = [codecs.decode_state(s, environment, target, allow_custom) for s in document["states"]]
        rebuilt = [rebuild_satellite(s, target) for s in satellites]
        config = cls(rebuilt, environment, dynamics, states, solver, run_backend,
                     codecs.decode_resultsformat(document["resultsformat"]), int(document["seed"]),
                     bool(document["constellation"]), target)
        config._document = document
        return config

    @classmethod
    def from_json(cls, text: str, backend: str | None = None, allow_custom: bool = False,
                  allow_pickle: bool = False) -> RunConfig:
        """Parse :meth:`to_json` text; see :meth:`from_document`."""
        return cls.from_document(json.loads(text), backend, allow_custom, allow_pickle)

    def save(self, path: str | Path) -> Path:
        """Write :meth:`to_json` to ``path``."""
        path = Path(path)
        path.write_text(self.to_json(indent=1))
        return path

    @classmethod
    def load(cls, path: str | Path, backend: str | None = None, allow_custom: bool = False,
             allow_pickle: bool = False) -> RunConfig:
        """Read a file written by :meth:`save` or :func:`save_run`."""
        return cls.from_json(Path(path).read_text(), backend, allow_custom, allow_pickle)

    @classmethod
    def from_result(cls, result, backend: str | None = None, allow_custom: bool = False,
                    allow_pickle: bool = False) -> RunConfig:
        """Rebuild the run that produced ``result`` (a ``SimulationResult`` or an HDF5 path).

        A result in memory was made in this process, so its pickles are
        trusted. A file needs ``allow_pickle=True`` like :meth:`load`.
        """
        from GenADCS.backends.shared.simulationresult import SimulationResult

        if not isinstance(result, SimulationResult):
            result = SimulationResult.load(result)
        elif allow_pickle is False:
            allow_pickle = True
        if result.run_config is None:
            reason = getattr(result, "run_config_skipped", None)
            raise ValueError(
                "this result holds no run configuration: "
                + (f"simulate() did not record it because {reason}" if reason else
                   "it was written with HDF5 schema 5, or simulate() could not record it")
            )
        return cls.from_document(result.run_config, backend, allow_custom, allow_pickle)

    def objects(self) -> dict:
        """Return the keyword arguments of the matching ``simulate`` call."""
        common = {"environment": self.environment, "solver": self.solver, "backend": self.backend,
                  "resultsformat": self.resultsformat, "seed": self.seed}
        if not self.constellation:
            return {"satellite": self.satellites[0], "dynamics": self.dynamics[0], "state": self.states[0], **common}
        many = len(self.states)
        return {
            "satellites": self.satellites[0] if len(self.satellites) == 1 and many > 1 else self.satellites,
            "dynamics": self.dynamics[0] if len(self.dynamics) == 1 and many > 1 else self.dynamics,
            "states": self.states, **common,
        }

    def simulate(self):
        """Run the configuration on its backend and return the ``SimulationResult``."""
        package = codecs._PACKAGES[self.object_backend]
        if self.constellation:
            module = __import__(f"GenADCS.backends.{package}.simulate_constellation",
                                fromlist=["simulate_constellation"])
            return module.simulate_constellation(**self.objects())
        module = __import__(f"GenADCS.backends.{package}.simulate", fromlist=["simulate"])
        return module.simulate(**self.objects())


def save_run(path, satellite, environment, dynamics, state, solver, backend="Python", resultsformat=None,
             seed=0) -> Path:
    """Write one ``simulate()`` argument set to a JSON file; see :class:`RunConfig`."""
    return RunConfig.from_objects(satellite, environment, dynamics, state, solver, backend,
                                  resultsformat, seed).save(path)


def load_run(path, backend: str | None = None, allow_custom: bool = False, allow_pickle: bool = False) -> RunConfig:
    """Read a run file into a :class:`RunConfig`; ``.simulate()`` reruns it."""
    return RunConfig.load(path, backend, allow_custom, allow_pickle)


# --------------------------------------------------------------------------
# Recording inside simulate()
# --------------------------------------------------------------------------

_ACTIVE = threading.local()


def _snapshot(arguments: dict, constellation: bool) -> dict | str | None:
    """The run document, or a string saying why it was not recorded."""
    try:
        normalize_backend(arguments["backend"])
    except ValueError:
        return None  # simulate() itself reports the unknown backend
    try:
        return encode_run(
            arguments["satellites" if constellation else "satellite"], arguments["environment"],
            arguments["dynamics"], arguments["states" if constellation else "state"], arguments["solver"],
            arguments["backend"], arguments["resultsformat"], arguments["seed"], constellation,
        )
    except NotSavedYetError as exc:
        # A known gap of the satellite codec: record nothing, silently, and
        # keep the reason on the result.
        return str(exc)
    except Exception as exc:  # noqa: BLE001 - recording must never stop a simulation
        # Python's default warning filter shows each message once per call site.
        warnings.warn(f"simulate() did not record its run configuration: {exc}", RunConfigWarning, stacklevel=4)
        return f"unexpected error while recording: {exc}"


def records_run_config(constellation: bool = False):
    """Decorate a ``simulate`` entry point so its result carries ``run_config``.

    The configuration is encoded on entry, before anything is integrated, so
    objects that the run mutates are recorded as they were passed. An outer
    entry point that dispatches to another backend records it once.
    """

    def decorate(function):
        signature = inspect.signature(function)

        @functools.wraps(function)
        def run(*args, **kwargs):
            if getattr(_ACTIVE, "depth", 0):
                return function(*args, **kwargs)
            bound = signature.bind(*args, **kwargs)
            bound.apply_defaults()
            document = _snapshot(bound.arguments, constellation)
            _ACTIVE.depth = 1
            try:
                result = function(*args, **kwargs)
            finally:
                _ACTIVE.depth = 0
            if hasattr(result, "run_config"):
                if isinstance(document, str):
                    result.run_config, result.run_config_skipped = None, document
                else:
                    result.run_config = document
            return result

        return run

    return decorate
