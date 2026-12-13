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

from . import codecs, satellite_codec
from .satellite_codec import NotSavedYetError

__all__ = ["NotSavedYetError", "RunConfig", "RunConfigWarning", "load_run", "records_run_config", "save_run"]

SCHEMA = "GenADCS.RunConfig"
VERSION = 1


class RunConfigWarning(UserWarning):
    r"""``simulate()`` could not record its run configuration for an unexpected reason."""


def _version() -> str:
    try:
        from importlib.metadata import version

        return version("GenADCS")
    except Exception:  # noqa: BLE001 - informational only
        return "unknown"


def encode_satellite(satellite, backend: str) -> dict:
    """Return the satellite block, refusing parts that would not rebuild exactly."""
    return satellite_codec.encode_satellite(satellite, backend)


def rebuild_satellite(config: dict, backend: str, allow_custom: bool = False):
    """Rebuild a satellite block with ``backend``'s classes."""
    return satellite_codec.decode_satellite(config, backend, allow_custom)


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
               seed=0, constellation=False, satellite_blocks=None) -> dict:
    """Return the run document for one ``simulate`` argument set.

    ``satellite_blocks`` are already encoded satellite blocks (one per
    satellite) to use instead of encoding ``satellites`` again.
    """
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
        "satellites": (list(satellite_blocks) if satellite_blocks is not None
                       else [encode_satellite(s, objects) for s in satellite_list]),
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
    r"""The full argument set of one ``simulate()`` or ``simulate_constellation()`` call.

    ``satellites``, ``dynamics`` and ``states`` are lists. A single run holds
    one of each. A constellation that broadcast one satellite or one
    ``DynamicsConfig`` to every state holds a one-element list for it.

    ``backend`` integrates the run. ``object_backend`` is the backend whose
    classes the objects are (``None``: the same); it differs when Python
    objects were run with ``backend="C"`` or ``"Rust"``.

    :param satellites: Satellites to simulate.
    :type satellites: list[Satellite]
    :param environment: Shared environment models.
    :type environment: Environment
    :param dynamics: Forces and torques for the satellites.
    :type dynamics: list[DynamicsConfig]
    :param states: Initial state for each satellite.
    :type states: list[State]
    :param solver: Integration settings.
    :type solver: Solver or CoupledSolver
    :param backend: Backend that integrates the run.
    :type backend: str
    :param resultsformat: Requested output channels.
    :type resultsformat: ResultsFormat or None
    :param seed: Random seed for the simulation.
    :type seed: int
    :param constellation: Use constellation simulation and broadcasting rules.
    :type constellation: bool
    :param object_backend: Backend whose classes represent the input objects.
    :type object_backend: str or None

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
        r"""
        Collect the simulation arguments by reference.

        :param satellite: Satellite to record.
        :type satellite: Satellite
        :param environment: Environment models used by the run.
        :type environment: Environment
        :param dynamics: Forces and torques.
        :type dynamics: DynamicsConfig
        :param state: Initial simulation state.
        :type state: State
        :param solver: Integration settings.
        :type solver: Solver or CoupledSolver
        :param backend: Backend that integrates the run.
        :type backend: str
        :param resultsformat: Requested output channels.
        :type resultsformat: ResultsFormat or None
        :param seed: Random seed for the simulation.
        :type seed: int
        :param constellation: Use constellation semantics for satellite, state and dynamics lists.
        :type constellation: bool
        :return: The configuration, ready to inspect or update.
        :rtype: GenADCS.backends.shared.runconfig.RunConfig

        """
        backend = normalize_backend(backend)
        return cls(satellite, environment, dynamics, state, solver, backend, resultsformat, int(seed), constellation,
                   object_backend(environment, backend))

    def to_document(self) -> dict:
        r"""
        Encode the current settings.

        :return: Versioned run document.
        :rtype: dict

        """
        document = encode_run(self.satellites, self.environment, self.dynamics, self.states, self.solver,
                              self.backend, self.resultsformat, self.seed, self.constellation)
        if document["object_backend"] != self.object_backend:
            raise TypeError(f"the objects are {document['object_backend']} objects, not {self.object_backend}")
        return document

    def to_json(self, indent: int | None = None) -> str:
        r"""
        Write a complete configuration as standard JSON.

        :param indent: Spaces per indentation level, or None for compact JSON.
        :type indent: int or None
        :return: Versioned run document.
        :rtype: str

        """
        return json.dumps(self.to_document(), indent=indent, allow_nan=False)

    @classmethod
    def from_document(cls, document: dict, backend: str | None = None, allow_custom: bool = False) -> RunConfig:
        r"""
        Rebuild the saved inputs. The default keeps the original backend and model
        classes. Switching backends can change the numerical results.

        :param document: Versioned run document.
        :type document: dict
        :param backend: Requested backend. The default preserves the original classes.
        :type backend: str or None
        :param allow_custom: Import and run Python model classes named in the file.
            Enable only for files you trust.
        :type allow_custom: bool
        :return: The configuration, ready to inspect or update.
        :rtype: GenADCS.backends.shared.runconfig.RunConfig

        """
        document = check_document(document)
        if backend is None:
            run_backend = normalize_backend(document["backend"])
            target = normalize_backend(document.get("object_backend", run_backend))
        else:
            run_backend = target = normalize_backend(backend)
        satellites = document["satellites"]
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
        rebuilt = [rebuild_satellite(s, target, allow_custom) for s in satellites]
        config = cls(rebuilt, environment, dynamics, states, solver, run_backend,
                     codecs.decode_resultsformat(document["resultsformat"]), int(document["seed"]),
                     bool(document["constellation"]), target)
        config._document = document
        return config

    @classmethod
    def from_json(cls, text: str, backend: str | None = None, allow_custom: bool = False) -> RunConfig:
        r"""
        Parse the inputs of a simulation.

        :param text: JSON run document.
        :type text: str
        :param backend: Requested backend. The default preserves the original classes.
        :type backend: str or None
        :param allow_custom: Import and run Python model classes named in the file.
            Enable only for files you trust.
        :type allow_custom: bool
        :return: The configuration, ready to inspect or update.
        :rtype: GenADCS.backends.shared.runconfig.RunConfig

        """
        return cls.from_document(json.loads(text), backend, allow_custom)

    def save(self, path: str | Path) -> Path:
        r"""
        Write the configuration to disk.

        :param path: Location of the JSON file.
        :type path: str or pathlib.Path
        :return: Path of the saved configuration.
        :rtype: pathlib.Path

        """
        path = Path(path)
        path.write_text(self.to_json(indent=1))
        return path

    @classmethod
    def load(cls, path: str | Path, backend: str | None = None, allow_custom: bool = False) -> RunConfig:
        r"""
        Read a saved configuration.

        :param path: Location of the JSON file.
        :type path: str or pathlib.Path
        :param backend: Requested backend. The default preserves the original classes.
        :type backend: str or None
        :param allow_custom: Import and run Python model classes named in the file.
            Enable only for files you trust.
        :type allow_custom: bool
        :return: The configuration, ready to inspect or update.
        :rtype: GenADCS.backends.shared.runconfig.RunConfig

        """
        return cls.from_json(Path(path).read_text(), backend, allow_custom)

    @classmethod
    def from_result(cls, result, backend: str | None = None, allow_custom: bool = False) -> RunConfig:
        r"""
        Restore the inputs recorded when the simulation began.

        :param result: Result object or HDF5 path.
        :type result: SimulationResult or str or pathlib.Path
        :param backend: Requested backend. The default preserves the original classes.
        :type backend: str or None
        :param allow_custom: Import and run Python model classes named in the file.
            Enable only for files you trust.
        :type allow_custom: bool
        :return: The configuration, ready to inspect or update.
        :rtype: GenADCS.backends.shared.runconfig.RunConfig

        """
        from GenADCS.backends.shared.simulationresult import SimulationResult

        if not isinstance(result, SimulationResult):
            result = SimulationResult.load(result)
        if result.run_config is None:
            reason = getattr(result, "run_config_skipped", None)
            raise ValueError(
                "this result holds no run configuration: "
                + (f"simulate() did not record it because {reason}" if reason else
                   "the file was saved without one, or simulate() could not record it")
            )
        return cls.from_document(result.run_config, backend, allow_custom)

    def objects(self) -> dict:
        r"""
        Prepare arguments for ``simulate`` or ``simulate_constellation``.

        :return: Simulation keyword arguments.
        :rtype: dict

        """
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
        r"""
        Run the configuration on its backend. Reattach any custom controller or estimator before
        replay.

        :return: Simulation outputs.
        :rtype: SimulationResult

        """
        package = codecs._PACKAGES[self.object_backend]
        if self.constellation:
            module = __import__(f"GenADCS.backends.{package}.simulate_constellation",
                                fromlist=["simulate_constellation"])
            return module.simulate_constellation(**self.objects())
        module = __import__(f"GenADCS.backends.{package}.simulate", fromlist=["simulate"])
        return module.simulate(**self.objects())


def save_run(path, satellite, environment, dynamics, state, solver, backend="Python", resultsformat=None,
             seed=0) -> Path:
    r"""
    Save the inputs of one simulation as standard JSON.

    :param path: Location of the JSON file.
    :type path: str or pathlib.Path
    :param satellite: Satellite to record.
    :type satellite: Satellite
    :param environment: Environment models used by the run.
    :type environment: Environment
    :param dynamics: Forces and torques.
    :type dynamics: DynamicsConfig
    :param state: Initial simulation state.
    :type state: State
    :param solver: Integration settings.
    :type solver: Solver or CoupledSolver
    :param backend: Backend that integrates the run.
    :type backend: str
    :param resultsformat: Requested output channels.
    :type resultsformat: ResultsFormat or None
    :param seed: Random seed for the simulation.
    :type seed: int
    :return: Path of the saved configuration.
    :rtype: pathlib.Path

    """
    return RunConfig.from_objects(satellite, environment, dynamics, state, solver, backend,
                                  resultsformat, seed).save(path)


def load_run(path, backend: str | None = None, allow_custom: bool = False) -> RunConfig:
    r"""
    Read a saved configuration. Reattach any custom controller or estimator before replay.

    :param path: Location of the JSON file.
    :type path: str or pathlib.Path
    :param backend: Requested backend. The default preserves the original classes.
    :type backend: str or None
    :param allow_custom: Import and run Python model classes named in the file.
        Enable only for files you trust.
    :type allow_custom: bool
    :return: The configuration, ready to inspect or update.
    :rtype: GenADCS.backends.shared.runconfig.RunConfig

    """
    return RunConfig.load(path, backend, allow_custom)


# --------------------------------------------------------------------------
# Recording inside simulate()
# --------------------------------------------------------------------------

_ACTIVE = threading.local()


def _satellite_list(arguments: dict, constellation: bool) -> list:
    satellites = arguments["satellites" if constellation else "satellite"]
    return list(satellites) if isinstance(satellites, (list, tuple)) else [satellites]


def _snapshot(arguments: dict, constellation: bool) -> tuple[dict | str | None, list | None]:
    """``(run document or why it was not recorded, satellite blocks)``."""
    try:
        backend = normalize_backend(arguments["backend"])
    except ValueError:
        return None, None  # simulate() itself reports the unknown backend
    try:
        blocks = [satellite_codec.snapshot(s, backend) for s in _satellite_list(arguments, constellation)]
    except Exception as exc:  # noqa: BLE001 - recording must never stop a simulation
        warnings.warn(f"simulate() did not record its satellite configuration: {exc}", RunConfigWarning,
                      stacklevel=4)
        blocks = None
    unsaved = [block["unsaved"] for block in blocks or () if "unsaved" in block]
    if unsaved:
        # A known gap of the satellite codec: record no run config, silently,
        # and keep the reason on the result.
        return f"the satellite codec cannot save {unsaved[0]}", blocks
    try:
        return encode_run(
            arguments["satellites" if constellation else "satellite"], arguments["environment"],
            arguments["dynamics"], arguments["states" if constellation else "state"], arguments["solver"],
            arguments["backend"], arguments["resultsformat"], arguments["seed"], constellation,
            satellite_blocks=blocks,
        ), blocks
    except NotSavedYetError as exc:
        return str(exc), blocks
    except Exception as exc:  # noqa: BLE001 - recording must never stop a simulation
        # Python's default warning filter shows each message once per call site.
        warnings.warn(f"simulate() did not record its run configuration: {exc}", RunConfigWarning, stacklevel=4)
        return f"unexpected error while recording: {exc}", blocks


def _attach_satellite_blocks(result, blocks) -> None:
    """Give each satellite result the block of its satellite as it was passed in."""
    satellites = getattr(result, "satellites", None)
    if not blocks or not isinstance(satellites, dict):
        return
    for index, satellite_result in enumerate(satellites.values()):
        block = dict(blocks[index] if len(blocks) > 1 else blocks[0])
        recorded = getattr(satellite_result, "satellite_config", None) or {}
        if "residual_dipole" in recorded:
            block["residual_dipole"] = recorded["residual_dipole"]
        satellite_result.satellite_config = block


def records_run_config(constellation: bool = False):
    r"""
    Record configuration at entry, before integration. Nested backend calls share one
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
            bound = signature.bind(*args, **kwargs)
            bound.apply_defaults()
            document, blocks = _snapshot(bound.arguments, constellation)
            _ACTIVE.depth = 1
            try:
                result = function(*args, **kwargs)
            finally:
                _ACTIVE.depth = 0
            if blocks is not None and (len(blocks) == 1 or len(blocks) == len(getattr(result, "satellites", ()))):
                _attach_satellite_blocks(result, blocks)
            if hasattr(result, "run_config"):
                if isinstance(document, str):
                    result.run_config, result.run_config_skipped = None, document
                else:
                    result.run_config = document
            return result

        return run

    return decorate
