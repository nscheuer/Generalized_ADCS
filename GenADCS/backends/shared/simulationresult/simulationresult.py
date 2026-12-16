"""Backend-independent, numeric simulation output and HDF5 persistence."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
import math
from pathlib import Path
import json
import re
from typing import Any

import numpy as np

from .configuration.tree import read_tree, write_tree
from .satellite_configuration import to_satellite as rebuild_satellite

RESULT_FIELDS = (
    "satellite_attitude", "satellite_rate", "satellite_wheel_momenta",
    "estimated_attitude", "estimated_rate", "estimated_covariance",
    "estimated_attitude_covariance", "estimated_rate_covariance",
    "estimated_sensor_biases", "estimated_inertia",
    "estimated_residual_dipole", "estimated_external_torque",
    "estimated_position", "estimated_velocity", "estimated_orbit_covariance",
    "measurement_innovation", "measurement_innovation_covariance",
    "normalized_innovation_squared", "normalized_estimation_error_squared",
    "measurement_residual", "kalman_gain", "expected_reading_missing",
    "satellite_position", "satellite_velocity", "relative_sun_vector",
    "relative_earth_vector", "atmospheric_density", "relative_atmospheric_velocity",
    "magnetic_field", "eclipse_state", "gravity_force", "aerodynamic_force",
    "solar_radiation_force", "J2_force", "J3_force", "J4_force",
    "J5_force", "J6_force", "lunisolar_force",
    "gravity_gradient_torque", "aerodynamic_torque", "solar_radiation_torque",
    "magnetic_torque", "disturbance_torque", "body_fixed_force",
    "body_fixed_torque", "thruster_force", "thruster_torque",
    "magnetorquer_torque", "reaction_wheel_torque",
    "environmental_force", "environmental_torque", "AOCS_force", "AOCS_torque",
    "total_force", "total_torque",
    "gyroscope_clean", "gyroscope_reading", "magnetometer_clean", "magnetometer_reading",
    "autonomous_star_tracker_clean", "autonomous_star_tracker_reading",
    "coarse_sun_sensor_clean", "coarse_sun_sensor_reading",
    "fine_sun_sensor_clean", "fine_sun_sensor_reading",
    "fine_earth_sensor_clean", "fine_earth_sensor_reading",
    "gnss_clean", "gnss_reading", "accelerometer_clean", "accelerometer_reading",
    "obc_mode", "adcs_mode", "adcs_goal",
    "goal_attitude", "goal_rate",
    "feedforward_torque", "feedforward_attitude", "feedforward_rate",
    "reference_torque", "commanded_wheel_torque", "commanded_magnetic_dipole",
    "thruster_enabled",
)

SENSOR_FIELDS = frozenset(name for name in RESULT_FIELDS if name.endswith(("_clean", "_reading")))


@dataclass(slots=True)
class SatelliteResult:
    """Samples for one satellite at elapsed times in seconds.

    ``times_s`` is a one-dimensional array. Each array in ``fields`` has
    one row per time, including scalar fields with a single column.
    ``sat.satellite_position`` returns ``sat.fields["satellite_position"]``
    when recorded and ``None`` otherwise.
    """

    times_s: np.ndarray
    fields: dict[str, np.ndarray]
    satellite_config: dict
    _backend: str = field(default="", init=False, repr=False)

    def to_satellite(self, partial: bool = False):
        """Rebuild the satellite that produced these samples.

        The rebuilt satellite has the same geometry, actuators (names and
        ``enabled`` flags included), sensors, estimators, controller, ADCS state
        machine, OBC and satellite state machine, built with the same
        backend's classes, as they were when ``simulate()`` was entered.
        Nothing is unpickled and no class named in a file is imported. A
        custom controller or estimator comes back without its law, which is
        Python code; attach the original before simulating. A star tracker
        that took its sky from the environment gets that catalogue as its own
        (:meth:`SimulationResult.to_inputs` keeps the two apart, as given).

        A satellite with a part that cannot be stored exactly raises
        ``NotStoredError`` naming the part. ``partial=True`` rebuilds what was
        stored instead (``satellite_config["unsaved"]`` says what is missing).
        """
        return rebuild_satellite(self.satellite_config, self._backend, partial=partial)

    def __getattr__(self, name):
        if name in RESULT_FIELDS:
            return self.fields.get(name)
        raise AttributeError(name)

    def __post_init__(self) -> None:
        self.times_s = np.asarray(self.times_s, dtype=np.float64)
        if self.times_s.ndim != 1 or not len(self.times_s) or not np.all(np.isfinite(self.times_s)):
            raise ValueError("times_s must be a nonempty, finite 1D array")
        if np.any(np.diff(self.times_s) < 0):
            raise ValueError("times_s must be ordered")
        for name, value in self.fields.items():
            if name not in RESULT_FIELDS:
                raise ValueError(f"unknown result field: {name}")
            width = (None if name in SENSOR_FIELDS else 1 if name in ("atmospheric_density", "eclipse_state", "normalized_innovation_squared", "normalized_estimation_error_squared", "obc_mode", "adcs_mode", "adcs_goal")
                     else None if name in ("satellite_wheel_momenta", "commanded_wheel_torque", "commanded_magnetic_dipole", "thruster_enabled", "estimated_sensor_biases", "expected_reading_missing")
                     else 6 if name == "estimated_inertia"
                     else 36 if name == "estimated_orbit_covariance"
                     else 4 if name in ("satellite_attitude", "estimated_attitude", "goal_attitude", "feedforward_attitude")
                     else None if name == "estimated_covariance" else 18 if name == "kalman_gain"
                     else 9 if name in ("estimated_attitude_covariance", "estimated_rate_covariance", "measurement_innovation_covariance") else 3)
            array = np.asarray(value, dtype=np.float64)
            if name == "estimated_covariance":
                cov_side = math.isqrt(array.shape[1]) if array.ndim == 2 else 0
                valid_width = array.ndim == 2 and cov_side * cov_side == array.shape[1] and array.shape[1] >= 36
            else:
                valid_width = width is None or (array.shape[1] in width if isinstance(width, tuple) else array.shape[1] == width)
            if array.ndim != 2 or array.shape[0] != len(self.times_s) or not valid_width:
                raise ValueError(f"{name} must have one row per sample and {width or 'a fixed number of'} columns")
            self.fields[name] = array


def key_index(key: str) -> int:
    """The number in a satellite or run key: 1000 for ``sat_1000``.

    Keys are ``sat_`` or ``run_`` followed by at least three digits, so
    ``sat_1000`` follows ``sat_999``; their text order (and HDF5's, which
    lists groups by name) puts it before ``sat_101``. Results order their
    satellites and runs by this number instead.
    """
    return int(key.rsplit("_", 1)[1])


def _by_index(items: dict, kind: str) -> dict:
    """``items`` ordered by key number; two keys with the same number raise ``ValueError``."""
    ordered = dict(sorted(items.items(), key=lambda item: key_index(item[0])))
    numbers = [key_index(key) for key in ordered]
    if len(set(numbers)) != len(numbers):
        raise ValueError(f"two {kind} keys have the same number: {list(items)}")
    return ordered


#: Name of the HDF5 groups that hold configuration instead of samples: one in
#: each satellite group (the satellite) and one beside the satellite groups
#: (the run). Neither a satellite key nor a result field can have this name.
CONFIGURATION_GROUP = "configuration"


def _write_satellites(group: Any, satellites: dict[str, SatelliteResult]) -> None:
    """Write one HDF5 subgroup per satellite."""
    for key, satellite in satellites.items():
        sat_group = group.create_group(key)
        write_tree(sat_group.create_group(CONFIGURATION_GROUP), satellite.satellite_config)
        sat_group.create_dataset("times_s", data=satellite.times_s)
        for name, value in satellite.fields.items():
            sat_group.create_dataset(name, data=value)


def _read_satellites(group: Any) -> dict[str, SatelliteResult]:
    """Read all satellite subgroups from an HDF5 file or run group."""
    satellites: dict[str, SatelliteResult] = {}
    for key, sat_group in group.items():
        if key == CONFIGURATION_GROUP:
            continue
        fields = {name: sat_group[name][...] for name in sat_group
                  if name not in ("times_s", CONFIGURATION_GROUP)}
        if CONFIGURATION_GROUP in sat_group:
            satellite_config = read_tree(sat_group[CONFIGURATION_GROUP])
        else:
            # A file written before the configuration became HDF5 groups.
            satellite_config = json.loads(sat_group.attrs["satellite_config"])
        satellites[key] = SatelliteResult(sat_group["times_s"][...], fields, satellite_config)
    return satellites


@dataclass(slots=True)
class SimulationResult:
    """Run metadata and samples indexed by satellite IDs such as ``sat_000``.

    ``satellites`` is kept in the order of the satellite numbers
    (``sat_999`` before ``sat_1000``), which is the order of the satellites
    and states of the call.

    The epoch is a UTC Julian date stored once for the run. Each satellite's
    sample times are elapsed seconds from that epoch. Samples are taken at
    step zero and every ``N`` full ``dt`` intervals.

    ``configuration`` is the run part of the configuration that ``simulate()``
    recorded on entry (environment, dynamics, initial states, solver, results
    format, backend and seed), or ``None`` for a result that ``simulate()`` did
    not make. Each satellite keeps its own hardware in ``satellite_config``.
    :meth:`save` writes both as HDF5 groups, :meth:`to_inputs` rebuilds the
    arguments of the call and :meth:`rerun` makes the call again.
    """

    epoch_jd: float
    N: int
    backend: str
    satellites: dict[str, SatelliteResult]
    configuration: dict | None = None

    def __post_init__(self) -> None:
        self.epoch_jd = float(self.epoch_jd)
        if not np.isfinite(self.epoch_jd):
            raise ValueError("epoch_jd must be finite")
        if isinstance(self.N, bool) or not isinstance(self.N, int) or self.N < 1:
            raise ValueError("N must be a positive integer")
        if not isinstance(self.satellites, dict) or not self.satellites:
            raise ValueError("satellites must be a nonempty dictionary")
        for key, value in self.satellites.items():
            if not isinstance(key, str) or re.fullmatch(r"sat_\d{3,}", key) is None:
                raise ValueError("satellite keys must have the form sat_000")
            if not isinstance(value, SatelliteResult):
                raise TypeError("satellite values must be SatelliteResult instances")
            value._backend = self.backend
        self.satellites = _by_index(self.satellites, "satellite")

    @property
    def rerunnable(self) -> bool:
        """Whether :meth:`rerun` can make the call again from what this result holds."""
        return isinstance(self.configuration, dict) and bool(self.configuration.get("rerunnable", False))

    def to_inputs(self, backend: str | None = None) -> dict:
        """Rebuild the keyword arguments of the call that made this result.

        The dictionary holds ``satellite``, ``environment``, ``dynamics``,
        ``state``, ``solver``, ``backend``, ``resultsformat`` and ``seed``
        (``satellites`` and ``states`` for a constellation), as they were when
        ``simulate()`` was entered, built with the classes of the backend that
        built the originals. ``backend`` asks for another backend's classes
        and solver instead; the numbers of such a run can differ.

        Raises ``NotStoredError`` when the result does not hold the whole
        configuration, with the reason, and ``ValueError`` when it holds none.
        """
        from .configuration import run

        return run.inputs(self, backend)

    def rerun(self, backend: str | None = None) -> SimulationResult:
        """Make the call that made this result again and return the new result.

        On the same backend, GenADCS version and machine, the new samples
        equal the saved ones bit for bit. Raises ``NotStoredError`` with the
        reason when :attr:`rerunnable` is false.
        """
        from .configuration import run

        return run.rerun(self, backend)

    def save(self, path: str | Path) -> Path:
        """Write one HDF5 group per satellite and the ``configuration`` group."""
        import h5py

        path = Path(path)
        with h5py.File(path, "w") as file:
            file.attrs["schema_version"] = 5
            file.attrs["backend"] = self.backend
            file.attrs["N"] = self.N
            file.attrs["epoch_jd"] = self.epoch_jd
            file.attrs["sampling"] = "initial and every Nth full dt interval"
            if self.configuration is not None:
                write_tree(file.create_group(CONFIGURATION_GROUP), self.configuration)
            _write_satellites(file, self.satellites)
        return path

    @classmethod
    def load(cls, path: str | Path) -> SimulationResult:
        """Read run metadata and all satellite groups."""
        import h5py

        with h5py.File(path, "r") as file:
            if file.attrs.get("schema_version") != 5:
                raise ValueError("Unsupported SimulationResult HDF5 schema version")
            return cls(
                epoch_jd=float(file.attrs["epoch_jd"]),
                N=int(file.attrs["N"]),
                backend=str(file.attrs["backend"]),
                satellites=_read_satellites(file),
                configuration=(read_tree(file[CONFIGURATION_GROUP])
                               if CONFIGURATION_GROUP in file else None),
            )


def _write_member_configuration(group, configuration, shared) -> None:
    """Link repeated input blocks to the first copy in this file.

    Compare encoded values bit for bit. A different solver or environment
    in a later member must survive even when it differs by just one bit.
    """
    from .configuration.tree import canonical

    remaining = configuration.copy()
    for key in ("environment", "dynamics", "solver", "resultsformat"):
        if not isinstance(remaining.get(key), (dict, list)):
            continue
        encoded = canonical(remaining[key])
        if key not in shared:
            write_tree(group, {key: remaining.pop(key)})
            shared[key] = encoded, group[key]
        elif encoded == shared[key][0]:
            group[key] = shared[key][1]
            del remaining[key]
    write_tree(group, remaining)


@dataclass(slots=True)
class MonteCarloResult:
    """Monte Carlo ensemble indexed by run IDs (``run_000``) -> satellites (``sat_000``).

    Each entry in ``runs`` is a :class:`SimulationResult`, allowing each Monte Carlo
    run to contain one or multiple satellites (e.g., a constellation). Iterating over
    a ``MonteCarloResult`` yields its :class:`SimulationResult` runs directly so it
    can be passed straight into ensemble plotting functions.

    Runs that raised during the ensemble are collected in ``failures`` instead of
    aborting the whole run; each entry records the run key, seed, error type,
    message, traceback, and the randomized parameters that produced it.
    """

    runs: dict[str, SimulationResult]
    seeds: dict[str, int] | None = None
    parameters: dict[str, dict[str, Any]] | None = None
    failures: list[dict[str, Any]] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.runs, dict):
            raise TypeError("runs must be a dictionary")
        for key, value in self.runs.items():
            if not isinstance(key, str) or re.fullmatch(r"run_\d{3,}", key) is None:
                raise ValueError("run keys must have the form run_000")
            if not isinstance(value, SimulationResult):
                raise TypeError("run values must be SimulationResult instances")
        self.runs = _by_index(self.runs, "run")
        if not self.runs and not self.failures:
            raise ValueError("runs must be a nonempty dictionary")
        if self.seeds is not None:
            if not isinstance(self.seeds, dict) or set(self.seeds) != set(self.runs):
                raise ValueError("seeds keys must match runs keys")
            for key, seed in self.seeds.items():
                if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
                    raise TypeError(f"seed for {key} must be an integer")
                self.seeds[key] = int(seed)
        if self.parameters is not None:
            if not isinstance(self.parameters, dict) or set(self.parameters) != set(self.runs):
                raise ValueError("parameters keys must match runs keys")
            for key, params in self.parameters.items():
                if not isinstance(params, dict):
                    raise TypeError(f"parameters for {key} must be a dict")
        if self.failures is not None:
            if not isinstance(self.failures, list):
                raise TypeError("failures must be a list")
            for entry in self.failures:
                if (
                    not isinstance(entry, dict)
                    or "index" not in entry
                    or "seed" not in entry
                ):
                    raise ValueError("failure entries must carry at least 'index' and 'seed'")

    @classmethod
    def from_runs(
        cls,
        runs: Sequence[SimulationResult | None],
        seeds: Sequence[int] | None = None,
        parameters: Sequence[dict[str, Any]] | None = None,
        failures: Sequence[dict[str, Any]] | None = None,
    ) -> MonteCarloResult:
        """Build a :class:`MonteCarloResult` from an ordered sequence of runs.

        ``None`` entries mark failed runs; the remaining runs keep their
        original ``run_XXX`` indices. ``seeds`` and ``parameters`` are aligned
        with the full sequence (failed runs included) and are attached to the
        successful runs only.
        """
        run_list = list(runs)
        if not run_list:
            raise ValueError("runs must be a nonempty sequence")
        width = max(3, len(str(len(run_list) - 1)))
        run_dict: dict[str, SimulationResult] = {}
        for i, run in enumerate(run_list):
            if run is not None:
                run_dict[f"run_{i:0{width}d}"] = run
        seed_dict = None
        if seeds is not None:
            seed_list = list(seeds)
            if len(seed_list) != len(run_list):
                raise ValueError("seeds length must match runs length")
            seed_dict = {
                f"run_{i:0{width}d}": int(seed_list[i])
                for i, run in enumerate(run_list)
                if run is not None
            }
        param_dict = None
        if parameters is not None:
            param_list = list(parameters)
            if len(param_list) != len(run_list):
                raise ValueError("parameters length must match runs length")
            param_dict = {
                f"run_{i:0{width}d}": param_list[i]
                for i, run in enumerate(run_list)
                if run is not None
            }
        failure_list = [dict(entry) for entry in failures] if failures is not None else None
        return cls(
            runs=run_dict,
            seeds=seed_dict,
            parameters=param_dict,
            failures=failure_list,
        )

    @property
    def epoch_jd(self) -> float | None:
        epochs = {run.epoch_jd for run in self.runs.values()}
        return next(iter(epochs)) if len(epochs) == 1 else None

    @property
    def N(self) -> int | None:
        return next(iter(self.runs.values())).N if self.runs else None

    @property
    def backend(self) -> str | None:
        return next(iter(self.runs.values())).backend if self.runs else None

    def __len__(self) -> int:
        return len(self.runs)

    def __iter__(self) -> Iterator[SimulationResult]:
        return iter(self.runs.values())

    def __getitem__(self, key: int | str) -> SimulationResult:
        if isinstance(key, (int, np.integer)):
            keys = list(self.runs.keys())
            return self.runs[keys[key]]
        return self.runs[key]

    def satellite(self, sat_id: str = "sat_000") -> list[SatelliteResult]:
        """Return the list of :class:`SatelliteResult` objects for ``sat_id`` across all runs."""
        return [run.satellites[sat_id] for run in self.runs.values()]

    @property
    def rerunnable(self) -> bool:
        """Whether all requested trials have a saved, rerunnable configuration."""
        return not self.failures and all(run.rerunnable for run in self)

    def rerun(self, backend: str | None = None) -> MonteCarloResult:
        """Replay the realized trials in order without invoking any samplers.

        A failed trial has no saved inputs. In a partial ensemble, rerun a
        successful member directly with ``result.runs["run_000"].rerun()``.
        """
        from copy import deepcopy

        from .configuration import NotStoredError
        from .configuration.run import check

        if self.failures:
            raise ValueError("cannot replay failed trials, rerun a successful member individually")
        for key, run in self.runs.items():
            if run.configuration is None:
                raise ValueError(f"{key} has no saved run configuration")
            configuration = check(run.configuration)
            if not run.rerunnable:
                reason = configuration.get("reason", "no reason was saved")
                raise NotStoredError(f"{key} cannot be replayed: {reason}")
        return MonteCarloResult(
            runs={key: run.rerun(backend) for key, run in self.runs.items()},
            seeds=deepcopy(self.seeds),
            parameters=deepcopy(self.parameters),
        )

    def save(self, path: str | Path) -> Path:
        """Write satellite data and the available input configuration for each trial."""
        import h5py

        path = Path(path)
        with h5py.File(path, "w") as file:
            file.attrs["schema_version"] = 6
            file.attrs["kind"] = "monte_carlo"
            file.attrs["num_runs"] = len(self.runs)
            if self.failures:
                file.attrs["failures"] = json.dumps(self.failures)
            shared = {}
            for run_key, run in self.runs.items():
                run_group = file.create_group(run_key)
                run_group.attrs["backend"] = run.backend
                run_group.attrs["N"] = run.N
                run_group.attrs["epoch_jd"] = run.epoch_jd
                run_group.attrs["sampling"] = "initial and every Nth full dt interval"
                if self.seeds is not None:
                    run_group.attrs["seed"] = self.seeds[run_key]
                if self.parameters is not None:
                    run_group.attrs["parameters"] = json.dumps(self.parameters[run_key])
                if run.configuration is not None:
                    _write_member_configuration(
                        run_group.create_group(CONFIGURATION_GROUP), run.configuration, shared
                    )
                _write_satellites(run_group, run.satellites)
        return path

    @classmethod
    def load(cls, path: str | Path) -> MonteCarloResult:
        """Read all Monte Carlo runs and their satellite groups from HDF5."""
        import h5py

        with h5py.File(path, "r") as file:
            if file.attrs.get("schema_version") != 6 or file.attrs.get("kind") != "monte_carlo":
                raise ValueError("Unsupported MonteCarloResult HDF5 schema version")
            runs: dict[str, SimulationResult] = {}
            seeds: dict[str, int] = {}
            parameters: dict[str, dict[str, Any]] = {}
            for run_key in sorted(file.keys(), key=key_index):
                run_group = file[run_key]
                runs[run_key] = SimulationResult(
                    epoch_jd=float(run_group.attrs["epoch_jd"]),
                    N=int(run_group.attrs["N"]),
                    backend=str(run_group.attrs["backend"]),
                    satellites=_read_satellites(run_group),
                    configuration=(read_tree(run_group[CONFIGURATION_GROUP])
                                   if CONFIGURATION_GROUP in run_group else None),
                )
                if "seed" in run_group.attrs:
                    seeds[run_key] = int(run_group.attrs["seed"])
                if "parameters" in run_group.attrs:
                    parameters[run_key] = json.loads(run_group.attrs["parameters"])
            failures = (
                json.loads(file.attrs["failures"])
                if "failures" in file.attrs
                else None
            )
            return cls(
                runs=runs,
                seeds=seeds if seeds else None,
                parameters=parameters if parameters else None,
                failures=failures,
            )
