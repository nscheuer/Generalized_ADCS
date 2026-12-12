"""Several runs of one study (e.g. a seed sweep) and helpers that stack them.

This restores GenADCS 0.2.2's ``SimulationResults`` container. Each run is a
:class:`SimulationResult`; the ``stack_*`` helpers return arrays shaped
``(runs, samples, width)`` for one satellite.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import numpy as np

from .simulationresult import SCHEMA_VERSION, SimulationResult, check_schema_version

#: Estimate fields appended by ``stack_estimated_state`` after rate and attitude.
ESTIMATE_EXTRA_FIELDS = (
    "estimated_sensor_biases", "estimated_inertia", "estimated_residual_dipole", "estimated_external_torque",
)


@dataclass
class SimulationResults:
    """Results of several runs, with optional per-run ``configs`` and ``run_ids``.

    ``configs`` holds any JSON-compatible description of each run (for
    example the sampled parameters of a Monte Carlo run), as in 0.2.2.
    """

    runs: list[SimulationResult]
    configs: list[Any] | None = None
    run_ids: list[int] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.runs, list) or not self.runs:
            raise ValueError("runs must be a non-empty list")
        if any(not isinstance(run, SimulationResult) for run in self.runs):
            raise TypeError("runs must be SimulationResult instances")
        for name in ("configs", "run_ids"):
            value = getattr(self, name)
            if value is not None and len(value) != len(self.runs):
                raise ValueError(f"{name} must have one entry per run")

    def __len__(self) -> int:
        return len(self.runs)

    def __iter__(self) -> Iterator[SimulationResult]:
        return iter(self.runs)

    def __getitem__(self, index):
        return self.runs[index]

    def first(self) -> SimulationResult:
        """Return the first run."""
        return self.runs[0]

    def satellite(self, satellite: str = "sat_000"):
        """Rebuild the first run's satellite hardware from its saved configuration."""
        return self.runs[0].satellites[satellite].to_satellite()

    def map(self, attr: str) -> list[Any]:
        """Return ``getattr(run, attr)`` for every run."""
        return [getattr(run, attr) for run in self.runs]

    def stack(self, field: str, satellite: str = "sat_000") -> np.ndarray:
        """Stack one recorded field of one satellite: ``(runs, samples, width)``."""
        arrays = []
        for index, run in enumerate(self.runs):
            values = run.satellites[satellite].fields.get(field)
            if values is None:
                raise ValueError(f"run {index} did not record {field} for {satellite}")
            arrays.append(np.asarray(values, dtype=np.float64))
        return self._stacked(arrays, field)

    @staticmethod
    def _stacked(arrays: list[np.ndarray], what: str) -> np.ndarray:
        if len({a.shape for a in arrays}) != 1:
            raise ValueError(f"{what} has different shapes across runs: {[a.shape for a in arrays]}")
        return np.stack(arrays, axis=0)

    def _joined(self, names: tuple[str, ...], satellite: str) -> np.ndarray:
        return np.concatenate([self.stack(name, satellite) for name in names], axis=2)

    def stack_time(self, satellite: str = "sat_000") -> np.ndarray:
        """Sample times in seconds from the epoch: ``(runs, samples)``."""
        return self._stacked([run.satellites[satellite].times_s for run in self.runs], "times_s")

    def stack_state(self, satellite: str = "sat_000") -> np.ndarray:
        """True ``[rate, attitude quaternion, wheel momenta]`` per sample, 0.2.2's ``[w, q, h]`` order."""
        return self._joined(("satellite_rate", "satellite_attitude", "satellite_wheel_momenta"), satellite)

    def stack_estimated_state(self, satellite: str = "sat_000") -> np.ndarray:
        """Estimated ``[rate, attitude]`` followed by every recorded bias or augmented estimate.

        The extra fields come in the order of ``ESTIMATE_EXTRA_FIELDS``; every
        run must have recorded the same ones.
        """
        names = ("estimated_rate", "estimated_attitude")
        extras = [tuple(name for name in ESTIMATE_EXTRA_FIELDS if name in run.satellites[satellite].fields)
                  for run in self.runs]
        if len(set(extras)) != 1:
            raise ValueError("runs recorded different estimate fields")
        return self._joined(names + extras[0], satellite)

    def stack_control(self, satellite: str = "sat_000") -> np.ndarray:
        """Commanded ``[magnetic dipole, wheel torque]`` per sample (the recorded ones)."""
        recorded = [tuple(name for name in ("commanded_magnetic_dipole", "commanded_wheel_torque")
                          if name in run.satellites[satellite].fields) for run in self.runs]
        if len(set(recorded)) != 1 or not recorded[0]:
            raise ValueError("every run must record the same commanded_magnetic_dipole/commanded_wheel_torque fields")
        return self._joined(recorded[0], satellite)

    def save(self, path: str | Path) -> Path:
        """Write every run to one HDF5 file (groups ``run_000``, ``run_001``, ...).

        The file carries ``schema_version`` 5 and the root attribute
        ``layout = "SimulationResults"``, which is what :meth:`load` checks.
        """
        import h5py

        path = Path(path)
        with h5py.File(path, "w") as file:
            file.attrs["schema_version"] = SCHEMA_VERSION
            file.attrs["layout"] = "SimulationResults"
            for index, run in enumerate(self.runs):
                group = file.create_group(f"run_{index:03d}")
                run._write(group)
                if self.configs is not None:
                    group.attrs["config"] = json.dumps(self.configs[index])
                if self.run_ids is not None:
                    group.attrs["run_id"] = int(self.run_ids[index])
        return path

    @classmethod
    def load(cls, path: str | Path) -> SimulationResults:
        """Read a file written by :meth:`save` (root attribute ``layout = "SimulationResults"``)."""
        import h5py

        with h5py.File(path, "r") as file:
            check_schema_version(file.attrs.get("schema_version"))
            if file.attrs.get("layout") != "SimulationResults":
                raise ValueError("not a SimulationResults file; use SimulationResult.load")
            groups = [file[name] for name in sorted(file)]
            runs = [SimulationResult._read(group) for group in groups]
            configs = [json.loads(g.attrs["config"]) for g in groups] if "config" in groups[0].attrs else None
            run_ids = [int(g.attrs["run_id"]) for g in groups] if "run_id" in groups[0].attrs else None
        return cls(runs, configs, run_ids)
