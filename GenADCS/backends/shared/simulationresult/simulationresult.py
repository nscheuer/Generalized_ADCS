"""Backend-independent, numeric simulation output and HDF5 persistence."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
import json
import re

import numpy as np

from .satellite_configuration import to_satellite as rebuild_satellite

RESULT_FIELDS = (
    "satellite_attitude", "satellite_rate", "satellite_wheel_momenta",
    "estimated_attitude", "estimated_rate", "estimated_covariance",
    "estimated_attitude_covariance", "estimated_rate_covariance",
    "estimated_sensor_biases", "estimated_inertia",
    "estimated_residual_dipole", "estimated_external_torque",
    "measurement_innovation", "measurement_innovation_covariance",
    "normalized_innovation_squared", "normalized_estimation_error_squared",
    "measurement_residual", "kalman_gain", "expected_reading_missing",
    "satellite_position", "satellite_velocity", "relative_sun_vector",
    "relative_earth_vector", "atmospheric_density", "relative_atmospheric_velocity",
    "magnetic_field", "eclipse_state", "gravity_force", "aerodynamic_force",
    "solar_radiation_force", "J2_force", "J3_force", "J4_force",
    "J5_force", "J6_force", "lunisolar_force",
    "gravity_gradient_torque", "aerodynamic_torque", "solar_radiation_torque",
    "magnetic_torque", "total_force", "total_torque",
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
)

SENSOR_FIELDS = frozenset(name for name in RESULT_FIELDS if name.endswith(("_clean", "_reading")))


@dataclass(slots=True)
class SatelliteResult:
    """Samples for one satellite at elapsed times in seconds."""

    times_s: np.ndarray
    fields: dict[str, np.ndarray]
    satellite_config: dict
    _backend: str = field(default="", init=False, repr=False)

    def to_satellite(self, allow_custom: bool = False, partial: bool = False):
        """Rebuild the satellite hardware that produced these samples.

        The rebuilt satellite has the same geometry, actuators (names and
        ``enabled`` flags included), sensors, estimator, controller, ADCS state
        machine, OBC and satellite state machine, built with the same
        backend's classes, so simulating it again from the same initial state
        and seed gives the same samples. ``allow_custom`` imports and runs
        custom classes named in the file; pass it only for files you trust.
        ``partial=True`` rebuilds what was saved when the run could not save
        every part (the block's ``"unsaved"`` entry says which).
        """
        return rebuild_satellite(self.satellite_config, self._backend, allow_custom=allow_custom, partial=partial)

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
                     else None if name in ("satellite_wheel_momenta", "commanded_wheel_torque", "commanded_magnetic_dipole", "estimated_sensor_biases", "expected_reading_missing")
                     else 6 if name == "estimated_inertia"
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


@dataclass(slots=True)
class SimulationResult:
    """Run metadata and samples indexed by satellite IDs such as ``sat_000``.

    The epoch is a Julian date stored once for the run. Each satellite's
    sample times are elapsed seconds from that epoch. Samples are taken at
    step zero and every ``N`` full ``dt`` intervals.

    ``run_config`` is the ``GenADCS.RunConfig`` document of the call that
    made the result, or ``None``; ``RunConfig.from_result`` reruns it. When
    ``simulate()`` could not record it, ``run_config_skipped`` says why (it is
    not written to files).
    """

    epoch_jd: float
    N: int
    backend: str
    satellites: dict[str, SatelliteResult]
    run_config: dict | None = None
    run_config_skipped: str | None = field(default=None, compare=False, repr=False)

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

    def save(self, path: str | Path) -> Path:
        """Write one HDF5 group per satellite and the run configuration."""
        import h5py

        path = Path(path)
        with h5py.File(path, "w") as file:
            file.attrs["schema_version"] = SCHEMA_VERSION
            self._write(file)
        return path

    def _write(self, group) -> None:
        group.attrs["backend"] = self.backend
        group.attrs["N"] = self.N
        group.attrs["epoch_jd"] = self.epoch_jd
        group.attrs["sampling"] = "initial and every Nth full dt interval"
        if self.run_config is not None:
            group.attrs["run_config"] = json.dumps(self.run_config)
        for key, satellite in self.satellites.items():
            sat_group = group.create_group(key)
            sat_group.attrs["satellite_config"] = json.dumps(satellite.satellite_config)
            sat_group.create_dataset("times_s", data=satellite.times_s)
            for name, value in satellite.fields.items():
                sat_group.create_dataset(name, data=value)

    @classmethod
    def load(cls, path: str | Path) -> SimulationResult:
        """Read run metadata and all satellite groups; ``run_config`` is ``None`` when the file has none."""
        import h5py

        with h5py.File(path, "r") as file:
            check_schema_version(file.attrs.get("schema_version"))
            if file.attrs.get("layout") == "SimulationResults":
                raise ValueError(f"{path} holds several runs; use SimulationResults.load")
            return cls._read(file)

    @classmethod
    def _read(cls, group) -> SimulationResult:
        satellites = {}
        for key, sat_group in group.items():
            fields = {name: sat_group[name][...] for name in sat_group if name != "times_s"}
            satellites[key] = SatelliteResult(sat_group["times_s"][...], fields,
                                              json.loads(sat_group.attrs["satellite_config"]))
        run_config = group.attrs.get("run_config")
        return cls(epoch_jd=float(group.attrs["epoch_jd"]), N=int(group.attrs["N"]),
                   backend=str(group.attrs["backend"]), satellites=satellites,
                   run_config=None if run_config is None else json.loads(run_config))


#: HDF5 schema written and read by ``save``/``load``. The ``run_config`` root
#: attribute is an optional addition to it; readers that do not know it skip it.
SCHEMA_VERSION = 5


def check_schema_version(version) -> None:
    """Raise ``ValueError`` unless ``version`` is the schema this GenADCS reads."""
    if hasattr(version, "item"):
        version = version.item()
    if version != SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported SimulationResult HDF5 schema version {version!r}; "
            f"this GenADCS reads version {SCHEMA_VERSION}"
        )
