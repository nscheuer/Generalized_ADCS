"""Output columns, physical meaning and recording requests for all three backends.

Field names are the shared interface. Convert them to the existing native log
formats once per simulation, outside the integrator. Keep the explicit, typed
ResultsFormat constructor in its historical positional order.
"""

from dataclasses import dataclass
from math import isqrt
from types import MappingProxyType
from typing import Any


@dataclass(frozen=True, slots=True)
class FieldSpec:
    """One recorded array. A named width depends on the satellite or filter.

    start is the first column within the source's packed log, when fixed.
    Python has separate estimator and control masks. Rust needs a control
    mask only. C++ selects its diagnostics by field name.
    """

    source: str
    width: int | str
    unit: str
    frame: str = "none"
    start: int | None = None
    quaternion_order: str | None = None
    python_bit: int = 0
    rust_bit: int = 0

    def fixed_width(self) -> int:
        """Return the known column count for an entry with a variable starting point."""
        if not isinstance(self.width, int):
            raise ValueError(f"column count depends on {self.width}")
        return self.width

    def accepts_width(self, columns: int) -> bool:
        """Validate recorded columns without needing a complete satellite configuration."""
        if isinstance(self.width, int):
            return columns == self.width
        if self.width == "covariance":
            return columns >= 36 and isqrt(columns) ** 2 == columns
        # The saved configuration can omit hardware. Zero devices are valid.
        return True


_BODY_Q = "scalar-first hamilton body-from-inertial"
_TRACKER_Q = "scalar-first hamilton tracker-from-inertial"
_FORCE = FieldSpec("derived", 3, "N", "GCRF")
_TORQUE = FieldSpec("derived", 3, "N m", "body")


def _sensor(name: str, unit: str, frame: str, order: str | None = None) -> dict[str, FieldSpec]:
    spec = FieldSpec("sensor", name, unit, frame, quaternion_order=order)
    return {name + "_clean": spec, name + "_reading": spec}


# Preserve the field iteration order used for validation and reporting.
FIELD_SPECS = MappingProxyType(
    {
        "satellite_attitude": FieldSpec("state", 4, "1", "body", 0, _BODY_Q),
        "satellite_rate": FieldSpec("state", 3, "rad/s", "body", 4),
        "satellite_wheel_momenta": FieldSpec("state", "wheels", "N m s", "wheel axis", 13),
        # The full covariance and augmented columns move with the active layout.
        "estimated_attitude": FieldSpec("estimate", 4, "1", "body", 0, _BODY_Q, python_bit=1),
        "estimated_rate": FieldSpec("estimate", 3, "rad/s", "body", 4, python_bit=2),
        "estimated_covariance": FieldSpec(
            "estimate", "covariance", "state unit products", "state", python_bit=1024
        ),
        "estimated_attitude_covariance": FieldSpec(
            "estimate", 9, "rad^2", "body", 78, python_bit=4
        ),
        "estimated_rate_covariance": FieldSpec(
            "estimate", 9, "(rad/s)^2", "body", 87, python_bit=8
        ),
        "estimated_sensor_biases": FieldSpec("augmented", "biases", "sensor dependent", "sensor"),
        "estimated_inertia": FieldSpec("augmented", 6, "kg m^2", "body"),
        "estimated_residual_dipole": FieldSpec("augmented", 3, "A m^2", "body"),
        "estimated_external_torque": FieldSpec("augmented", 3, "N m", "body"),
        "estimated_position": FieldSpec("orbit", 3, "m", "GCRF", 0),
        "estimated_velocity": FieldSpec("orbit", 3, "m/s", "GCRF", 3),
        "estimated_orbit_covariance": FieldSpec(
            "orbit", 36, "position and velocity unit products", "GCRF", 6
        ),
        "measurement_innovation": FieldSpec(
            "diagnostic", 3, "measurement dependent", "measurement", 43, python_bit=16
        ),
        "measurement_innovation_covariance": FieldSpec(
            "diagnostic", 9, "measurement unit products", "measurement", 46, python_bit=32
        ),
        "normalized_innovation_squared": FieldSpec("diagnostic", 1, "1", start=55, python_bit=64),
        "normalized_estimation_error_squared": FieldSpec(
            "diagnostic", 1, "1", start=56, python_bit=128
        ),
        "measurement_residual": FieldSpec(
            "diagnostic", 3, "measurement dependent", "measurement", 57, python_bit=256
        ),
        "kalman_gain": FieldSpec(
            "diagnostic", 18, "state / measurement", "measurement to state", 60, python_bit=512
        ),
        "expected_reading_missing": FieldSpec(
            "diagnostic", "fine sensors", "ADCS ticks", python_bit=2048
        ),
        "skipped_measurements": FieldSpec("diagnostic", "sensors", "updates", python_bit=4096),
        "satellite_position": FieldSpec("state", 3, "m", "GCRF", 7),
        "satellite_velocity": FieldSpec("state", 3, "m/s", "GCRF", 10),
        "relative_sun_vector": FieldSpec("derived", 3, "m", "GCRF"),
        "relative_earth_vector": FieldSpec("derived", 3, "m", "GCRF"),
        "atmospheric_density": FieldSpec("derived", 1, "kg/m^3"),
        "relative_atmospheric_velocity": FieldSpec("derived", 3, "m/s", "GCRF"),
        "magnetic_field": FieldSpec("derived", 3, "T", "GCRF"),
        "eclipse_state": FieldSpec("derived", 1, "1"),
        "gravity_force": _FORCE,
        "aerodynamic_force": _FORCE,
        "solar_radiation_force": _FORCE,
        "J2_force": _FORCE,
        "J3_force": _FORCE,
        "J4_force": _FORCE,
        "J5_force": _FORCE,
        "J6_force": _FORCE,
        "lunisolar_force": _FORCE,
        "gravity_gradient_torque": _TORQUE,
        "aerodynamic_torque": _TORQUE,
        "solar_radiation_torque": _TORQUE,
        "magnetic_torque": _TORQUE,
        "disturbance_torque": _TORQUE,
        "body_fixed_force": _FORCE,
        "body_fixed_torque": _TORQUE,
        "thruster_force": _FORCE,
        "thruster_torque": _TORQUE,
        "magnetorquer_torque": _TORQUE,
        "reaction_wheel_torque": _TORQUE,
        "environmental_force": _FORCE,
        "environmental_torque": _TORQUE,
        "AOCS_force": _FORCE,
        "AOCS_torque": _TORQUE,
        "total_force": _FORCE,
        "total_torque": _TORQUE,
        **_sensor("gyroscope", "rad/s", "sensor"),
        **_sensor("magnetometer", "T", "sensor"),
        **_sensor("autonomous_star_tracker", "1", "tracker", _TRACKER_Q),
        **_sensor("coarse_sun_sensor", "configured sensitivity", "none"),
        **_sensor("fine_sun_sensor", "rad", "sensor"),
        **_sensor("fine_earth_sensor", "rad", "sensor"),
        **_sensor("gnss", "m, m/s", "GCRF"),
        **_sensor("accelerometer", "m/s^2", "sensor"),
        "wheel_speed_reading": FieldSpec("encoder", "wheels", "rad/s", "wheel axis"),
        "sensor_biases": FieldSpec("sensor bias", "bias components", "sensor dependent", "sensor"),
        "obc_mode": FieldSpec("mode", 1, "1"),
        "adcs_mode": FieldSpec("mode", 1, "1"),
        "adcs_goal": FieldSpec("mode", 1, "1"),
        # Python stores both goal fields under bit 1 and the thruster mask
        # in the mode trace. Rust keeps distinct goal bits and uses bit 512
        # for thrusters. Leave its unused bit 256 free.
        "goal_attitude": FieldSpec("control", 4, "1", "body", 0, _BODY_Q, python_bit=1, rust_bit=1),
        "goal_rate": FieldSpec("control", 3, "rad/s", "body", 4, python_bit=1, rust_bit=2),
        "feedforward_torque": FieldSpec("control", 3, "N m", "body", 7, python_bit=2, rust_bit=4),
        "feedforward_attitude": FieldSpec(
            "control", 4, "1", "body", 10, _BODY_Q, python_bit=4, rust_bit=8
        ),
        "feedforward_rate": FieldSpec("control", 3, "rad/s", "body", 14, python_bit=8, rust_bit=16),
        "reference_torque": FieldSpec("control", 3, "N m", "body", 17, python_bit=16, rust_bit=32),
        "commanded_wheel_torque": FieldSpec(
            "control", "wheels", "N m", "wheel axis", python_bit=32, rust_bit=64
        ),
        "commanded_magnetic_dipole": FieldSpec(
            "control", "magnetorquers", "A m^2", "magnetorquer axis", python_bit=64, rust_bit=128
        ),
        "thruster_enabled": FieldSpec("control", "thrusters", "1", rust_bit=512),
    }
)


def fields_from(*sources: str) -> tuple[str, ...]:
    return tuple(name for name, spec in FIELD_SPECS.items() if spec.source in sources)


RESULT_FIELDS = tuple(FIELD_SPECS)
SENSOR_FIELDS = frozenset(fields_from("sensor"))
CORE_ESTIMATES = frozenset(fields_from("estimate"))
NAN_WITHOUT_ESTIMATOR = CORE_ESTIMATES.union(fields_from("diagnostic"))
ESTIMATE_FIELDS = NAN_WITHOUT_ESTIMATOR.union(fields_from("augmented", "orbit"))
MODE_AND_CONTROL_FIELDS = fields_from("mode", "control")
_DIAGNOSTICS = ESTIMATE_FIELDS.union(MODE_AND_CONTROL_FIELDS)


def packed_columns(*sources: str) -> dict[str, slice]:
    """Column slices within a packed log. A trailing variable block runs to the end."""
    columns = {}
    for name in fields_from(*sources):
        spec = FIELD_SPECS[name]
        if spec.start is not None:
            stop = spec.start + spec.width if isinstance(spec.width, int) else None
            columns[name] = slice(spec.start, stop)
    return columns


def requested_diagnostics(resultsformat: Any) -> set[str]:
    """Names selected by the C++ recorder and the Python and Rust mask adapters."""
    return {name for name in _DIAGNOSTICS if getattr(resultsformat, name, False)}


def python_log_flags(resultsformat: Any) -> tuple[int, int]:
    estimator = control = 0
    for name in requested_diagnostics(resultsformat):
        spec = FIELD_SPECS[name]
        if spec.source == "control":
            control |= spec.python_bit
        else:
            estimator |= spec.python_bit
    return estimator, control


def rust_control_flags(resultsformat: Any) -> int:
    control = 0
    for name in requested_diagnostics(resultsformat):
        control |= FIELD_SPECS[name].rust_bit
    return control
