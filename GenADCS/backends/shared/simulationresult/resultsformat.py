"""Select recorded fields and full-dt sampling interval for a simulation."""

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any

from .field_specs import FIELD_SPECS


@dataclass(frozen=True, slots=True)
class ResultsFormat:
    """Select output arrays and their common recording interval.

    Each Boolean option selects the field of the same name. By default
    the simulation records attitude, body rate and wheel momenta. The
    positive integer ``N`` sets the spacing to ``N * dt`` seconds from time
    zero. Sensor sampling follows the independent ``ADCSSubsystem.N``.
    Coupled DOP853 interpolates output inside accepted steps. Changing
    ``N`` alone leaves the integration steps and control schedule unchanged.
    Set the propagator's ``max_step`` to limit the internal step size.

    Force fields are in newtons in the inertial (GCRS) frame. Torque fields are
    in newton metres in the body frame, about the centre of mass. Each
    ``DynamicsConfig`` model has its own field, and three aggregates sum them:

    * ``gravity_force`` = two-body central gravity, a field of its own;
    * ``environmental_force`` = the perturbing forces only: ``J2_force`` ...
      ``J6_force`` + ``lunisolar_force`` + ``aerodynamic_force``
      + ``solar_radiation_force`` + ``body_fixed_force``. Central gravity is
      recorded separately in ``gravity_force``.
    * ``AOCS_force`` = ``thruster_force``;
    * ``total_force`` = ``gravity_force`` + ``environmental_force``
      + ``AOCS_force``. When the solver integrates the orbit from these forces,
      ``total_force / mass`` gives the acceleration of the centre of mass.
      SGP4 prescribes the orbit independently, so the recorded force can
      differ from mass times the trajectory's acceleration.
    * ``environmental_torque`` = ``gravity_gradient_torque``
      + ``aerodynamic_torque`` + ``solar_radiation_torque``
      + ``magnetic_torque`` (residual dipole) + ``disturbance_torque``
      (``ConstantTorqueModel``) + ``body_fixed_torque``;
    * ``AOCS_torque`` = ``thruster_torque`` + ``magnetorquer_torque``
      + ``reaction_wheel_torque`` (the motor torque of the wheels on the body);
    * ``total_torque`` = ``environmental_torque`` + ``AOCS_torque``. Central
      gravity exerts no torque, so the torque sums have no such split.

    ``thruster_enabled`` has one column per thruster (1 enabled, 0 disabled).
    An enabled thruster can produce zero thrust if its bias cancels the
    nominal thrust.
    """

    #: Read-only descriptions shared by every backend. Not a constructor option.
    field_specs = FIELD_SPECS

    satellite_attitude: bool = True
    satellite_rate: bool = True
    satellite_wheel_momenta: bool = True
    satellite_position: bool = False
    satellite_velocity: bool = False
    relative_sun_vector: bool = False
    relative_earth_vector: bool = False
    atmospheric_density: bool = False
    relative_atmospheric_velocity: bool = False
    magnetic_field: bool = False
    eclipse_state: bool = False
    gravity_force: bool = False
    aerodynamic_force: bool = False
    solar_radiation_force: bool = False
    J2_force: bool = False
    J3_force: bool = False
    J4_force: bool = False
    J5_force: bool = False
    J6_force: bool = False
    lunisolar_force: bool = False
    gravity_gradient_torque: bool = False
    aerodynamic_torque: bool = False
    solar_radiation_torque: bool = False
    magnetic_torque: bool = False
    disturbance_torque: bool = False
    body_fixed_force: bool = False
    body_fixed_torque: bool = False
    total_force: bool = False
    total_torque: bool = False
    gyroscope_clean: bool = False
    gyroscope_reading: bool = False
    magnetometer_clean: bool = False
    magnetometer_reading: bool = False
    autonomous_star_tracker_clean: bool = False
    autonomous_star_tracker_reading: bool = False
    coarse_sun_sensor_clean: bool = False
    coarse_sun_sensor_reading: bool = False
    fine_sun_sensor_clean: bool = False
    fine_sun_sensor_reading: bool = False
    fine_earth_sensor_clean: bool = False
    fine_earth_sensor_reading: bool = False
    gnss_clean: bool = False
    gnss_reading: bool = False
    accelerometer_clean: bool = False
    accelerometer_reading: bool = False
    N: int = 1
    estimated_attitude: bool = False
    estimated_rate: bool = False
    estimated_covariance: bool = False
    estimated_attitude_covariance: bool = False
    estimated_rate_covariance: bool = False
    estimated_sensor_biases: bool = False
    estimated_inertia: bool = False
    estimated_residual_dipole: bool = False
    estimated_external_torque: bool = False
    estimated_position: bool = False
    estimated_velocity: bool = False
    estimated_orbit_covariance: bool = False
    measurement_innovation: bool = False
    measurement_innovation_covariance: bool = False
    normalized_innovation_squared: bool = False
    normalized_estimation_error_squared: bool = False
    measurement_residual: bool = False
    kalman_gain: bool = False
    expected_reading_missing: bool = False
    obc_mode: bool = False
    adcs_mode: bool = False
    adcs_goal: bool = False
    goal_attitude: bool = False
    goal_rate: bool = False
    feedforward_torque: bool = False
    feedforward_attitude: bool = False
    feedforward_rate: bool = False
    reference_torque: bool = False
    commanded_wheel_torque: bool = False
    commanded_magnetic_dipole: bool = False
    thruster_enabled: bool = False
    # Fields added in 3.0 after the 0.2 order are appended here, so that
    # positional ResultsFormat(...) calls keep their meaning.
    thruster_force: bool = False
    thruster_torque: bool = False
    magnetorquer_torque: bool = False
    reaction_wheel_torque: bool = False
    environmental_force: bool = False
    environmental_torque: bool = False
    AOCS_force: bool = False
    AOCS_torque: bool = False
    skipped_measurements: bool = False
    sensor_biases: bool = False
    wheel_speed_reading: bool = False

    def __post_init__(self) -> None:
        if isinstance(self.N, bool) or not isinstance(self.N, int) or self.N < 1:
            raise ValueError("N must be a positive integer")
        for name in FIELD_SPECS:
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"{name} must be a bool")


def estimators_of(satellite: Any, attribute: str) -> list[Any]:
    """The subsystem estimator and every state-machine mode estimator, ``attribute`` being
    ``"estimator"`` or ``"orbit_estimator"``."""
    adcs = getattr(satellite, "adcs", None)
    found = [getattr(adcs, attribute, None)]
    machines = [getattr(adcs, "state_machine", None)]
    machines.append(getattr(getattr(satellite, "obc", None), "state_machine", None))
    for machine in machines:
        for mode in getattr(machine, "modes", None) or ():
            found.append(getattr(mode, attribute, None))
    return [e for e in found if e is not None]


def fleet_results_format(
    resultsformat: ResultsFormat | None, satellites: Sequence[Any]
) -> ResultsFormat:
    """Collect shared attitude requests before checking the first satellite.

    Orbit diagnostics stay local to the member that requested them.
    """
    fmt = ResultsFormat() if resultsformat is None else resultsformat
    fields = {
        name: True
        for satellite in satellites
        for estimator in estimators_of(satellite, "estimator")
        for name in getattr(estimator, "record", ()) or ()
    }
    return replace(fmt, **fields) if fields else fmt


def with_orbit_record(resultsformat: ResultsFormat, satellite: Any) -> ResultsFormat:
    """Add only this member's orbit-estimator requests to the common fields."""
    estimator = getattr(getattr(satellite, "adcs", None), "orbit_estimator", None)
    if estimator is None or not estimator.record:
        return resultsformat
    return replace(resultsformat, **{name: True for name in estimator.record})


def single_results_format(resultsformat: ResultsFormat | None, satellite: Any) -> ResultsFormat:
    """Include the same mode, subsystem and orbit requests as a one-member fleet."""
    return with_orbit_record(fleet_results_format(resultsformat, (satellite,)), satellite)
