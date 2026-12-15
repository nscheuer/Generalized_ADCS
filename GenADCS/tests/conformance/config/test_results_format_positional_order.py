"""ResultsFormat keeps the field order of 0.2/3.0 before the force and torque fields were added.

Fields added later are appended at the end, so a positional call
ResultsFormat(True, True, ...) still selects the same outputs. The list
below is the order before those fields existed.
"""

from dataclasses import fields

from GenADCS.backends.shared.simulationresult.resultsformat import ResultsFormat

ORIGINAL_ORDER = ['satellite_attitude', 'satellite_rate', 'satellite_wheel_momenta', 'satellite_position', 'satellite_velocity', 'relative_sun_vector', 'relative_earth_vector', 'atmospheric_density', 'relative_atmospheric_velocity', 'magnetic_field', 'eclipse_state', 'gravity_force', 'aerodynamic_force', 'solar_radiation_force', 'J2_force', 'J3_force', 'J4_force', 'J5_force', 'J6_force', 'lunisolar_force', 'gravity_gradient_torque', 'aerodynamic_torque', 'solar_radiation_torque', 'magnetic_torque', 'disturbance_torque', 'body_fixed_force', 'body_fixed_torque', 'total_force', 'total_torque', 'gyroscope_clean', 'gyroscope_reading', 'magnetometer_clean', 'magnetometer_reading', 'autonomous_star_tracker_clean', 'autonomous_star_tracker_reading', 'coarse_sun_sensor_clean', 'coarse_sun_sensor_reading', 'fine_sun_sensor_clean', 'fine_sun_sensor_reading', 'fine_earth_sensor_clean', 'fine_earth_sensor_reading', 'gnss_clean', 'gnss_reading', 'accelerometer_clean', 'accelerometer_reading', 'N', 'estimated_attitude', 'estimated_rate', 'estimated_covariance', 'estimated_attitude_covariance', 'estimated_rate_covariance', 'estimated_sensor_biases', 'estimated_inertia', 'estimated_residual_dipole', 'estimated_external_torque', 'estimated_position', 'estimated_velocity', 'estimated_orbit_covariance', 'measurement_innovation', 'measurement_innovation_covariance', 'normalized_innovation_squared', 'normalized_estimation_error_squared', 'measurement_residual', 'kalman_gain', 'expected_reading_missing', 'obc_mode', 'adcs_mode', 'adcs_goal', 'goal_attitude', 'goal_rate', 'feedforward_torque', 'feedforward_attitude', 'feedforward_rate', 'reference_torque', 'commanded_wheel_torque', 'commanded_magnetic_dipole']


def test_original_fields_keep_their_positions():
    names = [f.name for f in fields(ResultsFormat) if f.init]
    assert names[: len(ORIGINAL_ORDER)] == ORIGINAL_ORDER


def test_a_positional_call_selects_the_same_field():
    position = ORIGINAL_ORDER.index("total_force")
    args = [False] * position + [True]
    rf = ResultsFormat(*args)
    assert rf.total_force is True
    assert rf.thruster_force is False and rf.environmental_force is False
