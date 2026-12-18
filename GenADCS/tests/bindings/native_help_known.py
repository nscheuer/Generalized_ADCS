"""Bindings that test_native_help.py still accepts without help text.

Each list holds the names of one extension module. Add the help text to the
binding and delete its entry: the test fails for an entry that passes, so
these lists only shrink.
"""

from __future__ import annotations

# C++ (pybind11). A constructor would be listed as Class.__init__.
CPP_KNOWN: dict[str, frozenset[str]] = {
    "hardware.ADCS_subsystem.estimator.attitude_estimator._attitude_estimator": frozenset(
        {
            "direction_attitude_jacobian",
            "direction_bias_jacobian",
            "direction_prediction",
            "ekf_tracker_jacobian",
            "ekf_tracker_residual",
            "mekf_tracker_jacobian",
            "mekf_tracker_residual",
        }
    ),
}

# Rust (PyO3). The text of a class also serves its constructor. These are bound in
# hardware/ADCS_subsystem/sensors (sensor_py.rs, kernels_py.rs, coarse_sun_sensor_py.rs),
# which PR #902 is changing: add their text once it is merged.
RUST_KNOWN: dict[str, frozenset[str]] = {
    "hardware.ADCS_subsystem._subsystem": frozenset(
        {
            "CoarseSunSensor.earthshine_measurement",
            "Sensor",
            "Sensor.advance_bias",
            "Sensor.availability",
            "coarse_sun_available",
            "coarse_sun_information",
            "earthshine_measurement",
            "fine_direction_available",
            "fine_direction_measurement",
            "gnss_measurement",
            "magnetometer_information",
            "rate_measurement",
            "scalar_sun_measurement",
            "small_rotation_noise_quaternion_from_cholesky",
            "star_tracker_information",
            "star_tracker_measurement",
            "star_tracker_mrp_jacobian",
            "star_tracker_residual",
            "vector_measurement",
        }
    ),
}

# The class text of the eight sensors is added by PR #902. Until it is merged
# these may fail or pass. Delete this list once it is merged.
SENSORS_PENDING: dict[str, dict[str, frozenset[str]]] = {
    "cpp": {
        "hardware.ADCS_subsystem._adcs_subsystem": frozenset(
            {
                "Accelerometer",
                "AutonomousStarTracker",
                "CoarseSunSensor",
                "FineEarthSensor",
                "FineSunSensor",
                "GNSS",
                "Gyroscope",
                "Magnetometer",
            }
        )
    },
    "rust": {
        "hardware.ADCS_subsystem._subsystem": frozenset(
            {
                "Accelerometer",
                "AutonomousStarTracker",
                "CoarseSunSensor",
                "FineEarthSensor",
                "FineSunSensor",
                "GNSS",
                "Gyroscope",
                "Magnetometer",
            }
        )
    },
}
