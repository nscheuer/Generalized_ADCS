"""Convert sensor configuration once, then execute the native estimator loop."""
import numpy as np
from .attitude_estimator import AttitudeBatchedUKF, AttitudeEKF, AttitudeMEKF, AttitudeSequentialSRUKF, AttitudeSequentialUKF, Sensor, sample, sample_batched_ukf, sample_ekf, sample_srukf, sample_ukf


def sample_estimator(times, vectors, rows, adcs, interval, format):
    if isinstance(adcs.estimator, AttitudeMEKF):
        sampler = sample
    elif isinstance(adcs.estimator, AttitudeEKF):
        sampler = sample_ekf
    elif isinstance(adcs.estimator, AttitudeSequentialUKF):
        sampler = sample_ukf
    elif isinstance(adcs.estimator, AttitudeBatchedUKF):
        sampler = sample_batched_ukf
    elif isinstance(adcs.estimator, AttitudeSequentialSRUKF):
        sampler = sample_srukf
    else:
        raise TypeError(f"unsupported estimator: {type(adcs.estimator).__name__}")
    fields = {name for name in (
        'estimated_attitude', 'estimated_rate', 'estimated_covariance',
        'estimated_attitude_covariance', 'estimated_rate_covariance',
        'measurement_innovation', 'measurement_innovation_covariance',
        'normalized_innovation_squared', 'normalized_estimation_error_squared',
        'measurement_residual', 'kalman_gain') if getattr(format, name, False)}
    devices, blocks, offsets = [], [], {}
    total = 0
    _SENSOR_MAP = {
        'Gyroscope': ('gyroscope_reading', 3, 0),
        'Magnetometer': ('magnetometer_reading', 3, 1),
        'AutonomousStarTracker': ('autonomous_star_tracker_reading', 4, 2),
        'CoarseSunSensor': ('coarse_sun_sensor_reading', 1, 3),
        'FineSunSensor': ('fine_sun_sensor_reading', 2, 4),
        'FineEarthSensor': ('fine_earth_sensor_reading', 2, 5),
    }
    for sensor in adcs.sensors:
        name = type(sensor).__name__
        spec = _SENSOR_MAP.get(name)
        if spec is None:
            continue
        field, width, code = spec
        offset = offsets.get(field, 0)
        offsets[field] = offset + width
        native = Sensor()
        native.code = code
        native.orientation = sensor.orientation
        native.misalignment = sensor.misalignment
        if code == 3:
            native.bias = np.array([float(sensor.bias), 0.0, 0.0])
            native.normal = sensor.normal
            native.sensitivity = float(sensor.sensitivity)
            native.saturation = float(sensor.saturation_value)
            native.noise_std = float(sensor.noise_std)
        elif code in (4, 5):
            native.bias = np.array([float(sensor.bias[0]), float(sensor.bias[1]), 0.0])
            nc = np.zeros((3, 3))
            nc[:2, :2] = sensor.noise_cholesky
            native.noise_cholesky = nc
            native.fov = sensor.fov_half_angles
        elif code == 2:
            native.noise_cholesky = sensor.noise_cholesky
        else:
            native.bias = sensor.bias
            native.noise_cholesky = sensor.noise_cholesky
            if code == 1:
                native.saturation = float(sensor.saturation_value)
        native.enabled = sensor.enabled
        native.offset = total
        total += width
        devices.append(native)
        blocks.append(rows[field][:, offset:offset + width])
    readings = np.concatenate(blocks, axis=1) if blocks else np.empty((len(times), 0))
    rows.update(sampler(adcs.estimator, times, vectors, readings, devices, interval, fields))
