"""Convert sensor configuration once, then execute the native estimator loop."""
import numpy as np
from .attitude_estimator import (
    AttitudeBatchedUKF,
    AttitudeEKF,
    AttitudeMEKF,
    AttitudeSequentialSRUKF,
    AttitudeSequentialUKF,
    AugmentedAttitudeMEKF,
    AugmentedAttitudeSRUKF,
    AugmentedAttitudeUKF,
    Sensor,
    sample,
    sample_augmented_mekf,
    sample_augmented_srukf,
    sample_augmented_ukf,
    sample_batched_ukf,
    sample_ekf,
    sample_srukf,
    sample_ukf,
)


def sample_estimator(times, vectors, rows, adcs, interval, format, satellite=None, environment=None):
    is_augmented = isinstance(
        adcs.estimator,
        (AugmentedAttitudeMEKF, AugmentedAttitudeUKF, AugmentedAttitudeSRUKF),
    )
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
    elif isinstance(adcs.estimator, AugmentedAttitudeMEKF):
        sampler = sample_augmented_mekf
    elif isinstance(adcs.estimator, AugmentedAttitudeUKF):
        sampler = sample_augmented_ukf
    elif isinstance(adcs.estimator, AugmentedAttitudeSRUKF):
        sampler = sample_augmented_srukf
    else:
        raise TypeError(f"unsupported estimator: {type(adcs.estimator).__name__}")
    fields = {name for name in (
        'estimated_attitude', 'estimated_rate', 'estimated_covariance',
        'estimated_attitude_covariance', 'estimated_rate_covariance',
        'estimated_sensor_biases', 'estimated_inertia',
        'estimated_residual_dipole', 'estimated_external_torque',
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
        native.estimate_bias = bool(getattr(sensor, 'estimate_bias', False))
        native.offset = total
        total += width
        devices.append(native)
        blocks.append(rows[field][:, offset:offset + width])
    readings = np.concatenate(blocks, axis=1) if blocks else np.empty((len(times), 0))
    if not is_augmented:
        rows.update(sampler(adcs.estimator, times, vectors, readings, devices, interval, fields))
        return

    sat_inertia = getattr(satellite, 'inertia', None) if satellite is not None else None
    n_rows = len(times)
    applied_torques = np.zeros((n_rows, 3), dtype=float)
    wheel_momenta = np.zeros((n_rows, 3), dtype=float)
    mag_fields_i = np.full((n_rows, 3), np.nan, dtype=float)

    if satellite is not None:
        wheels = getattr(satellite, 'reaction_wheels', ()) or ()
        cmd_wheel = rows.get('commanded_wheel_torque')
        wheel_h_rows = rows.get('satellite_wheel_momenta')
        if wheel_h_rows is None and vectors.shape[1] > 13:
            wheel_h_rows = vectors[:, 13:]
        for w_i, wheel in enumerate(wheels):
            axis = np.asarray(wheel.spin_axis, dtype=float)
            if cmd_wheel is not None and w_i < cmd_wheel.shape[1]:
                applied_torques += cmd_wheel[:, w_i:w_i + 1] * axis[None, :]
            if wheel_h_rows is not None and w_i < wheel_h_rows.shape[1]:
                wheel_momenta += wheel_h_rows[:, w_i:w_i + 1] * axis[None, :]

    mag_model = getattr(environment, 'magnetic_field', None) if environment is not None else None
    if mag_model is None and environment is not None:
        mag_model = getattr(environment, 'magnetic_field_model', None)
    if mag_model is not None:
        epoch_jd = float(getattr(environment, 'epoch_jd', 0.0))
        if epoch_jd == 0.0 and 'julian_date' in rows:
            jds = rows['julian_date']
        else:
            jds = None
        for r_idx in range(n_rows):
            pos = vectors[r_idx, 7:10]
            jd = float(jds[r_idx]) if jds is not None else epoch_jd + float(times[r_idx]) / 86400.0
            mag_fields_i[r_idx] = mag_model.field_inertial_tesla(pos, jd)

    if satellite is not None and 'commanded_magnetic_dipole' in rows:
        mtqs = getattr(satellite, 'magnetorquers', ()) or ()
        cmd_mtq = rows['commanded_magnetic_dipole']
        for r_idx in range(n_rows):
            if not np.all(np.isfinite(mag_fields_i[r_idx])):
                continue
            mtq_dipole = np.zeros(3, dtype=float)
            for m_i, mtq in enumerate(mtqs):
                if m_i < cmd_mtq.shape[1]:
                    mtq_dipole += np.asarray(mtq.axis, dtype=float) * cmd_mtq[r_idx, m_i]
            q_true = vectors[r_idx, :4]
            w_q, x_q, y_q, z_q = q_true / np.linalg.norm(q_true)
            r_bi = np.array([
                [w_q*w_q + x_q*x_q - y_q*y_q - z_q*z_q, 2*(x_q*y_q - w_q*z_q), 2*(x_q*z_q + w_q*y_q)],
                [2*(x_q*y_q + w_q*z_q), w_q*w_q - x_q*x_q + y_q*y_q - z_q*z_q, 2*(y_q*z_q - w_q*x_q)],
                [2*(x_q*z_q - w_q*y_q), 2*(y_q*z_q + w_q*x_q), w_q*w_q - x_q*x_q - y_q*y_q + z_q*z_q],
            ])
            applied_torques[r_idx] += np.cross(mtq_dipole, r_bi @ mag_fields_i[r_idx])

    rows.update(sampler(
        adcs.estimator,
        times,
        vectors,
        readings,
        devices,
        interval,
        fields,
        satellite_inertia=sat_inertia,
        applied_torques=applied_torques,
        wheel_momenta=wheel_momenta,
        mag_fields_i=mag_fields_i,
    ))
