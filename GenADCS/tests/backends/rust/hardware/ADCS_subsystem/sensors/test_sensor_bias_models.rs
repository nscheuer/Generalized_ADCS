//! Sensors with a bias model read `(1 + f) h + b` and advance `b` in closed form.
use crate::sensors::{
    Accelerometer, CoarseSunSensor, FineEarthSensor, Gyroscope, Magnetometer,
    NativeFineSunSensor as FineSunSensor, GNSS,
};
use bias_native::bias::Bias;
use bias_native::{
    NativeFixedBias as FixedBias, NativeLinearDrift as LinearDrift,
    NativeRandomWalkBias as RandomWalkBias, NativeScaleFactorError as ScaleFactorError,
};

const IDENTITY: [f64; 4] = [1.0, 0.0, 0.0, 0.0];

fn noise() -> Vec<Vec<f64>> {
    vec![vec![1e-8, 0., 0.], vec![0., 1e-8, 0.], vec![0., 0., 1e-8]]
}
fn close(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-14 * b.abs().max(1.0)
}
fn model(bias: &[f64]) -> Bias {
    let n = bias.len();
    Bias::new(
        bias.to_vec(),
        vec![0.0; n],
        vec![f64::NEG_INFINITY; n],
        vec![f64::INFINITY; n],
        vec![n],
    )
    .unwrap()
}
fn gyroscope(limit: f64, bias: [f64; 3]) -> Gyroscope {
    Gyroscope::new(&[0.; 3], &IDENTITY, &IDENTITY, limit, &noise(), &bias).unwrap()
}

#[test]
fn gyroscope_reads_scaled_rate_plus_bias() {
    let (rate, offset, gain) = ([0.1, -0.2, 0.3], [0.01, -0.02, 0.03], [0.01, 0.0, -0.02]);
    let mut sensor = gyroscope(100.0, [0.; 3]);
    sensor
        .set_bias_model(
            &model(&offset)
                .with_scale_factor_error(gain.to_vec())
                .unwrap(),
        )
        .unwrap();
    let biased = sensor.noiseless_biased_measurement(rate);
    for i in 0..3 {
        assert!(close(biased[i], (1.0 + gain[i]) * rate[i] + offset[i]));
    }
    assert_eq!(sensor.noiseless_biasfree_measurement(rate), rate);
    assert_eq!(sensor.sensor.bias, offset);

    // Saturation applies to the scaled value: 1.1 * 0.24 = 0.264 > 0.25.
    let mut limited = gyroscope(0.25, [0.; 3]);
    limited
        .set_bias_model(&ScaleFactorError::new(0.1).unwrap().to_bias(1))
        .unwrap();
    let saturated = limited.noiseless_biased_measurement([0.24, -0.24, 0.1]);
    assert_eq!((saturated[0], saturated[1]), (0.25, -0.25));
    assert!(close(saturated[2], 0.11));
    assert_eq!(
        limited.noiseless_biasfree_measurement([0.24, -0.24, 0.1])[0],
        0.24
    );
}

#[test]
fn changing_the_device_seed_keeps_the_bias_and_its_tick() {
    let mut gyro = gyroscope(100.0, [0.; 3]);
    gyro.set_bias_model(&RandomWalkBias::new(1.0, 0.0).unwrap().to_bias(1))
        .unwrap();
    // Independent reference from test_sensor_noise_keying.py, stream 0xC0000100.
    let first = [0.6265900952715426, -0.32938360584603615, 1.4391787022470361];
    let second = [0.24886572610192337, 0.5517534402567172, -0.8888258919800915];
    gyro.reset_noise_seed(17);
    gyro.advance_bias(1.0, None).unwrap();
    for (value, expected) in gyro.sensor.bias.iter().zip(first) {
        assert!(close(*value, expected));
    }
    gyro.reset_noise_seed(41);
    gyro.advance_bias(1.0, None).unwrap();
    for i in 0..3 {
        assert!(close(gyro.sensor.bias[i], first[i] + second[i]));
    }
}

#[test]
fn advance_bias_is_drift_plus_scaled_draw() {
    let source = Bias::new(
        vec![1e-3, 2e-3, 3e-3],
        vec![1e-5, 2e-5, 0.0],
        vec![f64::NEG_INFINITY; 3],
        vec![f64::INFINITY; 3],
        vec![3],
    )
    .unwrap()
    .with_drift_rate(vec![0.0, 1e-6, -2e-6])
    .unwrap();
    let mut sensor = gyroscope(100.0, [0.; 3]);
    sensor.set_bias_model(&source).unwrap();
    sensor.advance_bias(4.0, Some(&[0.5, -1.5, 3.0])).unwrap();
    let expected = [
        1e-3 + 1e-5 * 2.0 * 0.5,
        2e-3 + 1e-6 * 4.0 + 2e-5 * 2.0 * -1.5,
        3e-3 - 2e-6 * 4.0,
    ];
    let reading = sensor.noiseless_biased_measurement([0.; 3]);
    for i in 0..3 {
        assert!(close(sensor.sensor.bias[i], expected[i]));
        assert!(close(reading[i], expected[i]));
    }
    assert_eq!(source.bias[0], 1e-3); // the sensor owns a copy

    let mut magnetometer =
        Magnetometer::new(&[0.; 3], &IDENTITY, &IDENTITY, 1.0, &noise(), &[0.; 3]).unwrap();
    magnetometer
        .set_bias_model(&LinearDrift::new(2e-9, 1e-7).unwrap().to_bias(1))
        .unwrap();
    for _ in 0..100 {
        magnetometer.advance_bias(0.5, None).unwrap();
    }
    for value in magnetometer.sensor.bias {
        assert!((value - (1e-7 + 2e-9 * 50.0)).abs() < 1e-18);
    }

    let mut accelerometer =
        Accelerometer::new(&[0.; 3], &IDENTITY, &IDENTITY, 100.0, &noise(), &[0.; 3]).unwrap();
    accelerometer
        .set_bias_model(&RandomWalkBias::new(1e-4, 5e-3).unwrap().to_bias(1))
        .unwrap();
    let normals = [1.0, 0.0, -2.0];
    accelerometer.advance_bias(9.0, Some(&normals)).unwrap();
    for i in 0..3 {
        assert!(close(
            accelerometer.sensor.bias[i],
            5e-3 + 1e-4 * 3.0 * normals[i]
        ));
    }
}

#[test]
fn constant_vector_and_fixed_bias_are_identical() {
    let rate = [0.1, -0.2, 0.3];
    let mut vector = gyroscope(100.0, [1e-3; 3]);
    let mut fixed = gyroscope(100.0, [0.; 3]);
    fixed
        .set_bias_model(&FixedBias::new(1e-3).unwrap().to_bias(1))
        .unwrap();
    assert_eq!(
        vector.noiseless_biased_measurement(rate),
        fixed.noiseless_biased_measurement(rate)
    );
    vector.advance_bias(10.0, None).unwrap();
    assert_eq!(vector.sensor.bias, [1e-3; 3]);
}

#[test]
fn vector_sensors_scale_the_sensor_frame_value() {
    let field = [2e-5, -1e-5, 3e-5];
    let offset = [1e-7, 2e-7, -3e-7];
    let mut magnetometer =
        Magnetometer::new(&[0.; 3], &IDENTITY, &IDENTITY, 1.0, &noise(), &[0.; 3]).unwrap();
    magnetometer
        .set_bias_model(&model(&offset).with_scale_factor_error(vec![0.02]).unwrap())
        .unwrap();
    let measured = magnetometer.noiseless_biased_measurement(field, IDENTITY);
    for i in 0..3 {
        assert!(close(measured[i], 1.02 * field[i] + offset[i]));
    }

    let (acceleration, gravity) = ([0.1, 0.2, -9.0], [0.0, 0.0, -9.8]);
    let mut accelerometer =
        Accelerometer::new(&[0.; 3], &IDENTITY, &IDENTITY, 100.0, &noise(), &[0.; 3]).unwrap();
    accelerometer
        .set_bias_model(&model(&[0.01]).with_scale_factor_error(vec![-0.05]).unwrap())
        .unwrap();
    let force = accelerometer.noiseless_biased_measurement(acceleration, gravity, IDENTITY);
    for i in 0..3 {
        assert!(close(
            force[i],
            0.95 * (acceleration[i] - gravity[i]) + 0.01
        ));
    }
}

#[test]
fn coarse_sun_sensor_scales_the_cosine_response() {
    let sun = [0.5, 0.0, 3.0_f64.sqrt() / 2.0]; // 30 deg off the +Z normal
    let ideal = 2.0 * 3.0_f64.sqrt() / 2.0;
    let make = |saturation: f64| {
        CoarseSunSensor::new(
            [0.; 3],
            IDENTITY,
            IDENTITY,
            [0., 0., 1.],
            2.0,
            saturation,
            1e-8,
            0.0,
            std::f64::consts::FRAC_PI_2,
        )
        .unwrap()
    };
    let mut sensor = make(10.0);
    sensor
        .set_bias_model(&model(&[0.05]).with_scale_factor_error(vec![0.1]).unwrap())
        .unwrap();
    assert_eq!(sensor.bias, 0.05);
    assert!(close(
        sensor.noiseless_biasfree_measurement(sun, IDENTITY),
        ideal
    ));
    assert!(close(
        sensor.noiseless_biased_measurement(sun, IDENTITY),
        1.1 * ideal + 0.05
    ));
    let mut limited = make(1.8);
    limited
        .set_bias_model(&ScaleFactorError::new(0.1).unwrap().to_bias(1))
        .unwrap();
    assert_eq!(limited.noiseless_biased_measurement(sun, IDENTITY), 1.8);
    let mut drifting = make(10.0);
    drifting
        .set_bias_model(&LinearDrift::new(0.01, 0.05).unwrap().to_bias(1))
        .unwrap();
    drifting.advance_bias(4.0, None).unwrap();
    assert!(close(drifting.bias, 0.09));
}

#[test]
fn fine_direction_sensors_scale_both_angles() {
    let direction = [0.1, -0.2, 1.0];
    let covariance = [[1e-10, 0.], [0., 1e-10]];
    let source = model(&[1e-3, -2e-3])
        .with_scale_factor_error(vec![0.01, -0.03])
        .unwrap();
    let mut earth =
        FineEarthSensor::new([0.; 3], IDENTITY, IDENTITY, covariance, [0.; 2], [1.0; 2]).unwrap();
    let mut sun =
        FineSunSensor::new([0.; 3], IDENTITY, IDENTITY, covariance, [0.; 2], [1.0; 2]).unwrap();
    let check_angles = |ideal: [f64; 2], biased: [f64; 2]| {
        assert!(ideal[0].abs() > 0.05 && ideal[1].abs() > 0.05);
        assert!(close(biased[0], 1.01 * ideal[0] + 1e-3));
        assert!(close(biased[1], 0.97 * ideal[1] - 2e-3));
    };
    earth.set_bias_model(&source, "FineEarthSensor").unwrap();
    sun.set_bias_model(&source, "FineSunSensor").unwrap();
    check_angles(
        earth.noiseless_biasfree_measurement(direction, IDENTITY),
        earth.noiseless_biased_measurement(direction, IDENTITY),
    );
    check_angles(
        sun.noiseless_biasfree_measurement(direction, IDENTITY),
        sun.noiseless_biased_measurement(direction, IDENTITY),
    );
    assert_ne!(
        earth.noisy_biasfree_measurement(direction, IDENTITY),
        sun.noisy_biasfree_measurement(direction, IDENTITY)
    );
}

#[test]
fn gnss_scales_position_and_velocity() {
    let covariance: Vec<Vec<f64>> = (0..6)
        .map(|i| (0..6).map(|j| if i == j { 1.0 } else { 0.0 }).collect())
        .collect();
    let mut sensor = GNSS::new(&covariance, &[0.; 6]).unwrap();
    let offset = [5.0, -5.0, 2.0, 0.01, 0.02, -0.03];
    sensor
        .set_bias_model(
            &model(&offset)
                .with_drift_rate(vec![1e-3])
                .unwrap()
                .with_scale_factor_error(vec![1e-6])
                .unwrap(),
        )
        .unwrap();
    let (position, velocity) = ([7.0e6, -1.0e5, 2.0e5], [10.0, 7.5e3, -20.0]);
    let reading = sensor.noiseless_biased_measurement(position, velocity);
    for i in 0..6 {
        let ideal = if i < 3 { position[i] } else { velocity[i - 3] };
        assert!(close(reading[i], (1.0 + 1e-6) * ideal + offset[i]));
    }
    sensor.advance_bias(100.0, Some(&[0.0; 6])).unwrap();
    for i in 0..6 {
        assert!(close(sensor.bias[i], offset[i] + 0.1));
    }
}

#[test]
fn models_are_sized_when_adopted() {
    let mut sensor = gyroscope(100.0, [0.; 3]);
    sensor
        .set_bias_model(&LinearDrift::new(1e-6, 0.0).unwrap().to_bias(1))
        .unwrap();
    assert_eq!(sensor.sensor.bias_model.drift_rate.len(), 3);
    assert_eq!(
        sensor.set_bias_model(&model(&[1.0, 2.0])).unwrap_err(),
        "Gyroscope bias model has 2 entries for a 3-output sensor"
    );
}
