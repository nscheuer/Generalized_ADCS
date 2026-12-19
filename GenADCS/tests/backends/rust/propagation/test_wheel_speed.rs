//! Wheel readings, timing and calibration independent of plant torque limits.
use crate::wheel_speed::WheelSpeedSampler;
use philox_native::philox::standard_normals;

const ENCODER: [f64; 10] = [
    0.5,
    1.,
    0.,
    0.,
    0.,
    0.,
    0.,
    0.,
    f64::NEG_INFINITY,
    f64::INFINITY,
];

#[test]
fn signed_speed_is_shared_and_model_inertia_only_changes_momentum() {
    let mut wheels = WheelSpeedSampler::new(vec![ENCODER; 2], 0.25);
    assert!(wheels.controller_momentum.iter().all(|h| h.is_nan()));
    let momentum = [-2., 0.];
    wheels.sample(&momentum, &[0.25, 0.75], 1, 0).unwrap();
    assert_eq!(wheels.speed, [-4., 0.]);
    assert_eq!(wheels.controller_momentum, [-1., 0.]);
    wheels.sample(&[1., 2.], &[0.5, 0.25], 1, 1).unwrap();
    assert_eq!(wheels.previous_speed, [-4., 0.]);
    assert_eq!(wheels.controller_momentum, [1., 1.]);
}

#[test]
fn encoder_quantizes_both_signs_and_distinguishes_no_reading_from_zero() {
    let mut quantized = ENCODER;
    quantized[6] = 0.5;
    let mut disabled = ENCODER;
    disabled[1] = 0.;
    let mut wheels = WheelSpeedSampler::new(vec![quantized, quantized, disabled], 0.5);
    wheels.sample(&[-0.375, 0.375, 0.], &[1.; 3], 1, 0).unwrap();
    assert_eq!(wheels.speed[..2], [-1., 1.]);
    assert!(wheels.speed[2].is_nan());
    assert!(wheels.controller_momentum[2].is_nan());
}

#[test]
fn quantization_respects_just_below_half_and_subnormal_resolution() {
    let mut quantized = ENCODER;
    quantized[6] = 0.5;
    let mut fine = ENCODER;
    fine[6] = f64::from_bits(1);
    let mut wheels = WheelSpeedSampler::new(vec![quantized, fine], 0.5);
    let below_half_count = f64::from_bits(0.125_f64.to_bits() - 1);
    wheels
        .sample(&[below_half_count, 1.0], &[0.5; 2], 1, 0)
        .unwrap();
    assert_eq!(wheels.speed, [0.0, 2.0]);
}

#[test]
fn wheel_bias_walk_and_white_noise_use_distinct_streams() {
    // Tick 0 uses the initial bias. Each later interval adds 0.125 drift
    // and 0.1 sigma walk to the bias, independently of the white reading.
    let config = [0.5, 1., 1., 0.5, 0.2, 0.03, 0., 0.1, 0.8, 1.3];
    let mut wheels = WheelSpeedSampler::new(vec![config; 2], 0.25);
    let mut biases = [1.; 2];
    for tick in 0..30 {
        wheels.sample(&[-2., -2.], &[1.; 2], 12, tick).unwrap();
        for (idx, bias) in biases.iter_mut().enumerate() {
            let normal = |stream| standard_normals(12, tick, stream + idx as u32, 1)[0];
            if tick > 0 {
                *bias = (*bias + 0.125 + 0.1 * normal(0xa000_0000)).clamp(0.8, 1.3);
            }
            let expected = -4.4 + *bias + 0.03 * normal(0x2000_0000);
            assert!((wheels.speed[idx] - expected).abs() < 1e-14);
        }
    }
}

#[test]
fn enabled_encoder_cannot_deliver_an_overflow() {
    let mut wheels = WheelSpeedSampler::new(vec![ENCODER], 0.5);
    assert_eq!(
        wheels.sample(&[f64::MAX], &[0.5], 7, 0).unwrap_err(),
        "non-finite wheel speed reading"
    );
}
