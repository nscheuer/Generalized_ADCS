//! Closed-form and statistical tests for the sensor bias model record.
use crate::bias::{advance_bias, Bias};
use crate::{NativeFixedBias, NativeLinearDrift, NativeRandomWalkBias, NativeScaleFactorError};

const STREAMS: usize = 4000; // independent components per statistical test

fn mean(x: &[f64]) -> f64 {
    x.iter().sum::<f64>() / x.len() as f64
}
fn variance(x: &[f64]) -> f64 {
    let m = mean(x);
    x.iter().map(|v| (v - m) * (v - m)).sum::<f64>() / (x.len() - 1) as f64
}
fn wide(sigma: f64) -> Bias {
    Bias::new(
        vec![0.0; STREAMS],
        vec![sigma; STREAMS],
        vec![f64::NEG_INFINITY; STREAMS],
        vec![f64::INFINITY; STREAMS],
        vec![STREAMS],
    )
    .unwrap()
}
fn walk_end(sigma: f64, dt: f64, steps: usize, seed: u64) -> Vec<f64> {
    let mut model = wide(sigma);
    for _ in 0..steps {
        model.advance_seeded(dt, seed, 0x8000_0000).unwrap();
    }
    model.bias
}

#[test]
fn bias_rejects_matrix_shapes_even_when_the_component_count_matches() {
    for shape in [vec![2, 1], vec![1, 2], vec![1, 1, 2]] {
        assert!(Bias::new(
            vec![1.0, 2.0],
            vec![0.0; 2],
            vec![-10.0; 2],
            vec![10.0; 2],
            shape,
        )
        .is_err());
    }
}

#[test]
fn named_models_fill_the_record() {
    let fixed = NativeFixedBias::new(1e-3).unwrap().to_bias(3);
    assert_eq!(fixed.bias, vec![1e-3; 3]);
    assert_eq!(fixed.std_bias, vec![0.0; 3]);
    assert_eq!(fixed.drift_rate, vec![0.0; 3]);
    assert_eq!(fixed.scale_factor_error, vec![0.0; 3]);
    let drift = NativeLinearDrift::new(2e-6, 5e-4).unwrap().to_bias(3);
    assert_eq!(drift.bias, vec![5e-4; 3]);
    assert_eq!(drift.drift_rate, vec![2e-6; 3]);
    assert_eq!(drift.std_bias, vec![0.0; 3]);
    let walk = NativeRandomWalkBias::new(3e-5, -1e-3).unwrap().to_bias(2);
    assert_eq!(walk.bias, vec![-1e-3; 2]);
    assert_eq!(walk.std_bias, vec![3e-5; 2]);
    assert_eq!(walk.drift_rate, vec![0.0; 2]);
    let scale = NativeScaleFactorError::new(0.02).unwrap().to_bias(1);
    assert_eq!(scale.scale_factor_error, vec![0.02]);
    assert_eq!(scale.bias, vec![0.0]);
    for model in [&fixed, &drift, &walk, &scale] {
        assert!(model.is_active());
    }
    assert!(!Bias::scalar(0.0, 0.0).is_active());
    assert!(!fixed.varies() && !scale.varies());
    assert!(drift.varies() && walk.varies());
}

#[test]
fn advance_is_drift_plus_scaled_draw_then_clamp() {
    // 1 + 0.25*4 + 0.5*2*1 = 3; -2 + 2*2*(-1) = -6 -> clamped to -3; 0.5 - 4 = -3.5.
    let advanced = advance_bias(
        &[1.0, -2.0, 0.5],
        &[0.25, 0.0, -1.0],
        &[0.5, 2.0, 0.0],
        &[-10.0, -3.0, -10.0],
        &[10.0, 10.0, 10.0],
        4.0,
        &[1.0, -1.0, 7.0],
    )
    .unwrap();
    assert!((advanced[0] - 3.0).abs() < 1e-15);
    assert_eq!(advanced[1], -3.0);
    assert!((advanced[2] + 3.5).abs() < 1e-15);
    assert!(advance_bias(&[0.0], &[0.0], &[0.0], &[0.0], &[0.0], -1.0, &[0.0]).is_err());
    assert!(advance_bias(&[0.0], &[0.0], &[0.0], &[0.0], &[0.0], 1.0, &[]).is_err());
}

#[test]
fn linear_drift_after_k_steps_is_closed_form() {
    let mut model = NativeLinearDrift::new(2e-6, 1e-3).unwrap().to_bias(1);
    for _ in 0..1000 {
        model.advance(0.25, &[0.0]).unwrap();
    }
    assert!((model.bias[0] - (1e-3 + 2e-6 * 250.0)).abs() < 1e-12);
    // No step for elapsed times <= 0.
    model.advance(0.0, &[0.0]).unwrap();
    model.advance(-1.0, &[0.0]).unwrap();
    assert!((model.bias[0] - (1e-3 + 2e-6 * 250.0)).abs() < 1e-12);
}

#[test]
fn random_walk_variance_is_sigma_squared_t_for_any_step() {
    let (sigma, total) = (3e-5, 80.0);
    let tolerance = 5.0 * (2.0 / (STREAMS - 1) as f64).sqrt();
    let half = walk_end(sigma, 2.0, 20, 11);
    let full = walk_end(sigma, 2.0, 40, 11);
    let fine = walk_end(sigma, 0.5, 160, 22);
    assert!((variance(&half) / (sigma * sigma * total / 2.0) - 1.0).abs() < tolerance);
    assert!((variance(&full) / (sigma * sigma * total) - 1.0).abs() < tolerance);
    assert!((variance(&fine) / (sigma * sigma * total) - 1.0).abs() < tolerance);
    assert!(mean(&full).abs() < 5.0 * sigma * (total / STREAMS as f64).sqrt());
}

#[test]
fn random_walk_increments_are_uncorrelated() {
    let mut model = wide(1.0);
    model.advance_seeded(1.0, 31, 0x8000_0000).unwrap();
    let first = model.bias.clone();
    model.advance_seeded(1.0, 31, 0x8000_0000).unwrap();
    let second: Vec<f64> = model.bias.iter().zip(&first).map(|(b, a)| b - a).collect();
    let (m1, m2) = (mean(&first), mean(&second));
    let covariance = first
        .iter()
        .zip(&second)
        .map(|(a, b)| (a - m1) * (b - m2))
        .sum::<f64>()
        / (STREAMS - 1) as f64;
    let rho = covariance / (variance(&first) * variance(&second)).sqrt();
    assert!(rho.abs() < 5.0 / (STREAMS as f64).sqrt());
}

#[test]
fn bounds_are_never_exceeded() {
    let mut model = Bias::new(
        vec![0.0; STREAMS],
        vec![1.0; STREAMS],
        vec![-0.5; STREAMS],
        vec![0.75; STREAMS],
        vec![STREAMS],
    )
    .unwrap()
    .with_drift_rate(vec![0.05])
    .unwrap();
    let (mut low, mut high) = (0.0_f64, 0.0_f64);
    for _ in 0..50 {
        model.advance_seeded(1.0, 41, 0x8000_0000).unwrap();
        for value in &model.bias {
            assert!((-0.5..=0.75).contains(value));
            low = low.min(*value);
            high = high.max(*value);
        }
    }
    assert_eq!((low, high), (-0.5, 0.75));
}

#[test]
fn broadcast_carries_every_field_and_apply_scales() {
    let model = Bias::new(vec![1.0], vec![2.0], vec![-3.0], vec![4.0], vec![1])
        .unwrap()
        .with_drift_rate(vec![5.0])
        .unwrap()
        .with_scale_factor_error(vec![6.0])
        .unwrap();
    let wide = model.broadcast_to(3, "Gyroscope").unwrap();
    assert_eq!(wide.bias, vec![1.0; 3]);
    assert_eq!(wide.std_bias, vec![2.0; 3]);
    assert_eq!(wide.lower_bound, vec![-3.0; 3]);
    assert_eq!(wide.upper_bound, vec![4.0; 3]);
    assert_eq!(wide.drift_rate, vec![5.0; 3]);
    assert_eq!(wide.scale_factor_error, vec![6.0; 3]);
    let two = Bias::new(
        vec![1.0, 2.0],
        vec![0.0; 2],
        vec![f64::NEG_INFINITY; 2],
        vec![f64::INFINITY; 2],
        vec![2],
    )
    .unwrap();
    assert!(two.broadcast_to(3, "Gyroscope").is_err());
    let gain = Bias::new(
        vec![0.1, -0.2],
        vec![0.0; 2],
        vec![f64::NEG_INFINITY; 2],
        vec![f64::INFINITY; 2],
        vec![2],
    )
    .unwrap()
    .with_scale_factor_error(vec![0.01, -0.02])
    .unwrap();
    let applied = gain.apply(&[10.0, 20.0]).unwrap();
    assert!((applied[0] - (1.01 * 10.0 + 0.1)).abs() < 1e-14);
    assert!((applied[1] - (0.98 * 20.0 - 0.2)).abs() < 1e-14);
}

#[test]
fn scale_factor_gain_must_be_positive_and_drift_finite() {
    // 0.2.2 rejected a sensor gain 1 + f that is not positive and finite.
    for fraction in [-1.0, -1.5, f64::NAN, f64::INFINITY] {
        assert!(Bias::scalar(0.0, 0.0)
            .with_scale_factor_error(vec![fraction])
            .is_err());
        assert!(NativeScaleFactorError::new(fraction).is_err());
    }
    assert!(NativeScaleFactorError::new(-0.999).is_ok());
    for rate in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(Bias::scalar(0.0, 0.0).with_drift_rate(vec![rate]).is_err());
    }
}

#[test]
fn first_update_records_the_time_and_later_updates_step() {
    let mut model = Bias::scalar(1.0, 0.0).with_drift_rate(vec![0.1]).unwrap();
    model.update_bias_with_normals(0.25, &[0.0]).unwrap();
    assert_eq!((model.bias[0], model.last_bias_time), (1.0, 0.25));
    model.update_bias_with_normals(0.25, &[0.0]).unwrap();
    assert_eq!(model.bias[0], 1.0);
    let century = 100.0 * 365.25 * 86400.0;
    model
        .update_bias_with_normals(0.25 + 10.0 / century, &[0.0])
        .unwrap();
    assert!((model.bias[0] - 2.0).abs() < 1e-6);
}
