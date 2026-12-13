use super::{
    NativeFlickerNoise as FlickerNoise, NativeGaussMarkovNoise as GaussMarkovNoise,
    NativeGaussianWhiteNoise as GaussianWhiteNoise, NativeNoise as Noise,
    NativeQuantizationNoise as QuantizationNoise, NativeUniformNoise as UniformNoise,
};

#[test]
fn covariance_noise_builds_cholesky_and_applies_gaussian_draw() {
    let noise = Noise::new(Some(vec![vec![4.0, 2.0], vec![2.0, 3.0]])).unwrap();
    assert_eq!(
        noise.cholesky_factor.as_ref().unwrap(),
        &vec![vec![2.0, 0.0], vec![1.0, 2.0_f64.sqrt()]]
    );
    let sample = noise.gaussian_sample(12, 3).unwrap();
    assert_eq!(sample, noise.gaussian_sample(12, 3).unwrap());
    assert_ne!(sample, noise.gaussian_sample(12, 4).unwrap());
    let result = noise.apply_with_draw(&[1.0, -1.0], &[0.5, -0.25]).unwrap();
    assert!((result[0] - 2.0).abs() < 1e-12);
    assert!((result[1] - (-1.0 + 0.5 - 0.25 * 2.0_f64.sqrt())).abs() < 1e-12);
}

#[test]
fn covariance_validation_matches_python_contract() {
    assert!(Noise::new(None).unwrap().apply(&[1.0], 0.1).is_err());
    assert!(Noise::new(Some(vec![vec![1.0, 0.0], vec![0.0]])).is_err());
    assert!(Noise::new(Some(vec![vec![-1.0]])).is_err());
    assert!(Noise::new(Some(vec![vec![1.0, 0.0], vec![0.0, 2.0]]))
        .unwrap()
        .apply(&[1.0], 0.1)
        .is_err());
}

#[test]
fn concrete_noise_models_store_python_dataclass_parameters() {
    assert_eq!(FlickerNoise::new(0.25).amplitude, 0.25);
    assert_eq!(
        GaussMarkovNoise::new(0.5, 12.0),
        GaussMarkovNoise {
            standard_deviation: 0.5,
            correlation_time: 12.0
        }
    );
    assert_eq!(
        GaussianWhiteNoise::new(0.1).unwrap().standard_deviation,
        0.1
    );
    assert_eq!(QuantizationNoise::new(0.01).unwrap().step_size, 0.01);
    assert_eq!(
        UniformNoise::new(-1.0, 1.0).unwrap(),
        UniformNoise {
            lower: -1.0,
            upper: 1.0
        }
    );
}

#[test]
fn bounded_models_reject_invalid_inputs() {
    assert!(QuantizationNoise::new(f64::NAN).is_err());
    assert!(QuantizationNoise::new(-1.0).is_err());
    assert!(UniformNoise::new(1.0, -1.0).is_err());
    assert!(UniformNoise::new(f64::NEG_INFINITY, 1.0).is_err());
}

#[test]
fn mean_offset_is_added_to_every_draw() {
    let mean = vec![1.0, -2.0, 3.0];
    let tiny = vec![
        vec![1e-24, 0.0, 0.0],
        vec![0.0, 1e-24, 0.0],
        vec![0.0, 0.0, 1e-24],
    ];
    let noise = Noise::new(Some(tiny.clone()))
        .unwrap()
        .with_mean_and_bounds(Some(mean.clone()), None)
        .unwrap();
    let out = noise.apply(&[0.0, 0.0, 0.0], 1.0).unwrap();
    for (o, m) in out.iter().zip(&mean) {
        assert!((o - m).abs() < 1e-11);
    }
    // A single value broadcasts to every axis.
    let scalar = Noise::new(Some(tiny))
        .unwrap()
        .with_mean_and_bounds(Some(vec![0.5]), None)
        .unwrap();
    assert_eq!(scalar.mean, Some(vec![0.5, 0.5, 0.5]));
}

#[test]
fn bounds_clip_the_shifted_sample_for_a_known_draw() {
    // L = [[2, 0], [1, sqrt 2]], z = (0.5, -0.25), mean (0.3, -0.2):
    // mean + L z = (1.3, 0.5 - 0.25 sqrt 2 - 0.2 = -0.0536), clipped to
    // [-inf, 1.2] x [0, inf] gives (1.2, 0.0).
    let noise = Noise::new(Some(vec![vec![4.0, 2.0], vec![2.0, 3.0]]))
        .unwrap()
        .with_mean_and_bounds(
            Some(vec![0.3, -0.2]),
            Some((vec![f64::NEG_INFINITY, 0.0], vec![1.2, f64::INFINITY])),
        )
        .unwrap();
    let out = noise.apply_with_draw(&[1.0, -1.0], &[0.5, -0.25]).unwrap();
    assert!((out[0] - 2.2).abs() < 1e-15);
    assert_eq!(out[1], -1.0);
}

#[test]
fn bounded_unit_noise_clips_at_the_gaussian_tail_rate() {
    // 2 Phi(-0.1) = erfc(0.1 / sqrt 2) = 0.920344325445942 (closed form).
    let expected = 0.920344325445942_f64;
    let noise = Noise::new(Some(vec![vec![1.0]]))
        .unwrap()
        .with_mean_and_bounds(None, Some((vec![-0.1], vec![0.1])))
        .unwrap();
    let draws = 20000;
    let mut clipped = 0;
    for _ in 0..draws {
        let n = noise.apply(&[0.0], 1.0).unwrap()[0];
        assert!((-0.1..=0.1).contains(&n));
        if n.abs() == 0.1 {
            clipped += 1;
        }
    }
    let sigma = (expected * (1.0 - expected) / draws as f64).sqrt();
    assert!((clipped as f64 / draws as f64 - expected).abs() < 5.0 * sigma);
}

#[test]
fn mean_and_bounds_reject_invalid_inputs() {
    let eye = || Noise::new(Some(vec![vec![1.0, 0.0], vec![0.0, 1.0]])).unwrap();
    assert!(eye()
        .with_mean_and_bounds(None, Some((vec![1.0], vec![-1.0])))
        .is_err());
    assert!(eye()
        .with_mean_and_bounds(Some(vec![0.0; 3]), None)
        .is_err());
    assert!(eye()
        .with_mean_and_bounds(Some(vec![f64::NAN]), None)
        .is_err());
    assert!(Noise::new(None)
        .unwrap()
        .with_mean_and_bounds(Some(vec![1.0]), None)
        .is_err());
    // No mean and no bounds leaves the model unchanged.
    assert_eq!(eye().with_mean_and_bounds(None, None).unwrap(), eye());
}
