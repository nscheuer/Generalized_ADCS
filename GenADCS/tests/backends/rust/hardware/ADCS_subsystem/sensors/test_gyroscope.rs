use crate::sensors::Gyroscope;
fn sensor(limit: f64, orientation: [f64; 4], misalignment: [f64; 4], bias: [f64; 3]) -> Gyroscope {
    Gyroscope::new(
        &[0.; 3],
        &orientation,
        &misalignment,
        limit,
        &[vec![1e-8, 0., 0.], vec![0., 1e-8, 0.], vec![0., 0., 1e-8]],
        &bias,
    )
    .unwrap()
}
#[test]
fn noiseless_rate_mounts_and_biases() {
    let s = sensor(
        100.,
        [1., 0., 0., 0.],
        [1., 0., 0., 0.],
        [0.01, -0.02, 0.03],
    );
    let w = [0.1, 0.2, -0.3];
    assert_eq!(s.noiseless_biasfree_measurement(w), w);
    let biased = s.noiseless_biased_measurement(w);
    for (actual, expected) in biased.into_iter().zip([0.11, 0.18, -0.27]) {
        assert!((actual - expected).abs() < 1e-12);
    }
}
#[test]
fn saturation_is_componentwise() {
    let s = sensor(0.25, [1., 0., 0., 0.], [1., 0., 0., 0.], [0.; 3]);
    assert_eq!(
        s.noiseless_biasfree_measurement([0.5, -0.4, 0.1]),
        [0.25, -0.25, 0.1]
    );
}
#[test]
fn noisy_variants_are_finite_and_jacobians_identity() {
    let s = sensor(100., [1., 0., 0., 0.], [1., 0., 0., 0.], [0.; 3]);
    for x in [
        s.noisy_biasfree_measurement([0.1, 0.2, 0.3]),
        s.noisy_biased_measurement([0.1, 0.2, 0.3]),
    ] {
        assert!(x.iter().all(|x| x.is_finite()))
    }
    assert_eq!(
        s.jacobian_angular_velocity(),
        [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]]
    );
    assert_eq!(
        s.jacobian_bias(),
        [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]]
    );
    assert!(s.availability());
}
#[test]
fn measurement_applies_orientation_and_misalignment() {
    let qz = [
        std::f64::consts::FRAC_1_SQRT_2,
        0.,
        0.,
        std::f64::consts::FRAC_1_SQRT_2,
    ];
    let qx = [
        std::f64::consts::FRAC_1_SQRT_2,
        std::f64::consts::FRAC_1_SQRT_2,
        0.,
        0.,
    ];
    let s = sensor(100., qz, qx, [0.; 3]);
    let w = [0.1, -0.2, 0.3];
    // Quarter turns about Z then X take (x, y, z) to (-y, -z, x).
    let expected = [-w[1], -w[2], w[0]];
    let actual = s.noiseless_biasfree_measurement(w);
    let mounting = [[0., -1., 0.], [0., 0., -1.], [1., 0., 0.]];
    let rate_jac = s.jacobian_angular_velocity();
    for i in 0..3 {
        assert!((actual[i] - expected[i]).abs() < 1e-12);
        for j in 0..3 {
            assert!((rate_jac[i][j] - mounting[i][j]).abs() < 1e-12);
        }
    }
    assert_eq!(
        s.jacobian_bias(),
        [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]]
    );
}


#[test]
fn standalone_noise_streams_follow_their_own_seed_and_tick() {
    let identity = [1., 0., 0., 0.];
    let mut first = sensor(100., identity, identity, [0.; 3]);
    let mut second = first.clone();
    first.reset_noise_seed(17);
    second.reset_noise_seed(41);
    for tick in 0..5 {
        for (gyro, seed) in [(&first, 17), (&second, 41)] {
            let expected = philox_native::philox::standard_normals(seed, tick, 0x4000_0100, 3);
            let measured = gyro.noisy_biasfree_measurement([0.; 3]);
            for i in 0..3 {
                assert!((measured[i] - 1e-4 * expected[i]).abs() < 1e-18);
            }
        }
    }
    let copy = first.clone();
    assert_eq!(
        first.noisy_biasfree_measurement([0.; 3]),
        copy.noisy_biasfree_measurement([0.; 3])
    );
}

#[test]
fn explicit_gyro_draw_is_applied_once() {
    use crate::sensors::kernels::{rate_measurement, MeasurementNoise::{Draw, Off}};
    let q = [1., 0., 0., 0.];
    let chol = [[1., 0., 0.], [1., 2., 0.], [1., 2., 3.]];
    let read = |noise| rate_measurement([1.; 3], q, q, [0.; 3], chol, 10., false, noise);
    assert_eq!(read(Off), [1.; 3]);
    assert_eq!(read(Draw([1., 1., 1.])), [2., 4., 7.]);
}
