//! Coarse Sun sensor pair (GenADCS 0.2.2's SunPair) against the signed cosine
//! law k (a . s) worked by hand, with k = 0.3 on the +axis hemisphere and 0.2
//! on the -axis one.
use super::NativeCoarseSunSensorPair as CoarseSunSensorPair;
use bias_native::bias::Bias;

const IDENTITY: [f64; 4] = [1., 0., 0., 0.];
// 90 degrees about z. Its matrix maps x to y, so a sensor x axis is body -y
// and the inertial -y is body +x.
fn turn_z() -> [f64; 4] {
    let h = 0.5_f64.sqrt();
    [h, 0., 0., h]
}
fn pair(bias: f64, variance: f64, misalignment: [f64; 4]) -> CoarseSunSensorPair {
    CoarseSunSensorPair::new(
        [0.; 3],
        IDENTITY,
        misalignment,
        [2., 0., 0.],
        [0.3, 0.2],
        variance,
        bias,
    )
    .unwrap()
}
fn close(a: f64, b: f64, tol: f64) {
    assert!((a - b).abs() < tol, "{a} != {b}")
}

#[test]
fn readings_follow_the_hand_table() {
    let s = pair(0., 1e-4, IDENTITY);
    close(s.axis[0], 1., 1e-15);
    let (c, d) = (0.5, 0.75_f64.sqrt());
    close(
        s.noiseless_biasfree_measurement([7., 0., 0.], IDENTITY),
        0.3,
        1e-12,
    );
    close(
        s.noiseless_biasfree_measurement([-7., 0., 0.], IDENTITY),
        -0.2,
        1e-12,
    );
    close(
        s.noiseless_biasfree_measurement([0., 7., 0.], IDENTITY),
        0.,
        1e-12,
    );
    close(
        s.noiseless_biasfree_measurement([c, d, 0.], IDENTITY),
        0.15,
        1e-12,
    );
    close(
        s.noiseless_biasfree_measurement([-c, d, 0.], IDENTITY),
        -0.1,
        1e-12,
    );
    assert_eq!(s.noiseless_biasfree_measurement([0.; 3], IDENTITY), 0.);
    close(
        s.noiseless_biasfree_measurement([0., -1., 0.], turn_z()),
        0.3,
        1e-12,
    );
    let m = pair(0., 1e-4, turn_z());
    close(
        m.noiseless_biasfree_measurement([0., -1., 0.], IDENTITY),
        0.3,
        1e-12,
    );
    close(
        m.noiseless_biasfree_measurement([0., 1., 0.], IDENTITY),
        -0.2,
        1e-12,
    );
}

#[test]
fn bias_and_scale_factor_are_not_clipped() {
    let mut s = pair(0.01, 1e-4, IDENTITY);
    close(
        s.noiseless_biased_measurement([1., 0., 0.], IDENTITY),
        0.31,
        1e-12,
    );
    close(
        s.noiseless_biased_measurement([-1., 0., 0.], IDENTITY),
        -0.19,
        1e-12,
    );
    close(
        s.noiseless_biasfree_measurement([1., 0., 0.], IDENTITY),
        0.3,
        1e-12,
    );
    let model = Bias::new(
        vec![0.01],
        vec![0.],
        vec![f64::NEG_INFINITY],
        vec![f64::INFINITY],
        vec![1],
    )
    .unwrap()
    .with_scale_factor_error(vec![0.1])
    .unwrap();
    s.set_bias_model(&model).unwrap();
    close(
        s.noiseless_biased_measurement([0.5, 0.75_f64.sqrt(), 0.], IDENTITY),
        1.1 * 0.15 + 0.01,
        1e-12,
    );
    close(
        s.noiseless_biased_measurement([-1., 0., 0.], IDENTITY),
        1.1 * -0.2 + 0.01,
        1e-12,
    );
    assert_eq!(s.jacobian_bias(), 1.);
}

#[test]
fn noise_at_the_perpendicular_is_signed() {
    let s = pair(0., 1e-2, IDENTITY);
    let n = 2000;
    let values: Vec<f64> = (0..n)
        .map(|_| s.noisy_biased_measurement([0., 1., 0.], IDENTITY))
        .collect();
    let mean = values.iter().sum::<f64>() / n as f64;
    let std = (values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n as f64).sqrt();
    let negative = values.iter().filter(|v| **v < 0.).count();
    assert!(mean.abs() < 5. * 0.1 / (n as f64).sqrt(), "mean {mean}");
    assert!((std / 0.1 - 1.).abs() < 0.05, "std {std}");
    assert!(
        negative > 9 * n / 20 && negative < 11 * n / 20,
        "{negative}"
    );
}

#[test]
fn jacobians_availability_and_information() {
    let s = pair(0., 1e-4, IDENTITY);
    // Closed form at zero error: -k a^T [s x].
    let (lit, dark) = ([0.6, 0., 0.8], [-0.6, 0., 0.8]);
    let ja = s.jacobian_relative_angle_vector(lit, IDENTITY, [0.; 3]);
    let jq = s.jacobian_relative_quaternion(lit, IDENTITY, IDENTITY);
    let jm = s.jacobian_relative_mrp(lit, IDENTITY, [0.; 3]);
    let expected = [0., 0.3 * 0.8, 0.];
    for i in 0..3 {
        close(ja[i], expected[i], 1e-12);
        close(jq[i], 2. * expected[i], 1e-12);
        close(jm[i], 4. * expected[i], 1e-12);
    }
    let jd = s.jacobian_relative_angle_vector(dark, IDENTITY, [0.; 3]);
    close(jd[1], 0.2 * 0.8, 1e-12);
    assert!(s.availability(lit, IDENTITY, true));
    assert!(!s.availability(lit, IDENTITY, false));
    assert!(!s.availability([0.; 3], IDENTITY, true));
    let info = s.fisher_information_matrix(lit, IDENTITY, true);
    close(info[1][1], 0.09 / 1e-4 * 0.64, 1e-9);
    close(info[0][0], 0., 1e-12);
    let info_dark = s.fisher_information_matrix(dark, IDENTITY, true);
    close(info_dark[1][1], 0.04 / 1e-4 * 0.64, 1e-9);
    assert_eq!(s.fisher_information_matrix(lit, IDENTITY, false)[1][1], 0.);
}

#[test]
fn constructor_rejects_bad_input() {
    let make = |axis: [f64; 3], gains: [f64; 2], var: f64| {
        CoarseSunSensorPair::new([0.; 3], IDENTITY, IDENTITY, axis, gains, var, 0.)
    };
    assert!(make([0.; 3], [0.3, 0.3], 1e-4).is_err());
    assert!(make([1., 0., 0.], [0.3, 0.], 1e-4).is_err());
    assert!(make([1., 0., 0.], [0.3, 0.3], 0.).is_err());
    let ok = make([1., 0., 0.], [0.3, 0.3], 1e-4).unwrap();
    close(ok.noise_std, 1e-2, 1e-15);
}
