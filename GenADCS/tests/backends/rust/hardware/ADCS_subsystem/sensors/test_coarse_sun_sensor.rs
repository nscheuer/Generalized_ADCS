// Tests index several arrays at once, like the reference formulas.
#![allow(clippy::needless_range_loop)]

use super::NativeCoarseSunSensor as CoarseSunSensor;
use std::f64::consts::PI;

fn q(axis: [f64; 3], angle: f64) -> [f64; 4] {
    let n = axis.iter().map(|x| x * x).sum::<f64>().sqrt();
    [
        (angle / 2.0).cos(),
        axis[0] / n * (angle / 2.0).sin(),
        axis[1] / n * (angle / 2.0).sin(),
        axis[2] / n * (angle / 2.0).sin(),
    ]
}
fn sensor(
    normal: [f64; 3],
    sensitivity: f64,
    limit: f64,
    variance: f64,
    bias: f64,
    fov: f64,
    orientation: [f64; 4],
    misalignment: [f64; 4],
) -> CoarseSunSensor {
    CoarseSunSensor::new(
        [0.; 3],
        orientation,
        misalignment,
        normal,
        sensitivity,
        limit,
        variance,
        bias,
        fov,
    )
    .unwrap()
}
fn id() -> [f64; 4] {
    [1., 0., 0., 0.]
}
fn close(a: f64, b: f64) {
    assert!((a - b).abs() < 1e-10, "{a} != {b}")
}

#[test]
fn measurement_uses_sensor_frame_cosine_projection() {
    let o = q([0., 0., 1.], PI / 2.);
    let m = q([1., 0., 0.], 0.2);
    let s = sensor([1., 0., 0.], 2., 10., 0.01, 0., PI / 3., o, m);
    close(s.noiseless_biasfree_measurement([0., 1., 0.], id()), 0.);
}

#[test]
fn backside_bias_clamps_and_saturation_applies() {
    let s = sensor([1., 0., 0.], 2., 10., 0.01, -0.5, PI / 3., id(), id());
    close(s.noiseless_biasfree_measurement([-1., 0., 0.], id()), 0.);
    close(s.noiseless_biased_measurement([-1., 0., 0.], id()), 0.);
    let s2 = sensor([1., 0., 0.], 3., 2., 0.01, 0.25, PI / 3., id(), id());
    close(s2.noiseless_biasfree_measurement([1., 0., 0.], id()), 2.);
    assert_eq!(s2.jacobian_bias(), 1.);
}

#[test]
fn noisy_measurements_are_finite_and_clamped() {
    let s = sensor([1., 0., 0.], 2., 3., 1e-8, 0., PI / 3., id(), id());
    for x in [
        s.noisy_biasfree_measurement([0.5, 0., (0.75_f64).sqrt()], id()),
        s.noisy_biased_measurement([0.5, 0., (0.75_f64).sqrt()], id()),
    ] {
        assert!(x.is_finite() && x >= 0. && x <= s.saturation_value);
    }
}

#[test]
fn attitude_jacobians_have_zero_error_scaling() {
    let s = sensor([0., 1., 0.], 2., 10., 0.01, 0., PI / 3., id(), id());
    let h = 0.5_f64.sqrt();
    let sun = [0., h, h];
    let jq = s.jacobian_relative_quaternion(sun, id(), id());
    let jm = s.jacobian_relative_mrp(sun, id(), [0.; 3]);
    let ja = s.jacobian_relative_angle_vector(sun, id(), [0.; 3]);
    let expected = [-4. * h, 0., 0.];
    for i in 0..3 {
        close(jq[i], expected[i]);
        close(jm[i], 2. * jq[i]);
        close(ja[i], 0.5 * jq[i]);
    }
}

#[test]
fn blocked_sun_has_zero_jacobians() {
    let s = sensor([0., 1., 0.], 2., 10., 0.01, 0., 0.3, id(), id());
    let h = 0.5_f64.sqrt();
    let sun = [0., h, h];
    let zero = [0.; 3];
    assert!(!s.availability(sun, id(), true));
    assert_eq!(s.noiseless_biasfree_measurement(sun, id()), 0.);
    assert_eq!(s.jacobian_relative_quaternion(sun, id(), id()), zero);
    assert_eq!(s.jacobian_relative_mrp(sun, id(), zero), zero);
    assert_eq!(s.jacobian_relative_angle_vector(sun, id(), zero), zero);
}

#[test]
fn nonzero_jacobians_are_finite() {
    let s = sensor([1., 0., 0.], 2., 10., 0.01, 0., PI / 3., id(), id());
    let sun = [0.8, 0., 0.6];
    for j in [
        s.jacobian_relative_quaternion(sun, id(), q([1., 0., 0.], 0.1)),
        s.jacobian_relative_mrp(sun, id(), [0.02, -0.03, 0.01]),
        s.jacobian_relative_angle_vector(sun, id(), [0.02, -0.03, 0.01]),
    ] {
        assert!(j.iter().all(|x| x.is_finite()));
        assert!(j.iter().any(|x| *x != 0.));
    }
}

#[test]
fn availability_checks_visibility_front_side_and_field_of_view() {
    let s = sensor([0., 0., 1.], 2., 10., 0.01, 0., 0.3, id(), id());
    assert!(s.availability([0., 0., 1.], id(), true));
    assert!(!s.availability([0., 0., 1.], id(), false));
    assert!(!s.availability([0., 0., -1.], id(), true));
    assert!(!s.availability([0.5_f64.sin(), 0., 0.5_f64.cos()], id(), true));
}

#[test]
fn fisher_information_is_rank_one_and_zero_when_unavailable() {
    let s = sensor([0., 0., 1.], 2., 10., 0.5, 0., PI / 3., id(), id());
    let info = s.fisher_information_matrix([0., 0.2_f64.sin(), 0.2_f64.cos()], id(), true);
    assert!(info.iter().flatten().all(|x| x.is_finite()));
    assert!(s
        .fisher_information_matrix([0., 0., 1.], id(), false)
        .iter()
        .flatten()
        .all(|x| *x == 0.));
}

#[test]
fn invalid_configuration_is_rejected() {
    assert!(CoarseSunSensor::new([0.; 3], id(), id(), [0.; 3], 1., 1., 1., 0., 0.5).is_err());
    assert!(CoarseSunSensor::new([0.; 3], id(), id(), [1., 0., 0.], 0., 1., 1., 0., 0.5).is_err());
    assert!(CoarseSunSensor::new([0.; 3], id(), id(), [1., 0., 0.], 1., 1., 1., 0., PI).is_err());
}

#[test]
fn unnormalized_sun_vector_in_meters_does_not_saturate() {
    let s = sensor([0., 0., 1.], 2., 10., 0.5, 0., 0.3, id(), id());
    let au = 1.496e11;
    let unit_in = [0., 0.2_f64.sin(), 0.2_f64.cos()];
    let unit_out = [0.5_f64.sin(), 0., 0.5_f64.cos()];
    let sun_in = [au * unit_in[0], au * unit_in[1], au * unit_in[2]];
    let sun_out = [au * unit_out[0], au * unit_out[1], au * unit_out[2]];
    close(
        s.noiseless_biasfree_measurement(sun_in, id()),
        2. * 0.2_f64.cos(),
    );
    assert!(s.availability(sun_in, id(), true));
    assert!(!s.availability(sun_out, id(), true));
    let jq_scaled = s.jacobian_relative_quaternion(sun_in, id(), id());
    let jq_unit = s.jacobian_relative_quaternion(unit_in, id(), id());
    for i in 0..3 {
        close(jq_scaled[i], jq_unit[i]);
    }
    let info_scaled = s.fisher_information_matrix(sun_in, id(), true);
    let info_unit = s.fisher_information_matrix(unit_in, id(), true);
    for i in 0..3 {
        for j in 0..3 {
            close(info_scaled[i][j], info_unit[i][j]);
        }
    }
}

#[test]
fn metre_scale_information_and_jacobians_match_hand_values() {
    let au = 1.495978707e11; // IAU 2012 Resolution B2, metres

    // (k^2 / var) d d^T with d = n x s_hat = (-sin 0.2, 0, 0).
    let f = sensor([0., 0., 1.], 2., 10., 0.5, 0., PI / 3., id(), id());
    let info =
        f.fisher_information_matrix([0., 0.2_f64.sin() * au, 0.2_f64.cos() * au], id(), true);
    for i in 0..3 {
        for j in 0..3 {
            let expected = if i == 0 && j == 0 {
                8. * 0.2_f64.sin().powi(2)
            } else {
                0.
            };
            close(info[i][j], expected);
        }
    }

    // Angle-vector Jacobian at zero error is k (s_hat x n) = 2 (0, .8, 0) for a
    // Sun along (.6, 0, .8); the quaternion and MRP forms are 2x and 4x that.
    let sun_m = [0.6 * au, 0., 0.8 * au];
    let s = sensor([1., 0., 0.], 2., 10., 0.01, 0., PI / 3., id(), id());
    let ja = s.jacobian_relative_angle_vector(sun_m, id(), [0.; 3]);
    let jq = s.jacobian_relative_quaternion(sun_m, id(), id());
    let jm = s.jacobian_relative_mrp(sun_m, id(), [0.; 3]);
    let expected = [0., 1.6, 0.];
    for i in 0..3 {
        close(ja[i], expected[i]);
        close(jq[i], 2. * expected[i]);
        close(jm[i], 4. * expected[i]);
    }
}

// Earthshine: k a (R/|r|)^2 max(r_hat . s_hat_earth, 0) max(n . nadir, 0),
// worked by hand (GenADCS 0.2.2's point-Earth model).
const AU: f64 = 1.495978707e11;
const R_EARTH: f64 = 6378137.0;
const R_SAT: f64 = 6878137.0;
const POSITION: [f64; 3] = [R_SAT, 0., 0.];
const NOON_SUN: [f64; 3] = [AU - R_SAT, 0., 0.];

fn shine(normal: [f64; 3], sensitivity: f64, limit: f64) -> CoarseSunSensor {
    sensor(normal, sensitivity, limit, 1e-4, 0., PI / 2., id(), id())
        .with_earthshine(0.3, R_EARTH)
        .unwrap()
}
fn noon() -> f64 {
    0.5 * 0.3 * (R_EARTH / R_SAT).powi(2)
}
fn exact(a: f64, b: f64) {
    assert!((a - b).abs() < 1e-14, "{a} != {b}")
}

#[test]
fn earthshine_closed_form_cases() {
    assert!((noon() - 0.128984).abs() < 1e-6);
    let nadir = shine([-1., 0., 0.], 0.5, 10.);
    assert_eq!((nadir.albedo, nadir.earth_radius), (0.3, R_EARTH));
    // Sun behind a nadir sensor: earthshine only.
    assert_eq!(nadir.noiseless_biasfree_measurement(NOON_SUN, id()), 0.);
    exact(
        nadir
            .noiseless_biasfree_measurement_at(NOON_SUN, id(), POSITION)
            .unwrap(),
        noon(),
    );
    exact(
        nadir
            .earthshine_measurement(NOON_SUN, id(), POSITION)
            .unwrap(),
        noon(),
    );
    // Zenith sensor: the direct term only.
    exact(
        shine([1., 0., 0.], 0.5, 10.)
            .noiseless_biasfree_measurement_at(NOON_SUN, id(), POSITION)
            .unwrap(),
        0.5,
    );
    // Night side (r_hat . s_hat_earth = -0.1): no earthshine.
    let y = 0.99_f64.sqrt();
    let night = [-0.1 * R_SAT, y * R_SAT, 0.];
    let night_sun = [AU + 0.1 * R_SAT, -y * R_SAT, 0.];
    assert_eq!(
        shine([0.1, -y, 0.], 0.5, 10.)
            .earthshine_measurement(night_sun, id(), night)
            .unwrap(),
        0.
    );
    // 0.2.2's 45 deg case: both cosines 1/sqrt(2).
    let h = 0.5_f64.sqrt();
    exact(
        shine([-1., 1., 0.], 1., 10.)
            .earthshine_measurement([AU * h - R_SAT, AU * h, 0.], id(), POSITION)
            .unwrap(),
        0.3 * (R_EARTH / R_SAT).powi(2) * 0.5,
    );
    // Twice the radius: a quarter of the earthshine.
    let far = nadir
        .earthshine_measurement([AU - 2. * R_SAT, 0., 0.], id(), [2. * R_SAT, 0., 0.])
        .unwrap();
    assert!((noon() / far - 4.).abs() < 1e-12);
    // Saturation clamps the sum.
    assert_eq!(
        shine([-1., 0., 0.], 0.5, 0.1).noiseless_biasfree_measurement_at(NOON_SUN, id(), POSITION),
        Ok(0.1)
    );
}

#[test]
fn earthshine_jacobian_and_validation() {
    // A small rotation about +z tilts nadir (-x) towards -/+y: the extra angle
    // Jacobian is (0, 0, +/- noon / sqrt(2)) for a normal half-way to +y.
    let h = 0.5_f64.sqrt();
    let plain = sensor([-h, h, 0.], 0.5, 10., 1e-4, 0., PI / 2., id(), id());
    let with = shine([-h, h, 0.], 0.5, 10.)
        .jacobian_relative_angle_vector_at(NOON_SUN, id(), [0.; 3], POSITION)
        .unwrap();
    let base = plain.jacobian_relative_angle_vector(NOON_SUN, id(), [0.; 3]);
    assert!((with[0] - base[0]).abs() < 1e-15 && (with[1] - base[1]).abs() < 1e-15);
    exact((with[2] - base[2]).abs(), noon() * h);
    // Facing away from the Earth: unchanged.
    let away = shine([h, -h, 0.], 0.5, 10.);
    let away_plain = sensor([h, -h, 0.], 0.5, 10., 1e-4, 0., PI / 2., id(), id());
    assert_eq!(
        away.jacobian_relative_quaternion_at(NOON_SUN, id(), id(), POSITION)
            .unwrap(),
        away_plain.jacobian_relative_quaternion(NOON_SUN, id(), id())
    );
    // Validation.
    let base = sensor([1., 0., 0.], 1., 1., 0.1, 0., 1., id(), id());
    assert!(base.clone().with_earthshine(-0.1, R_EARTH).is_err());
    assert!(base.clone().with_earthshine(f64::NAN, R_EARTH).is_err());
    assert!(base.clone().with_earthshine(0.3, 0.).is_err());
    let mut s = base.with_earthshine(0.3, R_EARTH).unwrap();
    assert!(s.set_earthshine(0.3, f64::INFINITY).is_err());
    assert_eq!((s.albedo, s.earth_radius), (0.3, R_EARTH));
    assert!(s
        .earthshine_measurement([1., 0., 0.], id(), POSITION)
        .is_err());
    // Default: no earthshine, identical to the plain cosine law.
    let d = sensor([-1., 0.2, 0.], 0.5, 10., 1e-4, 0., PI / 2., id(), id());
    assert_eq!(d.albedo, 0.);
    assert_eq!(
        d.noiseless_biasfree_measurement_at(NOON_SUN, id(), POSITION),
        Ok(d.noiseless_biasfree_measurement(NOON_SUN, id()))
    );
}
