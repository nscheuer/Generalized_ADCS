//! No-reading (non-detection) update of the fine Sun and fine Earth sensors in
//! the sequential UKF and SRUKF.
//!
//! References, independent of the filters:
//! * truncated normal moments by Simpson quadrature of the density, and from
//!   `scipy.stats.truncnorm`;
//! * the sensor rule `|atan2(x, z)| <= f0` and `|atan2(y, z)| <= f1`, and the
//!   angle to the nearest of the four planes that bound that field of view;
//! * one-update results from a separate numpy sigma-point implementation with
//!   `scipy.stats.truncnorm` moments (`reference_update` in
//!   `GenADCS/tests/conformance/hardware/ADCS_subsystem/estimators/fine_sensor_no_reading_reference.py`).
// Tests index several arrays at once, like the reference formulas.
#![allow(clippy::needless_range_loop)]

use std::f64::consts::PI;

use super::attitude_mekf::SensorConfig;
use super::base::{AttitudeEstimator, Mat6};
use super::censored_measurement::{non_detection_moments, truncated_gaussian_moments};
use super::direction_correction::{non_detection_valid, outside_fov_angle};
use super::{attitude_sequential_srukf, attitude_sequential_ukf};

const HALF: f64 = PI / 3.0;
const RATE_VARIANCE: f64 = 1e-8;
const IDENTITY: [f64; 4] = [1.0, 0.0, 0.0, 0.0];
const FILTERS: [&str; 2] = ["ukf", "srukf"];

/// Mean and variance of `u >= lower` for `u ~ N(mean, s^2)`, by Simpson
/// quadrature. The density is taken relative to its value at the limit so
/// that a limit far above the mean does not underflow.
fn quadrature_moments(mean: f64, s: f64, lower: f64) -> (f64, f64) {
    let a = (lower - mean) / s;
    let start = a.max(-10.0);
    let stop = if a > 1.0 { a + 40.0 / a } else { a + 12.0 + (-a).max(0.0) };
    let n = 200_000;
    let h = (stop - start) / n as f64;
    let (mut m0, mut m1, mut m2) = (0.0, 0.0, 0.0);
    for i in 0..=n {
        // Moments of the distance from the start of the range, which does not
        // cancel when the limit is far above the mean.
        let t = i as f64 * h;
        let z = start + t;
        let simpson = if i == 0 || i == n {
            1.0
        } else if i % 2 == 1 {
            4.0
        } else {
            2.0
        };
        let weight = simpson * (-0.5 * (z * z - start * start)).exp();
        m0 += weight;
        m1 += weight * t;
        m2 += weight * t * t;
    }
    let e = m1 / m0;
    (mean + s * (start + e), s * s * (m2 / m0 - e * e))
}

fn in_view(d: [f64; 3], fov: [f64; 2]) -> bool {
    d[0].atan2(d[2]).abs() <= fov[0] && d[1].atan2(d[2]).abs() <= fov[1]
}

/// Largest angle from the four bounding planes of the field of view.
fn plane_angle(d: [f64; 3], fov: [f64; 2]) -> f64 {
    let norm = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
    let outward = [
        [fov[0].cos(), 0.0, -fov[0].sin()],
        [-fov[0].cos(), 0.0, -fov[0].sin()],
        [0.0, fov[1].cos(), -fov[1].sin()],
        [0.0, -fov[1].cos(), -fov[1].sin()],
    ];
    outward
        .iter()
        .map(|n| (n[0] * d[0] + n[1] * d[1] + n[2] * d[2]) / norm)
        .fold(-1.0, f64::max)
        .asin()
}

fn fine_sensor(code: i64, fov: [f64; 2]) -> SensorConfig {
    let mut chol = [[0.0; 6]; 6];
    chol[0][0] = 1e-3;
    chol[1][1] = 1e-3;
    SensorConfig {
        code: vec![code],
        orientation: vec![IDENTITY],
        misalignment: vec![IDENTITY],
        bias: vec![[0.0; 6]],
        noise_cholesky: vec![chol],
        normal: vec![[0.0, 0.0, 1.0]],
        fov: vec![fov],
        scalars: vec![[0.0; 3]],
        enabled: vec![true],
        offsets: vec![0],
        reference: vec![[0.0, 0.0, 1.0]],
        ..SensorConfig::default()
    }
}

fn prior(sigma: f64) -> Mat6 {
    let mut p = [[0.0; 6]; 6];
    for i in 0..6 {
        p[i][i] = if i < 3 { sigma * sigma } else { RATE_VARIANCE };
    }
    p
}

type Output = ([f64; 4], [f64; 3], Mat6);

fn run(kind: &str, q: [f64; 4], sigma: f64, config: &SensorConfig, z: &[f64], on: bool, lit: bool) -> Output {
    let psd = [[0.0; 3]; 3];
    let (w, p) = ([0.0; 3], prior(sigma));
    match (kind, on) {
        ("ukf", true) => {
            attitude_sequential_ukf::step_no_reading(q, w, p, psd, 0.0, z, config, 1.0, 2.0, 0.0, lit)
        }
        ("ukf", false) => attitude_sequential_ukf::step(q, w, p, psd, 0.0, z, config, 1.0, 2.0, 0.0),
        (_, true) => {
            attitude_sequential_srukf::step_no_reading(q, w, p, psd, 0.0, z, config, 1.0, 2.0, 0.0, lit)
        }
        (_, false) => attitude_sequential_srukf::step(q, w, p, psd, 0.0, z, config, 1.0, 2.0, 0.0),
    }
    .unwrap()
}

#[test]
fn truncated_normal_moments_match_quadrature_and_scipy() {
    // (mean, sigma, lower, expected, variance) from scipy.stats.truncnorm.
    let table = [
        (0.0, 1.0, 0.0, 0.7978845608028654, 0.3633802276324186),
        (0.3, 0.5, 0.1, 0.5809413518984814, 0.11488368641375732),
        (-1.0, 0.5, 0.0, 0.18660776641142007, 0.028569775103520823),
        (-2.0, 0.4, 0.0, 0.07460158685034068, 0.005231429538729896),
        (1.0, 0.25, 0.0, 1.0000334586161173, 0.06246654026440386),
        (-3.0, 0.1, 0.0, 0.003325966743466413, 1.1037714822382807e-05),
        (-0.7, 0.02, 0.0, 0.0005704994119211104, 3.2494207626396766e-07),
    ];
    for (mean, s, lower, expected, variance) in table {
        let m = truncated_gaussian_moments(mean, s * s, lower);
        assert!((m.expected - expected).abs() < 1e-12 * expected.abs().max(1.0));
        // scipy's variance loses digits far in the tail (2.7e-8 at 30 sigma);
        // the quadrature below is the sharper reference there.
        let tail = if (lower - mean) / s > 3.0 { 1e-7 } else { 1e-11 };
        assert!((m.variance - variance).abs() < tail * variance);
        let (qe, qv) = quadrature_moments(mean, s, lower);
        assert!((m.expected - qe).abs() < 1e-9 * s);
        assert!((m.variance - qv).abs() < 1e-8 * variance);
    }
    // Across the switch to the continued fraction at 3 sigma.
    for k in 0..11 {
        let a = 2.9 + 0.02 * k as f64;
        let m = truncated_gaussian_moments(-a, 1.0, 0.0);
        let (qe, qv) = quadrature_moments(-a, 1.0, 0.0);
        assert!((m.expected - qe).abs() < 1e-10);
        assert!((m.variance - qv).abs() < 1e-10);
    }
    // Limits: silence was certain; no spread.
    let certain = truncated_gaussian_moments(1.0, 0.01, 0.0);
    assert!(certain.expected == 1.0 && certain.variance == 0.01);
    assert_eq!(truncated_gaussian_moments(-0.2, 0.0, 0.0).expected, 0.0);
    assert_eq!(truncated_gaussian_moments(0.2, 0.0, 0.0).expected, 0.2);
}

#[test]
fn surprising_silence_widens_the_prediction() {
    // The truncated moments up to 3 sigma, then with the standard deviation
    // widened to a third of the distance (scipy values).
    let near = non_detection_moments(-0.1, 0.0025, 0.0);
    assert!((near.expected - 0.018660776641142005).abs() < 1e-14);
    assert!((near.variance - 0.00028569775103520827).abs() < 1e-15);
    let edge = non_detection_moments(-0.14, 0.0025, 0.0);
    assert!((edge.expected - 0.014893304046339623).abs() < 1e-13);
    assert!((edge.variance - 0.00019312692809573737).abs() < 1e-14);
    let far = non_detection_moments(-0.6, 0.0025, 0.0);
    assert!((far.expected - 0.05661973098608797).abs() < 1e-13);
    assert!((far.variance - 0.002822367471410234).abs() < 1e-14);
    assert!(far.variance > 0.0025); // wider than the prediction that failed
    let out = non_detection_moments(0.5, 0.0025, 0.0);
    assert!(out.expected == 0.5 && out.variance == 0.0025);
    let flat = non_detection_moments(-0.5, 0.0, 0.0);
    assert!(flat.expected == -0.5 && flat.variance == 0.0);
}

#[test]
fn outside_angle_is_positive_exactly_when_the_sensor_is_silent() {
    let (mut inside, mut outside) = (0, 0);
    for fov in [[HALF, HALF], [HALF, PI / 6.0]] {
        let mut config = fine_sensor(5, fov);
        for i in 0..4000 {
            // A fixed lattice of directions over the whole sphere.
            let z = -1.0 + 2.0 * (i as f64 + 0.5) / 4000.0;
            let phi = 2.399963229728653 * i as f64;
            let r = (1.0 - z * z).sqrt();
            let d = [r * phi.cos(), r * phi.sin(), z];
            config.reference[0] = [3.0 * d[0], 3.0 * d[1], 3.0 * d[2]];
            let angle = outside_fov_angle(&config, 0, IDENTITY);
            let seen = in_view(d, fov);
            assert_eq!(angle <= 0.0, seen);
            assert!((angle - plane_angle(d, fov)).abs() < 1e-12);
            if seen {
                inside += 1;
            } else {
                outside += 1;
            }
        }
    }
    assert!(inside > 500 && outside > 5000);
    // One for one with a rotation towards a side.
    let mut config = fine_sensor(5, [HALF, HALF]);
    for theta in [0.2_f64, 0.9, 1.0, 1.2, 1.5] {
        config.reference[0] = [theta.sin(), 0.0, theta.cos()];
        assert!((outside_fov_angle(&config, 0, IDENTITY) - (theta - HALF)).abs() < 1e-12);
    }
}

#[test]
fn silence_counts_only_when_it_can_only_mean_out_of_view() {
    let earth = fine_sensor(5, [HALF, HALF]);
    let sun = fine_sensor(4, [HALF, HALF]);
    assert!(non_detection_valid(&earth, 0, false) && non_detection_valid(&earth, 0, true));
    assert!(non_detection_valid(&sun, 0, true) && !non_detection_valid(&sun, 0, false));
    let mut other = earth.clone();
    other.enabled[0] = false;
    assert!(!non_detection_valid(&other, 0, true));
    other = earth.clone();
    other.reference[0] = [0.0; 3];
    assert!(!non_detection_valid(&other, 0, true));
    other.reference[0] = [f64::NAN, 0.0, 1.0];
    assert!(!non_detection_valid(&other, 0, true));
    other = earth.clone();
    other.fov[0][1] = 0.5 * PI;
    assert!(!non_detection_valid(&other, 0, true));
    other.fov[0][1] = 0.0;
    assert!(!non_detection_valid(&other, 0, true));
    for code in [0, 1, 2, 3] {
        other = earth.clone();
        other.code[0] = code;
        assert!(!non_detection_valid(&other, 0, true));
    }
}

struct Case {
    q0: [f64; 4],
    sigma: f64,
    f1: f64,
    q1: [f64; 4],
    variance: [f64; 3],   // P00, P11, P22
    covariance: [f64; 3], // P01, P02, P12
}

/// Target +z inertial, identity mount; `q0` puts it (1 sigma inside, azimuth
/// 0.4), (12 sigma inside, azimuth 0.4: the bound on a surprising silence),
/// (1 sigma outside) of a 60 deg square field of view, and 1 sigma inside the
/// narrow side of a 60 x 30 deg one.
fn cases() -> [Case; 4] {
    [
        Case {
            q0: [0.8782534828982841, -0.1862180514967034, 0.44044711041600043, 0.0],
            sigma: 0.05,
            f1: HALF,
            q1: [
                0.852739665937321,
                -0.19514873216173187,
                0.4844881920138419,
                -0.004819364266543247,
            ],
            variance: [0.002324524685095697, 0.0005759553562796468, 0.002439965921050874],
            covariance: [
                0.00057698818676305,
                -0.00010005486418850606,
                0.00033325720371722906,
            ],
        },
        Case {
            q0: [0.9751057720756807, -0.08634971600729065, 0.2042362842644539, 0.0],
            sigma: 0.05,
            f1: HALF,
            q1: [
                0.8485109327021189,
                -0.13204587951599897,
                0.5121396047721064,
                -0.01749594272102487,
            ],
            variance: [0.002425096314499926, 0.0029774059137963813, 0.0024125664009635945],
            covariance: [
                -0.00010394385426681867,
                1.098896069903235e-05,
                -6.038988531684175e-05,
            ],
        },
        Case {
            q0: [0.8532560869835718, 0.0, 0.5214921380284495, 0.0],
            sigma: 0.05,
            f1: HALF,
            q1: [0.8494777199677123, 0.0, 0.5276244907872049, 0.0],
            variance: [0.002499956765272436, 0.0015740336899614437, 0.002499956765272436],
            covariance: [0.0; 3],
        },
        Case {
            q0: [0.9720937923301699, -0.2345925380593945, 0.0, 0.0],
            sigma: 0.05,
            f1: PI / 6.0,
            q1: [0.9624620572999629, -0.271416263805106, 0.0, 0.0],
            variance: [0.0005009599741647628, 0.002498792789876831, 0.002498792789876831],
            covariance: [0.0; 3],
        },
    ]
}

#[test]
fn one_update_matches_the_separate_numpy_implementation() {
    let silent = [f64::NAN, f64::NAN];
    for kind in FILTERS {
        for c in cases() {
            let config = fine_sensor(5, [HALF, c.f1]);
            let (q, w, p) = run(kind, c.q0, c.sigma, &config, &silent, true, false);
            let scale = c.sigma * c.sigma;
            for i in 0..4 {
                assert!((q[i] - c.q1[i]).abs() < 1e-9, "{kind} q[{i}]");
            }
            for i in 0..3 {
                assert!((p[i][i] - c.variance[i]).abs() < 2e-9 * scale, "{kind} P[{i}][{i}]");
                assert!(w[i].abs() < 1e-12);
            }
            assert!((p[0][1] - c.covariance[0]).abs() < 2e-9 * scale);
            assert!((p[0][2] - c.covariance[1]).abs() < 2e-9 * scale);
            assert!((p[1][2] - c.covariance[2]).abs() < 2e-9 * scale);
            // Switched off (the default), the silent sensor is skipped as before.
            let (q_off, _, p_off) = run(kind, c.q0, c.sigma, &config, &silent, false, true);
            for i in 0..4 {
                assert!((q_off[i] - c.q0[i]).abs() < 1e-12);
            }
            assert!((p_off[0][0] - scale).abs() < 1e-12 * scale);
            assert!(q != q_off);
        }
    }
}

#[test]
fn unusable_silence_leaves_the_result_bit_identical() {
    let silent = [f64::NAN, f64::NAN];
    let c = &cases()[0];
    let earth = fine_sensor(5, [HALF, HALF]);
    let sun = fine_sensor(4, [HALF, HALF]);
    for kind in FILTERS {
        let off = run(kind, c.q0, c.sigma, &earth, &silent, false, true);
        assert!(run(kind, c.q0, c.sigma, &sun, &silent, true, true) != off);
        // Eclipse: the Sun sensor is silent whatever the attitude.
        assert!(run(kind, c.q0, c.sigma, &sun, &silent, true, false) == off);
        // The Earth sensor does not depend on the Sun.
        assert!(
            run(kind, c.q0, c.sigma, &earth, &silent, true, false)
                == run(kind, c.q0, c.sigma, &earth, &silent, true, true)
        );
        let mut changed = earth.clone();
        changed.enabled[0] = false;
        assert!(run(kind, c.q0, c.sigma, &changed, &silent, true, true) == off);
        changed = earth.clone();
        changed.fov[0][1] = 0.5 * PI;
        assert!(run(kind, c.q0, c.sigma, &changed, &silent, true, true) == off);
        changed = earth.clone();
        changed.reference[0] = [0.0; 3];
        assert!(run(kind, c.q0, c.sigma, &changed, &silent, true, true) == off);
        // A reading that is only partly NaN is not "no reading".
        let partly = [0.1, f64::NAN];
        assert!(
            run(kind, c.q0, c.sigma, &earth, &partly, true, true)
                == run(kind, c.q0, c.sigma, &earth, &partly, false, true)
        );
        // The filter already has the target 10 sigma out of view.
        let far = 0.5 * (HALF + 10.0 * c.sigma);
        let out = [far.cos(), 0.0, far.sin(), 0.0];
        assert!(
            run(kind, out, c.sigma, &earth, &silent, true, true)
                == run(kind, out, c.sigma, &earth, &silent, false, true)
        );
    }
}

#[test]
fn estimators_carry_the_switch_off_by_default() {
    let mut p = [[0.0; 6]; 6];
    for i in 0..6 {
        p[i][i] = 1e-4;
    }
    let psd = [[1e-10, 0.0, 0.0], [0.0, 1e-10, 0.0], [0.0, 0.0, 1e-10]];
    let base = AttitudeEstimator::new(IDENTITY, [0.0; 3], p, psd, Vec::new()).unwrap();
    let ukf = attitude_sequential_ukf::AttitudeSequentialUKF::new(base.clone(), 1.0, 2.0, 0.0).unwrap();
    assert!(!ukf.fine_sensor_no_reading_update);
    assert!(ukf.with_fine_sensor_no_reading_update(true).fine_sensor_no_reading_update);
    let srukf =
        attitude_sequential_srukf::AttitudeSequentialSRUKF::new(base, 1.0, 2.0, 0.0).unwrap();
    assert!(!srukf.fine_sensor_no_reading_update);
    assert!(srukf.with_fine_sensor_no_reading_update(true).fine_sensor_no_reading_update);
}

/// `step_diagnostics_sun` is what the simulation calls every tick: the switch
/// comes from the estimator and the Sun's state from the caller.
#[test]
fn simulation_entry_point_follows_the_switch_and_the_eclipse() {
    let silent = [f64::NAN, f64::NAN];
    let c = &cases()[0];
    let truth = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    let base = AttitudeEstimator::new(c.q0, [0.0; 3], prior(c.sigma), [[0.0; 3]; 3], Vec::new()).unwrap();
    let sun = fine_sensor(4, [HALF, HALF]);

    let ukf = |on: bool| {
        attitude_sequential_ukf::AttitudeSequentialUKF::new(base.clone(), 1.0, 2.0, 0.0)
            .unwrap()
            .with_fine_sensor_no_reading_update(on)
    };
    let step = attitude_sequential_ukf::step_diagnostics_sun;
    let off = step(&mut ukf(false), 0.0, &silent, &sun, &truth, false, true).unwrap();
    let lit = step(&mut ukf(true), 0.0, &silent, &sun, &truth, false, true).unwrap();
    let dark = step(&mut ukf(true), 0.0, &silent, &sun, &truth, false, false).unwrap();
    let default =
        attitude_sequential_ukf::step_diagnostics(&mut ukf(true), 0.0, &silent, &sun, &truth, false)
            .unwrap();
    for i in 0..4 {
        assert!((lit[i] - c.q1[i]).abs() < 1e-9);
        assert_eq!(dark[i], off[i]);
        assert_eq!(default[i], off[i]);
    }

    let srukf = |on: bool| {
        attitude_sequential_srukf::AttitudeSequentialSRUKF::new(base.clone(), 1.0, 2.0, 0.0)
            .unwrap()
            .with_fine_sensor_no_reading_update(on)
    };
    let step = attitude_sequential_srukf::step_diagnostics_sun;
    let off = step(&mut srukf(false), 0.0, &silent, &sun, &truth, false, true).unwrap();
    let lit = step(&mut srukf(true), 0.0, &silent, &sun, &truth, false, true).unwrap();
    let dark = step(&mut srukf(true), 0.0, &silent, &sun, &truth, false, false).unwrap();
    for i in 0..4 {
        assert!((lit[i] - c.q1[i]).abs() < 1e-9);
        assert_eq!(dark[i], off[i]);
    }
}
