//! GNSS pass-through against closed forms: the reading and covariance pass
//! through, ECEF-axis noise rotates by the Earth rotation angle at J2000, and
//! a Monte Carlo NEES of the pass-through error is chi-square(6) consistent.

// Tests index several arrays at once, like the reference formulas.
#![allow(clippy::needless_range_loop)]

use super::base::{measurement_covariance, Mat6, OrbitMeasurement};
use super::orbit_gnss::orbit_gnss;
use super::orbit_test_support::{cholesky, diag, draw, era, quadratic, rz};

const J2000: f64 = 2451545.0;

fn noise() -> Mat6 {
    [
        [100.0, 20.0, 0.0, 1.0, 0.0, 0.0],
        [20.0, 64.0, 5.0, 0.0, 0.5, 0.0],
        [0.0, 5.0, 36.0, 0.0, 0.0, 0.2],
        [1.0, 0.0, 0.0, 0.04, 0.001, 0.0],
        [0.0, 0.5, 0.0, 0.001, 0.0225, 0.0],
        [0.0, 0.0, 0.2, 0.0, 0.0, 0.01],
    ]
}

fn scaled(a: &Mat6, s: f64) -> Mat6 {
    std::array::from_fn(|i| std::array::from_fn(|j| a[i][j] * s))
}

#[test]
fn estimate_is_the_first_finite_reading_with_its_covariance() {
    let gnss = orbit_gnss("sensor", Vec::new()).unwrap();
    let estimate = gnss.prepare();
    assert!(!estimate.valid);
    assert!(estimate.position[0].is_nan());
    let reading = [6.9e6, 1.0e3, -2.0e3, 1.0, 7.6e3, 0.5];
    let shifted = reading.map(|v| v + 100.0);
    let measurements = [
        OrbitMeasurement {
            value: [f64::NAN; 6],
            noise: noise(),
        },
        OrbitMeasurement {
            value: reading,
            noise: scaled(&noise(), 4.0),
        },
        OrbitMeasurement {
            value: shifted,
            noise: noise(),
        },
    ];
    let estimate = gnss.update(&estimate, &measurements, 10.0, J2000).unwrap();
    assert!(estimate.valid);
    assert_eq!(estimate.state(), reading);
    assert_eq!(estimate.covariance, scaled(&noise(), 4.0));
    let held = gnss
        .update(
            &estimate,
            &[OrbitMeasurement {
                value: [f64::NAN; 6],
                noise: noise(),
            }],
            10.0,
            J2000 + 1e-3,
        )
        .unwrap();
    assert_eq!(held.state(), reading);
    assert_eq!(held.covariance, scaled(&noise(), 4.0));
    assert_eq!(held.julian_date, J2000 + 1e-3);
}

#[test]
fn ecef_noise_rotates_with_the_earth_rotation_angle() {
    let std_ecef = [3.0, 7.0, 11.0, 0.05, 0.2, 0.4];
    let d = diag(std_ecef.map(|s| s * s));
    let rotated = measurement_covariance(&d, true, J2000);
    let c = rz(era(J2000));
    for start in [0usize, 3] {
        let tol = 2e-4 * std_ecef[start + 2] * std_ecef[start + 2];
        for i in 0..3 {
            for j in 0..3 {
                let expected: f64 = (0..3)
                    .map(|k| c[i][k] * std_ecef[start + k] * std_ecef[start + k] * c[j][k])
                    .sum();
                assert!((rotated[start + i][start + j] - expected).abs() < tol);
                assert_eq!(rotated[start + i][start + j], rotated[start + j][start + i]);
            }
        }
    }
    for i in 0..3 {
        for j in 3..6 {
            assert_eq!(rotated[i][j], 0.0);
        }
    }
    for jd in [2451545.0, 2460000.25, 2461000.5] {
        let r = measurement_covariance(&d, true, jd);
        for start in [0usize, 3] {
            let trace: f64 = (0..3).map(|i| r[start + i][start + i]).sum();
            let want: f64 = (0..3).map(|i| d[start + i][start + i]).sum();
            assert!((trace - want).abs() <= 1e-13 * want);
            // det is preserved too: the eigenvalues are the ECEF variances.
            let m = |i: usize, j: usize| r[start + i][start + j];
            let det = m(0, 0) * (m(1, 1) * m(2, 2) - m(1, 2) * m(2, 1))
                - m(0, 1) * (m(1, 0) * m(2, 2) - m(1, 2) * m(2, 0))
                + m(0, 2) * (m(1, 0) * m(2, 1) - m(1, 1) * m(2, 0));
            let want_det: f64 = (0..3).map(|i| d[start + i][start + i]).product();
            assert!((det - want_det).abs() <= 1e-11 * want_det);
        }
    }
    let ecef = orbit_gnss("ecef", Vec::new()).unwrap();
    let reading = [7.0e6, 0.0, 0.0, 0.0, 7.5e3, 0.0];
    let estimate = ecef
        .update(
            &ecef.prepare(),
            &[OrbitMeasurement {
                value: reading,
                noise: d,
            }],
            0.0,
            J2000,
        )
        .unwrap();
    assert_eq!(estimate.covariance, rotated);
    assert_eq!(measurement_covariance(&noise(), false, J2000), noise());
}

#[test]
fn pass_through_error_is_nees_consistent() {
    let gnss = orbit_gnss("sensor", Vec::new()).unwrap();
    let l = cholesky(&noise());
    let truth = [6.9e6, -1.0e5, 2.0e5, 10.0, 7.5e3, -200.0];
    let mut estimate = gnss.prepare();
    let mut total = 0.0;
    for k in 0..400u64 {
        let n = draw(&l, 1, k, 0);
        let z = std::array::from_fn(|i| truth[i] + n[i]);
        estimate = gnss
            .update(
                &estimate,
                &[OrbitMeasurement {
                    value: z,
                    noise: noise(),
                }],
                1.0,
                J2000,
            )
            .unwrap();
        let err = std::array::from_fn(|i| estimate.state()[i] - truth[i]);
        total += quadratic(&estimate.covariance, &err);
    }
    // chi-square(2400) 2.5 % and 97.5 % quantiles.
    assert!(total > 2266.11383082 && total < 2537.67455387, "{total}");
}

#[test]
fn invalid_configuration_is_rejected() {
    assert!(orbit_gnss("itrs", Vec::new()).is_err());
    assert!(orbit_gnss("sensor", vec!["estimated_attitude".into()]).is_err());
}
