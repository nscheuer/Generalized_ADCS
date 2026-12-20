//! Orbit EKF against independent references: the J-gravity kernel (central
//! differences for the gradient), an in-test RK4 (state and finite-difference
//! STM), closed-form Kalman algebra, and NEES consistency (Bar-Shalom, Li &
//! Kirubarajan 2001, sec. 5.4) on a Keplerian truth and on a J2 truth
//! integrated here with RK4 at a 0.1 s substep.

// Tests index several arrays at once, like the reference formulas.
#![allow(clippy::needless_range_loop)]

use super::base::{
    rk4_state_and_stm, two_body_derivative, two_body_gradient, Mat6, OrbitMeasurement, Vec6,
};
use super::orbit_ekf::orbit_ekf;
use super::orbit_test_support::{
    accel, cholesky, diag, draw, kepler_state, quadratic, rk4_reference,
};

const JD: f64 = 2461000.5;

fn noise() -> Mat6 {
    diag([100.0, 100.0, 100.0, 0.01, 0.01, 0.01])
}
fn prior() -> Mat6 {
    diag([1e6, 1e6, 1e6, 1.0, 1.0, 1.0])
}
fn max_abs(a: &Mat6, b: &Mat6) -> f64 {
    (0..6)
        .flat_map(|i| (0..6).map(move |j| (i, j)))
        .map(|(i, j)| (a[i][j] - b[i][j]).abs())
        .fold(0.0, f64::max)
}

const POSITIONS: [[f64; 3]; 3] = [
    [6.878e6, 0.0, 0.0],
    [3.1e6, -4.2e6, 4.5e6],
    [-1.0e6, 2.0e6, -6.6e6],
];

#[test]
fn derivative_and_gradient_match_the_gravity_kernel() {
    for degree in [0, 2] {
        for r in POSITIONS {
            let x = [r[0], r[1], r[2], 1.0, 7.5e3, -3.0];
            let d = two_body_derivative(&x, degree);
            let a = accel(r, degree == 2);
            let scale = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt();
            for i in 0..3 {
                assert_eq!(d[i], x[i + 3]);
                assert!((d[i + 3] - a[i]).abs() <= 1e-13 * scale);
            }
            let g = two_body_gradient(&r, degree);
            let mut numeric = [[0.0; 3]; 3];
            for j in 0..3 {
                let (mut plus, mut minus) = (r, r);
                plus[j] += 1.0;
                minus[j] -= 1.0;
                let (ap, am) = (accel(plus, degree == 2), accel(minus, degree == 2));
                for i in 0..3 {
                    numeric[i][j] = (ap[i] - am[i]) / 2.0;
                }
            }
            let largest = numeric
                .iter()
                .flatten()
                .fold(0.0_f64, |m, v| m.max(v.abs()));
            for i in 0..3 {
                for j in 0..3 {
                    assert!((g[i][j] - numeric[i][j]).abs() <= 1e-9 * largest);
                }
            }
        }
    }
}

#[test]
fn rk4_state_and_stm_match_an_independent_rk4_step() {
    let x = [3.1e6, -4.2e6, 4.5e6, -5.0e3, -4.0e3, 2.0e3];
    for dt in [1.0, 10.0, 60.0] {
        let (next, phi) = rk4_state_and_stm(&x, dt, 2);
        let reference = rk4_reference(&x, dt, true);
        for i in 0..6 {
            assert!((next[i] - reference[i]).abs() < 1e-6);
        }
        let scale = [100.0, 100.0, 100.0, 1.0, 1.0, 1.0];
        let mut numeric = [[0.0; 6]; 6];
        for j in 0..6 {
            let (mut plus, mut minus) = (x, x);
            plus[j] += scale[j];
            minus[j] -= scale[j];
            let (p, m) = (
                rk4_reference(&plus, dt, true),
                rk4_reference(&minus, dt, true),
            );
            for i in 0..6 {
                numeric[i][j] = (p[i] - m[i]) / (2.0 * scale[j]);
            }
        }
        assert!(max_abs(&phi, &numeric) < 1e-9 * dt.max(1.0));
    }
}

#[test]
fn first_tick_updates_only_and_later_ticks_add_q() {
    let x0 = kepler_state(0.0);
    let q = diag([4.0, 4.0, 4.0, 1e-4, 1e-4, 1e-4]);
    let ekf = orbit_ekf(
        [x0[0], x0[1], x0[2]],
        [x0[3], x0[4], x0[5]],
        prior(),
        q,
        2,
        "sensor",
        Vec::new(),
    )
    .unwrap();
    let missing = [OrbitMeasurement {
        value: [f64::NAN; 6],
        noise: noise(),
    }];
    let e = ekf.update(&ekf.prepare(), &missing, 10.0, JD).unwrap();
    assert_eq!(e.state(), x0);
    assert_eq!(e.covariance, prior());
    let e = ekf.update(&e, &missing, 10.0, JD).unwrap();
    let (xp, phi) = rk4_state_and_stm(&x0, 10.0, 2);
    for i in 0..6 {
        assert!((e.state()[i] - xp[i]).abs() < 1e-8);
    }
    let expected: Mat6 = std::array::from_fn(|i| {
        std::array::from_fn(|j| {
            (0..6)
                .map(|k| {
                    (0..6)
                        .map(|l| phi[i][k] * prior()[k][l] * phi[j][l])
                        .sum::<f64>()
                })
                .sum::<f64>()
                + q[i][j]
        })
    });
    assert!(max_abs(&e.covariance, &expected) <= 1e-12 * 1e6);
}

#[test]
fn one_update_equals_the_closed_form_scalar_gain() {
    // Diagonal P and R: K is diagonal with p / (p + r) per axis.
    let x0 = kepler_state(0.0);
    let ekf = orbit_ekf(
        [x0[0], x0[1], x0[2]],
        [x0[3], x0[4], x0[5]],
        prior(),
        [[0.0; 6]; 6],
        2,
        "sensor",
        Vec::new(),
    )
    .unwrap();
    let delta = [30.0, -20.0, 10.0, 0.3, -0.1, 0.2];
    let z: Vec6 = std::array::from_fn(|i| x0[i] + delta[i]);
    let u = ekf
        .update(
            &ekf.prepare(),
            &[OrbitMeasurement {
                value: z,
                noise: noise(),
            }],
            0.0,
            JD,
        )
        .unwrap();
    for i in 0..6 {
        let k = prior()[i][i] / (prior()[i][i] + noise()[i][i]);
        assert!((u.state()[i] - (x0[i] + k * delta[i])).abs() < 1e-8);
        assert!((u.covariance[i][i] - (1.0 - k) * prior()[i][i]).abs() < 1e-9 * prior()[i][i]);
    }
    // Two receivers equal the stacked update: for diagonal matrices the
    // information adds, 1/p+ = 1/p + 1/r1 + 1/r2.
    let z2: Vec6 = std::array::from_fn(|i| x0[i] - 3.0);
    let r2 = diag([250.0, 250.0, 250.0, 0.025, 0.025, 0.025]);
    let u = ekf
        .update(
            &ekf.prepare(),
            &[
                OrbitMeasurement {
                    value: z,
                    noise: noise(),
                },
                OrbitMeasurement {
                    value: z2,
                    noise: r2,
                },
            ],
            0.0,
            JD,
        )
        .unwrap();
    for i in 0..6 {
        let info = 1.0 / prior()[i][i] + 1.0 / noise()[i][i] + 1.0 / r2[i][i];
        let expected =
            x0[i] + (z[i] - x0[i]) / noise()[i][i] / info + (z2[i] - x0[i]) / r2[i][i] / info;
        assert!((u.covariance[i][i] - 1.0 / info).abs() < 1e-9 * prior()[i][i]);
        assert!((u.state()[i] - expected).abs() < 1e-7);
    }
}

fn run_filter(truths: &[Vec6], dt: f64, degree: i32, seed: u64) -> (Vec<f64>, f64) {
    let lp = cholesky(&prior());
    let lr = cholesky(&noise());
    let offset = draw(&lp, seed, 0, 1);
    let x0: Vec6 = std::array::from_fn(|i| truths[0][i] + offset[i]);
    let ekf = orbit_ekf(
        [x0[0], x0[1], x0[2]],
        [x0[3], x0[4], x0[5]],
        prior(),
        [[0.0; 6]; 6],
        degree,
        "sensor",
        Vec::new(),
    )
    .unwrap();
    let mut estimate = ekf.prepare();
    let mut nees = Vec::new();
    let mut last = 0.0;
    for (k, truth) in truths.iter().enumerate() {
        let n = draw(&lr, seed, k as u64 + 1, 0);
        let z: Vec6 = std::array::from_fn(|i| truth[i] + n[i]);
        estimate = ekf
            .update(
                &estimate,
                &[OrbitMeasurement {
                    value: z,
                    noise: noise(),
                }],
                if k == 0 { 0.0 } else { dt },
                JD + k as f64 * dt / 86400.0,
            )
            .unwrap();
        let err: Vec6 = std::array::from_fn(|i| estimate.state()[i] - truth[i]);
        nees.push(quadratic(&estimate.covariance, &err));
        last = (err[0] * err[0] + err[1] * err[1] + err[2] * err[2]).sqrt();
    }
    (nees, last)
}

/// At least 90 % of the run-averaged NEES values, and their time mean, lie in
/// the chi-square(6 M)/M 95 % band (M = 20 runs).
fn assert_nees_consistent(nees: &[Vec<f64>]) {
    let (lower, upper) = (4.5786321, 7.61057014);
    let steps = nees[0].len();
    let runs = nees.len() as f64;
    let averages: Vec<f64> = (0..steps)
        .map(|k| nees.iter().map(|r| r[k]).sum::<f64>() / runs)
        .collect();
    let inside = averages
        .iter()
        .filter(|a| **a > lower && **a < upper)
        .count();
    let mean = averages.iter().sum::<f64>() / steps as f64;
    assert!(
        inside as f64 >= 0.9 * steps as f64,
        "{inside}/{steps} in band"
    );
    assert!(mean > lower && mean < upper, "mean {mean}");
}

#[test]
fn ekf_is_nees_consistent_on_a_keplerian_truth() {
    let truths: Vec<Vec6> = (0..=120).map(|k| kepler_state(10.0 * k as f64)).collect();
    let mut nees = Vec::new();
    let mut sum_sq = 0.0;
    for seed in 0..20 {
        let (run, last) = run_filter(&truths, 10.0, 0, seed);
        nees.push(run);
        sum_sq += last * last;
    }
    assert_nees_consistent(&nees);
    assert!((sum_sq / 20.0).sqrt() < 100.0);
}

#[test]
fn ekf_is_nees_consistent_on_a_j2_truth() {
    let mut truths = vec![kepler_state(0.0)];
    let mut s = truths[0];
    for _ in 0..120 {
        for _ in 0..100 {
            s = rk4_reference(&s, 0.1, true);
        }
        truths.push(s);
    }
    let nees: Vec<Vec<f64>> = (0..20)
        .map(|seed| run_filter(&truths, 10.0, 2, seed).0)
        .collect();
    assert_nees_consistent(&nees);
}

#[test]
fn invalid_configuration_is_rejected() {
    let x0 = kepler_state(0.0);
    let (r, v) = ([x0[0], x0[1], x0[2]], [x0[3], x0[4], x0[5]]);
    let negative = diag([-1.0; 6]);
    assert!(orbit_ekf(r, v, negative, [[0.0; 6]; 6], 2, "sensor", Vec::new()).is_err());
    assert!(orbit_ekf(r, v, prior(), [[0.0; 6]; 6], 3, "sensor", Vec::new()).is_err());
    assert!(orbit_ekf(
        [f64::NAN, 0.0, 0.0],
        v,
        prior(),
        [[0.0; 6]; 6],
        2,
        "sensor",
        Vec::new()
    )
    .is_err());
    let ekf = orbit_ekf(r, v, prior(), [[0.0; 6]; 6], 2, "sensor", Vec::new()).unwrap();
    assert!(ekf.update(&ekf.prepare(), &[], -1.0, JD).is_err());
}
