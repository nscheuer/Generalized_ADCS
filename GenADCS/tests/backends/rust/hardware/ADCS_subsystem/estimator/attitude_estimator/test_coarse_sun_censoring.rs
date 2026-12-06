//! Clipped coarse Sun sensor readings in the five attitude filters.
//!
//! Reference, independent of the filters: the mean, variance and covariance
//! with the unclipped cosine of the 3.0 sensor reading
//! `y = clip(k * max(0, cos) + noise, 0, saturation)`, by Simpson quadrature
//! over the cosine and the noise, and from them the best linear update.
//! Prior: 0.005 rad per axis, so the cosine is linear in the attitude error to
//! a few 1e-3 of its spread.

use std::f64::consts::PI;

use super::attitude_ekf::Mat7;
use super::attitude_mekf::SensorConfig;
use super::base::Mat6;
use super::{
    attitude_batched_ukf, attitude_ekf, attitude_mekf, attitude_sequential_srukf,
    attitude_sequential_ukf,
};

const SIGMA: f64 = 0.005; // prior attitude standard deviation, rad
const NOISE: f64 = 0.00025; // sensor noise standard deviation
const RATE_VARIANCE: f64 = 1e-8;
const FILTERS: [&str; 5] = ["mekf", "ekf", "ukf", "srukf", "batched_ukf"];

fn simpson_weight(i: usize, n: usize) -> f64 {
    if i == 0 || i == n {
        1.0
    } else if i % 2 == 1 {
        4.0
    } else {
        2.0
    }
}

/// `(E[y], Var[y], Cov(u, y))` for an unclipped cosine `u ~ N(mu, s^2)`.
fn reading_moments(mu: f64, s: f64, saturation: f64) -> (f64, f64, f64) {
    let (nu, nv) = (2000, 800);
    let (du, dv) = (16.0 * s / nu as f64, 16.0 * NOISE / nv as f64);
    let (mut e1, mut e2, mut cross) = (0.0, 0.0, 0.0);
    for i in 0..=nu {
        let z = -8.0 + 16.0 * i as f64 / nu as f64;
        let u = mu + s * z;
        let (mut m1, mut m2) = (0.0, 0.0);
        for j in 0..=nv {
            let t = -8.0 + 16.0 * j as f64 / nv as f64;
            let y = (u.max(0.0) + NOISE * t).max(0.0).min(saturation);
            let weight = simpson_weight(j, nv) * dv / 3.0 * (-0.5 * t * t).exp()
                / (NOISE * (2.0 * PI).sqrt());
            m1 += weight * y;
            m2 += weight * y * y;
        }
        let weight =
            simpson_weight(i, nu) * du / 3.0 * (-0.5 * z * z).exp() / (s * (2.0 * PI).sqrt());
        e1 += weight * m1;
        e2 += weight * m2;
        cross += weight * (u - mu) * m1;
    }
    (e1, e2 - e1 * e1, cross)
}

fn qmul(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
    [
        a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
        a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
        a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
        a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
    ]
}

/// `d q / d e` for `q(e) = Exp(e) * q`: columns orthogonal with norm 1/2.
fn error_to_quaternion(q: [f64; 4]) -> [[f64; 4]; 3] {
    std::array::from_fn(|i| {
        let mut axis = [0.0; 4];
        axis[1 + i] = 1.0;
        qmul(axis, q).map(|x| 0.5 * x)
    })
}

/// One tick with a single coarse Sun sensor. Returns the attitude correction
/// about x (rad), the posterior attitude variance about x (rad^2) and the
/// largest correction about y or z (rad).
fn run(filter: &str, incidence: f64, reading: f64, saturation: f64) -> (f64, f64, f64) {
    let identity = [1.0, 0.0, 0.0, 0.0];
    let config = SensorConfig {
        code: vec![3],
        orientation: vec![identity],
        misalignment: vec![identity],
        bias: vec![[0.0; 6]],
        noise_cholesky: vec![[[0.0; 6]; 6]],
        normal: vec![[0.0, 0.0, 1.0]],
        fov: vec![[0.0, 0.0]],
        scalars: vec![[saturation, 1.0, NOISE]],
        enabled: vec![true],
        offsets: vec![0],
        reference: vec![[0.0, 0.0, 1.0]],
    };
    let q0 = [(0.5 * incidence).cos(), (0.5 * incidence).sin(), 0.0, 0.0];
    let w0 = [0.0; 3];
    let mut p6: Mat6 = [[0.0; 6]; 6];
    for i in 0..6 {
        p6[i][i] = if i < 3 { SIGMA * SIGMA } else { RATE_VARIANCE };
    }
    let psd = [[0.0; 3]; 3];
    let z = [reading];
    let (q1, variance_x) = match filter {
        "ekf" => {
            let g = error_to_quaternion(q0);
            let mut p7: Mat7 = [[0.0; 7]; 7];
            for a in 0..4 {
                for b in 0..4 {
                    p7[a][b] = (0..3).map(|i| g[i][a] * SIGMA * SIGMA * g[i][b]).sum();
                }
            }
            for i in 4..7 {
                p7[i][i] = RATE_VARIANCE;
            }
            let (q1, _, p1) = attitude_ekf::step(q0, w0, p7, psd, 0.0, &z, &config).unwrap();
            let g1 = error_to_quaternion(q1)[0];
            let variance: f64 = (0..4)
                .map(|a| (0..4).map(|b| g1[a] * p1[a][b] * g1[b]).sum::<f64>())
                .sum();
            (q1, 16.0 * variance)
        }
        "mekf" => {
            let (q1, _, p1) = attitude_mekf::step(q0, w0, p6, psd, 0.0, &z, &config).unwrap();
            (q1, p1[0][0])
        }
        "ukf" => {
            let (q1, _, p1) =
                attitude_sequential_ukf::step(q0, w0, p6, psd, 0.0, &z, &config, 1.0, 2.0, 0.0)
                    .unwrap();
            (q1, p1[0][0])
        }
        "srukf" => {
            let (q1, _, p1) =
                attitude_sequential_srukf::step(q0, w0, p6, psd, 0.0, &z, &config, 1.0, 2.0, 0.0)
                    .unwrap();
            (q1, p1[0][0])
        }
        _ => {
            let (q1, _, p1) =
                attitude_batched_ukf::step(q0, w0, p6, psd, 0.0, &z, &config, 1.0, 2.0, 0.0)
                    .unwrap();
            (q1, p1[0][0])
        }
    };
    let dq = qmul(q1, [q0[0], -q0[1], -q0[2], -q0[3]]);
    let shift = [2.0 * dq[1] / dq[0], 2.0 * dq[2] / dq[0], 2.0 * dq[3] / dq[0]];
    (shift[0], variance_x, shift[1].abs().max(shift[2].abs()))
}

#[test]
fn clipped_readings_give_the_best_linear_update() {
    // (Sun incidence angle in rad, reading, saturation). The cosine has
    // standard deviation sin(incidence) * 0.005 under the prior.
    let edge = 0.5 * PI;
    let knee = 0.9_f64.acos();
    let cases = [
        (edge + 0.0025, 0.005, 2.5), // estimate in the dark, valid reading
        (edge - 0.0025, 0.0, 2.5),   // estimate lit, reading clipped at zero
        (knee + 0.0025, 0.9, 0.9),   // estimate unsaturated, saturated reading
        (knee - 0.0025, 0.897, 0.9), // estimate saturated, valid reading
    ];
    for (incidence, reading, saturation) in cases {
        let mu = incidence.cos();
        let slope = -incidence.sin(); // d cos / d (rotation about x)
        let s = slope.abs() * SIGMA;
        let (mean, variance, covariance) = reading_moments(mu, s, saturation);
        // Best linear update of the x attitude error e, with Cov(e, u) = slope * sigma^2.
        let gain = slope * SIGMA * SIGMA * covariance / (s * s * variance);
        let shift = gain * (reading - mean);
        let reduction = gain * gain * variance;
        for filter in FILTERS {
            let (shift_x, variance_x, off_axis) = run(filter, incidence, reading, saturation);
            assert!(
                (shift_x - shift).abs() < 0.03 * shift.abs(),
                "{filter} at {incidence}: shift {shift_x}, reference {shift}"
            );
            assert!(
                ((SIGMA * SIGMA - variance_x) - reduction).abs() < 0.03 * reduction,
                "{filter} at {incidence}: variance {variance_x}, reference {}",
                SIGMA * SIGMA - reduction
            );
            assert!(off_axis < 1e-3 * shift.abs(), "{filter} at {incidence}: {off_axis}");
        }
    }
}

#[test]
fn readings_far_from_the_limits_give_the_textbook_update() {
    // Cosine 0.5, 115 standard deviations inside both limits: the Kalman
    // update with H = slope and R = noise^2. The unscented filters also see
    // the cosine's curvature over the sigma spread.
    let (incidence, reading) = (PI / 3.0, 0.5025);
    let slope = -incidence.sin();
    let variance = slope * slope * SIGMA * SIGMA + NOISE * NOISE;
    let gain = slope * SIGMA * SIGMA / variance;
    for filter in FILTERS {
        let (shift_x, variance_x, _) = run(filter, incidence, reading, 2.5);
        assert!(
            (shift_x - gain * (reading - 0.5)).abs() < 1e-2 * (gain * 0.0025).abs(),
            "{filter}: shift {shift_x}"
        );
        assert!(
            ((SIGMA * SIGMA - variance_x) - gain * gain * variance).abs()
                < 1e-2 * gain * gain * variance,
            "{filter}: variance {variance_x}"
        );
    }
}
