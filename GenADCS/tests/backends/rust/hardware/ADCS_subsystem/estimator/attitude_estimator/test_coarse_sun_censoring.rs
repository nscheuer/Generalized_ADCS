//! Clipped coarse Sun sensor readings in the five attitude filters.
//!
//! Reference, independent of the filters: the mean, variance and covariance
//! with the unclipped cosine of the 3.0 sensor reading
//! `y = clip(k * max(0, cos) + noise, 0, saturation)`, by Simpson quadrature
//! over the cosine and the noise, and from them the best linear update.
//! Prior: 0.005 rad per axis, so the cosine is linear in the attitude error to
//! a few 1e-3 of its spread.
// Tests index several arrays at once, like the reference formulas.
#![allow(clippy::needless_range_loop)]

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
        ..SensorConfig::default()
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
        (knee - 0.0025, 0.898, 0.9), // estimate saturated, valid reading
    ];
    // The two valid readings are within 1 sigma of the limit. Further out the
    // best linear update would pass the reading and the step is bounded
    // instead: see unlikely_valid_reading_is_not_overshot.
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

#[test]
fn unlikely_valid_reading_is_not_overshot() {
    // Estimate 1 sigma in the dark, reading 0.03 (6 sigma of the cosine above
    // the dark level): the reading is the cosine plus noise, so the estimate
    // moves by the Kalman step on the unclipped cosine, 0.0349 rad (0.0350 rad
    // explains the reading exactly). The best linear update over all readings
    // would move it 0.068 rad.
    let (incidence, reading) = (0.5 * PI + SIGMA, 0.03);
    let slope = -incidence.sin();
    let variance = slope * slope * SIGMA * SIGMA + NOISE * NOISE;
    let shift = slope * SIGMA * SIGMA / variance * (reading - incidence.cos());
    for filter in FILTERS {
        let (shift_x, variance_x, _) = run(filter, incidence, reading, 2.5);
        assert!(
            (shift_x - shift).abs() < 0.03 * shift.abs(),
            "{filter}: shift {shift_x}, reference {shift}"
        );
        assert!(variance_x > SIGMA * SIGMA * NOISE * NOISE / variance, "{filter}: {variance_x}");
    }
}

fn qexp(v: [f64; 3]) -> [f64; 4] {
    let angle = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if angle < 1e-300 {
        return [1.0, 0.0, 0.0, 0.0];
    }
    let scale = (0.5 * angle).sin() / angle;
    [(0.5 * angle).cos(), scale * v[0], scale * v[1], scale * v[2]]
}

/// Third column of the rotation matrix of `q`: the Sun direction `[0, 0, 1]` in the body.
fn sun_in_body(q: [f64; 4]) -> [f64; 3] {
    let [w, x, y, z] = q;
    [2.0 * (x * z + w * y), 2.0 * (y * z - w * x), 1.0 - 2.0 * (x * x + y * y)]
}

fn positive_definite(p: &Mat6) -> bool {
    let mut l = [[0.0; 6]; 6];
    for i in 0..6 {
        for j in 0..=i {
            let sum: f64 = p[i][j] - (0..j).map(|k| l[i][k] * l[j][k]).sum::<f64>();
            if i == j {
                if !(sum > 0.0) {
                    return false;
                }
                l[i][i] = sum.sqrt();
            } else {
                l[i][j] = sum / l[j][j];
            }
        }
    }
    true
}

/// Acquisition from a 1.5 rad prior with the given initial attitude error:
/// gyro and six coarse Sun sensors (saturation equal to the sensitivity) on a
/// body spinning at 0.05 rad/s about an axis 20 deg from the Sun line, 60
/// noise-free ticks. Returns the largest covariance entry seen, or infinity
/// if the covariance stops being finite (and, for the 6-state filters,
/// positive definite).
fn wide_prior_loop(filter: &str, error: [f64; 3]) -> f64 {
    let identity = [1.0, 0.0, 0.0, 0.0];
    let prior: f64 = 1.5;
    let tilt = 20.0 * PI / 180.0;
    let rate = [0.05 * tilt.sin(), 0.0, 0.05 * tilt.cos()];
    let mut gyro_cholesky = [[0.0; 6]; 6];
    for i in 0..3 {
        gyro_cholesky[i][i] = 1e-3;
    }
    let mut normals = vec![[0.0, 0.0, 1.0]];
    for i in 0..6 {
        let mut normal = [0.0; 3];
        normal[i / 2] = if i % 2 == 0 { 1.0 } else { -1.0 };
        normals.push(normal);
    }
    let mut noise_cholesky = vec![[[0.0; 6]; 6]; 7];
    noise_cholesky[0] = gyro_cholesky;
    let mut scalars = vec![[1.0, 1.0, 5e-3]; 7];
    scalars[0] = [0.0; 3];
    let config = SensorConfig {
        code: vec![0, 3, 3, 3, 3, 3, 3],
        orientation: vec![identity; 7],
        misalignment: vec![identity; 7],
        bias: vec![[0.0; 6]; 7],
        noise_cholesky,
        normal: normals.clone(),
        fov: vec![[0.0, 0.0]; 7],
        scalars,
        enabled: vec![true; 7],
        offsets: vec![0, 3, 4, 5, 6, 7, 8],
        reference: vec![[0.0, 0.0, 1.0]; 7],
        ..SensorConfig::default()
    };
    let mut q_true = identity;
    let mut q = qmul(qexp(error), q_true);
    let mut w = [0.0; 3];
    let mut p6: Mat6 = [[0.0; 6]; 6];
    for i in 0..6 {
        p6[i][i] = if i < 3 { prior * prior } else { 0.01 };
    }
    let mut p7: Mat7 = [[0.0; 7]; 7];
    let g = error_to_quaternion(q);
    for a in 0..4 {
        for b in 0..4 {
            p7[a][b] = (0..3).map(|i| g[i][a] * prior * prior * g[i][b]).sum();
        }
    }
    for i in 4..7 {
        p7[i][i] = 0.01;
    }
    let mut psd = [[0.0; 3]; 3];
    for i in 0..3 {
        psd[i][i] = 1e-10;
    }
    let mut largest: f64 = 0.0;
    for _ in 0..60 {
        q_true = qmul(qexp([-rate[0], -rate[1], -rate[2]]), q_true);
        let sun = sun_in_body(q_true);
        let mut z = [0.0; 9];
        z[..3].copy_from_slice(&rate);
        for i in 0..6 {
            let n = normals[1 + i];
            // Not clamp(): max() maps NaN to 0.0, like the sensor model.
            #[allow(clippy::manual_clamp)]
            let reading = (n[0] * sun[0] + n[1] * sun[1] + n[2] * sun[2])
                .max(0.0)
                .min(1.0);
            z[3 + i] = reading;
        }
        let entries: Vec<f64> = match filter {
            "ekf" => {
                let Ok((q1, w1, p1)) = attitude_ekf::step(q, w, p7, psd, 1.0, &z, &config) else {
                    return f64::INFINITY;
                };
                (q, w, p7) = (q1, w1, p1);
                p7.iter().flatten().copied().collect()
            }
            _ => {
                let result = if filter == "mekf" {
                    attitude_mekf::step(q, w, p6, psd, 1.0, &z, &config)
                } else {
                    attitude_batched_ukf::step(q, w, p6, psd, 1.0, &z, &config, 1.0, 2.0, 0.0)
                };
                let Ok((q1, w1, p1)) = result else {
                    return f64::INFINITY;
                };
                (q, w, p6) = (q1, w1, p1);
                if !positive_definite(&p6) {
                    return f64::INFINITY;
                }
                p6.iter().flatten().copied().collect()
            }
        };
        if !entries.iter().chain(q.iter()).all(|x| x.is_finite()) {
            return f64::INFINITY;
        }
        largest = entries.iter().fold(largest, |m, x| m.max(x.abs()));
    }
    largest
}

#[test]
fn wide_prior_keeps_the_covariance_finite() {
    // Acquisition from a 1.5 rad prior. The cosine's spread exceeds its
    // range, so the linearised update is crude, but the covariance must stay
    // finite and positive definite. The clipped-reading step without its
    // bounds made the MEKF covariance exceed 1e11 rad^2 within three ticks in
    // both cases. The prior itself is 2.25 rad^2.
    for filter in ["mekf", "ekf", "batched_ukf"] {
        for error in [[-0.7, 1.1, 0.4], [0.3, 0.2, -1.4]] {
            let largest = wide_prior_loop(filter, error);
            assert!(largest < 1e3, "{filter} from {error:?}: {largest}");
        }
    }
}
