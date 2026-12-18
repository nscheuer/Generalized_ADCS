//! Analytic measurement Jacobians of the attitude filters (issue #882, S3,
//! S10, S11) against Richardson-extrapolated central differences.
//!
//! The reference differences the prediction with steps h, h/2, h/4
//! (h = 1e-2) and removes the h^2 and h^4 error terms: about 12 correct
//! digits on these smooth functions, against about 8 for the single 1e-7
//! step the filters used before. Tolerance: 1e-9 of the largest entry.

use super::attitude_ekf::{tracker_jacobian, tracker_residual};
use super::attitude_mekf::SensorConfig;
use super::direction_correction::{
    direction_attitude_jacobian, direction_prediction, latent_prediction,
};
use math_native::{
    matmul3, qmul, qnormalize_unchecked, quat_to_mat3, rotvec_to_quat, so3_left_jacobian,
    so3_left_jacobian_inverse,
};

const TOLERANCE: f64 = 1e-9;

/// Deterministic normal draws (xorshift64* and Box-Muller).
struct Normal(u64);

impl Normal {
    fn uniform(&mut self) -> f64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        ((self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }
    fn next(&mut self) -> f64 {
        let (a, b) = (self.uniform(), self.uniform());
        (-2.0 * a.ln()).sqrt() * (2.0 * std::f64::consts::PI * b).cos()
    }
    fn quaternion(&mut self) -> [f64; 4] {
        qnormalize_unchecked([self.next(), self.next(), self.next(), self.next()])
    }
    fn vector(&mut self) -> [f64; 3] {
        [self.next(), self.next(), self.next()]
    }
}

/// Richardson-extrapolated central difference of `f` along one direction.
fn richardson(f: impl Fn(f64) -> Vec<f64>) -> Vec<f64> {
    let central = |h: f64| -> Vec<f64> {
        f(h).iter()
            .zip(f(-h))
            .map(|(p, m)| (p - m) / (2.0 * h))
            .collect()
    };
    let h = 1e-2;
    let (d1, d2, d3) = (central(h), central(h / 2.0), central(h / 4.0));
    (0..d1.len())
        .map(|i| {
            let r1 = (4.0 * d2[i] - d1[i]) / 3.0;
            let r2 = (4.0 * d3[i] - d2[i]) / 3.0;
            (16.0 * r2 - r1) / 15.0
        })
        .collect()
}

/// Columns of the numerical Jacobian of `f(Exp(e) q)` in `e` or, with `full`,
/// of `f(x / |x|)` in the four components `x`.
fn numerical(f: &dyn Fn([f64; 4]) -> Vec<f64>, q: [f64; 4], full: bool) -> Vec<Vec<f64>> {
    (0..if full { 4 } else { 3 })
        .map(|j| {
            richardson(|step| {
                if full {
                    let mut x = q;
                    x[j] += step;
                    f(qnormalize_unchecked(x))
                } else {
                    let mut e = [0.0; 3];
                    e[j] = step;
                    f(qmul(rotvec_to_quat(e), q))
                }
            })
        })
        .collect()
}

/// Largest difference over the largest reference entry; `columns[j][row]`.
fn relative_error(actual: impl Fn(usize, usize) -> f64, columns: &[Vec<f64>]) -> f64 {
    let mut error: f64 = 0.0;
    let mut scale: f64 = 0.0;
    for (j, column) in columns.iter().enumerate() {
        for (row, value) in column.iter().enumerate() {
            error = error.max((actual(row, j) - value).abs());
            scale = scale.max(value.abs());
        }
    }
    error / scale
}

fn scene(code: i64, rng: &mut Normal) -> SensorConfig {
    let mut reference = rng.vector();
    if code == 1 {
        reference = reference.map(|x| 3e-5 * x);
    }
    let normal = qnormalize_unchecked([0.0, rng.next(), rng.next(), rng.next()]);
    SensorConfig {
        code: vec![code],
        orientation: vec![rng.quaternion()],
        misalignment: vec![rng.quaternion()],
        bias: vec![[
            0.01 * rng.next(),
            0.01 * rng.next(),
            0.01 * rng.next(),
            0.0,
            0.0,
            0.0,
        ]],
        noise_cholesky: vec![[[0.0; 6]; 6]],
        normal: vec![[normal[1], normal[2], normal[3]]],
        fov: vec![[1.4, 1.4]],
        scalars: vec![[100.0, 1.3, 0.0]],
        enabled: vec![true],
        offsets: vec![0],
        reference: vec![reference],
        ..SensorConfig::default()
    }
}

/// 0.1 rad from the field of view edge and the coarse Sun cut-off.
fn readable(config: &SensorConfig, q: [f64; 4], clipped: bool) -> bool {
    let mount = quat_to_mat3(qmul(config.misalignment[0], config.orientation[0]));
    let r = config.reference[0];
    let n = (r[0] * r[0] + r[1] * r[1] + r[2] * r[2]).sqrt();
    let unit = r.map(|x| x / n);
    let s = math_native::mv3(matmul3(mount, quat_to_mat3(q)), unit);
    match config.code[0] {
        3 => !clipped || (0..3).map(|k| config.normal[0][k] * s[k]).sum::<f64>() > 0.1,
        4 | 5 => s[0].atan2(s[2]).abs() < 1.3 && s[1].atan2(s[2]).abs() < 1.3,
        _ => true,
    }
}

#[test]
fn direction_jacobians_match_richardson_differences() {
    let mut rng = Normal(0x9E37_79B9_7F4A_7C15);
    for code in [1, 3, 4, 5] {
        for clipped in [false, true] {
            for full in [false, true] {
                for _ in 0..20 {
                    let config = scene(code, &mut rng);
                    let mut q = rng.quaternion();
                    while !readable(&config, q, clipped) {
                        q = rng.quaternion();
                    }
                    let predict = |x: [f64; 4]| -> Vec<f64> {
                        let (width, value) = if clipped {
                            direction_prediction(&config, 0, x)
                        } else {
                            latent_prediction(&config, 0, x)
                        }
                        .unwrap();
                        value[..width].to_vec()
                    };
                    let expected = {
                        let mut padded = [0.0; 3];
                        let value = predict(q);
                        padded[..value.len()].copy_from_slice(&value);
                        padded
                    };
                    let (width, h) =
                        direction_attitude_jacobian(&config, 0, q, &expected, clipped, full)
                            .unwrap();
                    let reference = numerical(&predict, q, full);
                    assert_eq!(width, reference[0].len());
                    let error = relative_error(|row, col| h[row][col], &reference);
                    assert!(error < TOLERANCE, "code {code}: relative error {error:e}");
                }
            }
        }
    }
}

#[test]
fn saturated_magnetometer_rows_are_zero() {
    let mut rng = Normal(7);
    let mut config = scene(1, &mut rng);
    let q = rng.quaternion();
    let (_, field) = direction_prediction(&config, 0, q).unwrap();
    let axis = (0..3)
        .max_by(|a, b| field[*a].abs().total_cmp(&field[*b].abs()))
        .unwrap();
    config.scalars[0][0] = 0.999 * field[axis].abs();
    let (_, clipped) = direction_prediction(&config, 0, q).unwrap();
    let (_, h) = direction_attitude_jacobian(&config, 0, q, &clipped, true, false).unwrap();
    assert!(h[axis].iter().all(|x| *x == 0.0));
}

#[test]
fn tracker_jacobian_matches_richardson_differences() {
    let mut rng = Normal(13);
    for trial in 0..40 {
        let scale = 0.5 + 0.75 * rng.uniform();
        let q = rng.quaternion().map(|x| scale * x);
        let mount = rng.quaternion();
        let direction = qnormalize_unchecked([0.0, rng.next(), rng.next(), rng.next()]);
        let angle = if trial < 4 {
            1e-6f64.powf(trial as f64 / 3.0)
        } else {
            3.0 * rng.uniform()
        };
        let error = [
            direction[1] * angle,
            direction[2] * angle,
            direction[3] * angle,
        ];
        let mut measured = qmul(rotvec_to_quat(error), qmul(mount, qnormalize_unchecked(q)));
        if trial % 2 == 1 {
            measured = measured.map(|x| -x);
        }
        let residual = tracker_residual(q, measured, mount);
        let h = tracker_jacobian(q, residual, mount);
        let norm = (q.iter().map(|x| x * x).sum::<f64>()).sqrt();
        // Raw components at the given length: d f(x / |x|) / dx.
        let reference: Vec<Vec<f64>> = (0..4)
            .map(|j| {
                richardson(|step| {
                    let mut x = q;
                    x[j] += step * norm;
                    tracker_residual(x, measured, mount)
                        .iter()
                        .map(|v| -v / norm)
                        .collect()
                })
            })
            .collect();
        let error = relative_error(|row, col| h[row][col], &reference);
        assert!(error < TOLERANCE, "trial {trial}: relative error {error:e}");
    }
}

#[test]
fn left_jacobian_inverse_inverts_the_left_jacobian() {
    let mut rng = Normal(14);
    for angle in [0.0, 1e-8, 1e-3, 9.9e-3, 1.01e-2, 0.5, 2.0, 3.1] {
        let d = qnormalize_unchecked([0.0, rng.next(), rng.next(), rng.next()]);
        let v = [d[1] * angle, d[2] * angle, d[3] * angle];
        let product = matmul3(so3_left_jacobian(v), so3_left_jacobian_inverse(v));
        for (i, row) in product.iter().enumerate() {
            for (j, value) in row.iter().enumerate() {
                let identity = if i == j { 1.0 } else { 0.0 };
                assert!((value - identity).abs() < 1e-14);
            }
        }
    }
}
