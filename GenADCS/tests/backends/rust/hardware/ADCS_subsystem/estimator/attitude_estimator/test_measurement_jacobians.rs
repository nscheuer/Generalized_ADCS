//! Analytic measurement Jacobians of the attitude filters (issue #882, S3,
//! S10, S11, the MEKF star tracker and the augmented MEKF bias columns)
//! against Richardson-extrapolated central differences.
//!
//! The reference differences the prediction with steps h, h/2, h/4
//! (h = 1e-2) and removes the h^2 and h^4 error terms: about 12 correct
//! digits on these smooth functions, against about 8 for the single 1e-7
//! step the filters used before. Tolerance: 1e-9 of the largest entry.

use super::attitude_ekf::{tracker_jacobian, tracker_residual};
use super::attitude_mekf::{self as mekf, SensorConfig};
use super::direction_correction::{
    direction_attitude_jacobian, direction_bias_jacobian, direction_prediction, latent_prediction,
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
        3 => {
            let cosine = (0..3).map(|k| config.normal[0][k] * s[k]).sum::<f64>();
            // Keep the finite-difference stencil on one side of the optical edge.
            (cosine - config.fov[0][0].cos()).abs() > 0.1 && (!clipped || cosine > 0.1)
        }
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
                    if code == 3 && reference.iter().flatten().all(|&value| value == 0.0) {
                        // Blocked light has zero response. The relative error is 0/0.
                        assert!(h[0][..reference.len()].iter().all(|&value| value == 0.0));
                        continue;
                    }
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

/// The augmented MEKF bias columns: the clipped prediction in its bias. Random
/// limits hold about half the magnetometer and coarse Sun readings; every
/// reading keeps 5 % of the limit (0.02 for the coarse Sun) from it, far more
/// than the differencing steps.
#[test]
// Index loops follow the matrix formulas of the other backends.
#[allow(clippy::needless_range_loop)]
fn bias_jacobians_match_richardson_differences() {
    let mut rng = Normal(15);
    let (mut held, mut inside) = (0, 0);
    for code in [1, 3, 4, 5] {
        let mut trial = 0;
        while trial < 40 {
            let mut config = scene(code, &mut rng);
            let mut q = rng.quaternion();
            while !readable(&config, q, false) {
                q = rng.quaternion();
            }
            if code == 1 {
                config.scalars[0][0] = 1e300;
                let (_, u) = direction_prediction(&config, 0, q).unwrap();
                let largest = u.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
                let saturation = (0.3 + 1.2 * rng.uniform()) * largest;
                config.scalars[0][0] = saturation;
                if u.iter()
                    .any(|x| (x.abs() - saturation).abs() < 0.05 * saturation)
                {
                    continue;
                }
            } else if code == 3 {
                config.bias[0][0] = 2.0 * rng.uniform() - 1.0;
                config.scalars[0][0] = 0.5 + 2.0 * rng.uniform();
                let latent = latent_prediction(&config, 0, q).unwrap().1[0] - config.bias[0][0];
                let u = latent.max(0.0) + config.bias[0][0];
                if u.abs() < 0.02 || (u - config.scalars[0][0]).abs() < 0.02 {
                    continue;
                }
            }
            trial += 1;
            // Steps of 1e-3 of the limit at most, against a margin of 5e-2.
            let scale = if code == 4 || code == 5 {
                1.0
            } else {
                0.1 * config.scalars[0][0]
            };
            let (width, expected) = direction_prediction(&config, 0, q).unwrap();
            let (columns, analytic) = direction_bias_jacobian(&config, 0, &expected).unwrap();
            assert_eq!(columns, width);
            for j in 0..width {
                let column = richardson(|step| {
                    let mut moved = config.clone();
                    moved.bias[0][j] += scale * step;
                    direction_prediction(&moved, 0, q).unwrap().1[..width].to_vec()
                });
                for (row, value) in column.iter().enumerate() {
                    let exact = if row == j { analytic[j] } else { 0.0 };
                    let error = (value / scale - exact).abs();
                    assert!(error < TOLERANCE, "code {code}: error {error:e}");
                }
            }
            held += analytic[..width].iter().filter(|x| **x == 0.0).count();
            inside += analytic[..width].iter().filter(|x| **x == 1.0).count();
        }
    }
    assert!(held > 0 && inside > held);
}

/// Exactly at the limit the reading is held: zero, like the attitude row.
#[test]
fn bias_column_at_the_limit_is_zero() {
    let mut rng = Normal(16);
    let mut config = scene(1, &mut rng);
    let q = rng.quaternion();
    config.scalars[0][0] = 1e300;
    let (_, field) = direction_prediction(&config, 0, q).unwrap();
    let axis = (0..3)
        .max_by(|a, b| field[*a].abs().total_cmp(&field[*b].abs()))
        .unwrap();
    config.scalars[0][0] = field[axis].abs();
    let (_, at) = direction_prediction(&config, 0, q).unwrap();
    assert_eq!(
        direction_bias_jacobian(&config, 0, &at).unwrap().1[axis],
        0.0
    );
    let (_, h) = direction_attitude_jacobian(&config, 0, q, &at, true, false).unwrap();
    assert!(h[axis].iter().all(|x| *x == 0.0));
    config.scalars[0][0] *= 1.0 + 1e-9;
    let (_, inside) = direction_prediction(&config, 0, q).unwrap();
    assert_eq!(
        direction_bias_jacobian(&config, 0, &inside).unwrap().1[axis],
        1.0
    );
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

/// MEKF and augmented MEKF: `H = -d residual / d e` in the left error.
#[test]
fn mekf_tracker_jacobian_matches_richardson_differences() {
    let mut rng = Normal(17);
    for trial in 0..40 {
        let q = rng.quaternion();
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
        let mut measured = qmul(rotvec_to_quat(error), qmul(mount, q));
        if trial % 2 == 1 {
            measured = measured.map(|x| -x);
        }
        let residual = mekf::tracker_residual(q, measured, mount);
        let h = mekf::tracker_jacobian(residual, mount);
        let reference = numerical(
            &|x| {
                mekf::tracker_residual(x, measured, mount)
                    .iter()
                    .map(|v| -v)
                    .collect()
            },
            q,
            false,
        );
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
