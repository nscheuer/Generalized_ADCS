//! Non-recursive attitude determination: QUEST and TRIAD.

use super::attitude_mekf::SensorConfig;
use super::base::AttitudeEstimator;
use math_native::{qconj as conj4, qmul as mul4, qnormalize_or_identity as norm4};
use math_native::{cross3, dot3, matmul3 as mat3_mul, transpose3};

use crate::runtime_codes::{
    SENSOR_COARSE_SUN_SENSOR, SENSOR_FINE_EARTH_SENSOR, SENSOR_FINE_SUN_SENSOR, SENSOR_GYROSCOPE,
    SENSOR_MAGNETOMETER,
};

// Two directions count as parallel when the sine of the angle between them is
// below this, in either frame: the rotation about a common direction is then
// unobservable, and closer to it the eigenvector solve loses accuracy. The
// sensor noise enters through the covariance (sigma / sin(angle)).
const PARALLEL_SINE: f64 = 1e-3;
// Smallest angular standard deviation of one direction, in rad, so a
// noise-free sensor keeps a finite weight.
const SIGMA_FLOOR: f64 = 1e-6;
// A coarse Sun sensor counts as lit when its reading minus bias exceeds this
// many noise standard deviations (any positive signal when the noise is zero).
const CSS_LIT_SIGMAS: f64 = 3.0;
// Relative ridge on the coarse Sun least squares (minimum-norm Sun component
// along axes no lit normal sees).
const CSS_RIDGE: f64 = 1e-8;
// The fused Sun direction counts only when the lit sensors see at least this
// much of the unit Sun vector (beyond noise).
const CSS_MIN_SEEN: f64 = std::f64::consts::FRAC_1_SQRT_2;

fn norm3(a: [f64; 3]) -> f64 {
    dot3(a, a).sqrt()
}

fn rotate_vector(q: [f64; 4], v: [f64; 3]) -> [f64; 3] {
    let q = norm4(q);
    let qv = [q[1], q[2], q[3]];
    let t = cross3(qv, v).map(|x| 2.0 * x);
    let c = cross3(qv, t);
    [
        v[0] + q[0] * t[0] + c[0],
        v[1] + q[0] * t[1] + c[1],
        v[2] + q[0] * t[2] + c[2],
    ]
}

fn dcm_to_quaternion(m: [[f64; 3]; 3]) -> [f64; 4] {
    let trace = m[0][0] + m[1][1] + m[2][2];
    let q = if trace > 0.0 {
        let s = 2.0 * (trace + 1.0).sqrt();
        [
            0.25 * s,
            (m[2][1] - m[1][2]) / s,
            (m[0][2] - m[2][0]) / s,
            (m[1][0] - m[0][1]) / s,
        ]
    } else if m[0][0] > m[1][1] && m[0][0] > m[2][2] {
        let s = 2.0 * (1.0 + m[0][0] - m[1][1] - m[2][2]).sqrt();
        [
            (m[2][1] - m[1][2]) / s,
            0.25 * s,
            (m[0][1] + m[1][0]) / s,
            (m[0][2] + m[2][0]) / s,
        ]
    } else if m[1][1] > m[2][2] {
        let s = 2.0 * (1.0 + m[1][1] - m[0][0] - m[2][2]).sqrt();
        [
            (m[0][2] - m[2][0]) / s,
            (m[0][1] + m[1][0]) / s,
            0.25 * s,
            (m[1][2] + m[2][1]) / s,
        ]
    } else {
        let s = 2.0 * (1.0 + m[2][2] - m[0][0] - m[1][1]).sqrt();
        [
            (m[1][0] - m[0][1]) / s,
            (m[0][2] + m[2][0]) / s,
            (m[1][2] + m[2][1]) / s,
            0.25 * s,
        ]
    };
    norm4(q)
}

/// Inverse of a 3x3 matrix by its adjugate (the expression all backends use),
/// or ``None`` when it is singular.
fn inverse3(m: [[f64; 3]; 3]) -> Option<[[f64; 3]; 3]> {
    let adj = [
        [
            m[1][1] * m[2][2] - m[1][2] * m[2][1],
            m[0][2] * m[2][1] - m[0][1] * m[2][2],
            m[0][1] * m[1][2] - m[0][2] * m[1][1],
        ],
        [
            m[1][2] * m[2][0] - m[1][0] * m[2][2],
            m[0][0] * m[2][2] - m[0][2] * m[2][0],
            m[0][2] * m[1][0] - m[0][0] * m[1][2],
        ],
        [
            m[1][0] * m[2][1] - m[1][1] * m[2][0],
            m[0][1] * m[2][0] - m[0][0] * m[2][1],
            m[0][0] * m[1][1] - m[0][1] * m[1][0],
        ],
    ];
    let det = m[0][0] * adj[0][0] + m[0][1] * adj[1][0] + m[0][2] * adj[2][0];
    if !det.is_finite() || det == 0.0 {
        return None;
    }
    Some(adj.map(|row| row.map(|x| x / det)))
}

fn mat3_vec(a: [[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [dot3(a[0], v), dot3(a[1], v), dot3(a[2], v)]
}

fn trace3(a: [[f64; 3]; 3]) -> f64 {
    a[0][0] + a[1][1] + a[2][2]
}

/// Sine of the angle between two directions.
fn sine(a: [f64; 3], b: [f64; 3]) -> f64 {
    let c = cross3(a, b);
    (dot3(c, c) / (dot3(a, a) * dot3(b, b))).sqrt()
}

/// Whether two pairs fix a frame: non-parallel in both frames.
fn spans(b1: [f64; 3], b2: [f64; 3], r1: [f64; 3], r2: [f64; 3]) -> bool {
    sine(b1, b2) >= PARALLEL_SINE && sine(r1, r2) >= PARALLEL_SINE
}

/// Weight of sensor ``i`` (1.0 when ``weights`` does not cover it).
fn sensor_weight(weights: &[f64], i: usize) -> f64 {
    weights.get(i).copied().unwrap_or(1.0)
}

/// Per-axis angular standard deviation of the direction of ``v``:
/// ``sqrt(0.5 tr(T C T)) / |v|`` with ``T = I - u u^T``.
fn angular_sigma(v: [f64; 3], c: [[f64; 3]; 3]) -> f64 {
    let length2 = dot3(v, v);
    let len = length2.sqrt();
    let u = [v[0] / len, v[1] / len, v[2] / len];
    let t: [[f64; 3]; 3] = std::array::from_fn(|i| {
        std::array::from_fn(|j| (if i == j { 1.0 } else { 0.0 }) - u[i] * u[j])
    });
    let variance = 0.5 * trace3(mat3_mul(mat3_mul(t, c), t)) / length2;
    variance.max(0.0).sqrt()
}

/// One row of the coarse Sun least squares.
#[derive(Clone, Copy)]
struct CssRow {
    axis: [f64; 3],
    cosine: f64,
    info: f64,
    gate: f64,
    used: bool,
    bound: f64,
}

struct SunFit {
    sun: [f64; 3],
    unit: [f64; 3],
    sigma: f64,
    noise: [[f64; 3]; 3],
}

/// Ridge least-squares Sun direction over the used rows.
fn css_solve(rows: &[CssRow]) -> Option<SunFit> {
    let mut information = [[0.0; 3]; 3];
    let mut right = [0.0; 3];
    let mut gate: f64 = 0.0;
    for row in rows.iter().filter(|r| r.used) {
        for r in 0..3 {
            for c in 0..3 {
                information[r][c] += row.info * row.axis[r] * row.axis[c];
            }
            right[r] += row.info * row.cosine * row.axis[r];
        }
        gate = gate.max(row.gate);
    }
    let ridge = CSS_RIDGE * trace3(information);
    let mut regularized = information;
    for (k, row) in regularized.iter_mut().enumerate() {
        row[k] += ridge;
    }
    if !ridge.is_finite() || ridge <= 0.0 {
        return None;
    }
    let matrix = nalgebra::Matrix3::from_fn(|i, j| regularized[i][j]);
    let factor = matrix.cholesky()?;
    let sun: [f64; 3] = factor.solve(&nalgebra::Vector3::from(right)).into();
    let length = norm3(sun);
    if !length.is_finite() || length <= 0.0 {
        return None;
    }
    // Propagate each independent face through the same factorization.
    let mut noise = nalgebra::Matrix3::zeros();
    for row in rows.iter().filter(|r| r.used) {
        let response = factor.solve(&(nalgebra::Vector3::from(row.axis) * row.info.sqrt()));
        noise += response * response.transpose();
    }
    let noise_covariance = std::array::from_fn(|r| std::array::from_fn(|c| noise[(r, c)]));
    let unit = [sun[0] / length, sun[1] / length, sun[2] / length];
    let length_sigma = dot3(unit, mat3_vec(noise_covariance, unit)).max(0.0).sqrt();
    let shortfall = (1.0 - length - CSS_LIT_SIGMAS * length_sigma).max(0.0);
    if 1.0 - shortfall < CSS_MIN_SEEN {
        // Most of the Sun vector is unseen: no usable direction.
        return None;
    }
    let unseen = gate * gate + shortfall * (2.0 - shortfall);
    let unseen_axes = factor.solve(&(nalgebra::Matrix3::identity() * ridge));
    let covariance: [[f64; 3]; 3] = std::array::from_fn(|r| {
        std::array::from_fn(|c| noise_covariance[r][c] + unseen * unseen_axes[(r, c)])
    });
    Some(SunFit {
        sun,
        unit,
        sigma: angular_sigma(sun, covariance).max(SIGMA_FLOOR),
        noise: noise_covariance,
    })
}

/// A rail bounds the direction without adding an equality weight. Use a
/// missing sign only if unambiguous. Propagate the clean fit through it.
fn css_check_bounds(
    rows: &[CssRow],
    sun: [f64; 3],
    unit: [f64; 3],
    sigma: f64,
    noise: [[f64; 3]; 3],
) -> Option<([f64; 3], f64)> {
    let first = rows.iter().find(|row| row.used)?.axis;
    let mut perpendicular = [0.0; 3];
    let mut span = 0.0;
    for row in rows.iter().filter(|row| row.used) {
        let cross = cross3(first, row.axis);
        let length = norm3(cross);
        if length > span {
            span = length;
            perpendicular = cross.map(|x| x / length);
        }
    }
    let allowed = |candidate, margin: f64| {
        rows.iter()
            .all(|row| row.bound <= 0.0 || dot3(row.axis, candidate) - row.bound >= -margin)
    };
    let planar = span >= PARALLEL_SINE
        && rows
            .iter()
            .all(|row| !row.used || dot3(row.axis, perpendicular).abs() <= PARALLEL_SINE);
    if planar {
        let height = dot3(sun, perpendicular);
        let in_plane = std::array::from_fn(|i| sun[i] - height * perpendicular[i]);
        let missing2 = 1.0 - dot3(in_plane, in_plane);
        // Enclose the clean three-sigma ellipse in a disk. At the rim
        // the two signs meet and the sphere derivative is singular.
        let planar_trace =
            (trace3(noise) - dot3(perpendicular, mat3_vec(noise, perpendicular))).max(0.0);
        let radius = CSS_LIT_SIGMAS * planar_trace.sqrt();
        let outer = norm3(in_plane) + radius;
        if outer >= 1.0 || missing2 <= CSS_LIT_SIGMAS * CSS_RIDGE {
            return None;
        }
        let h = missing2.sqrt();
        let offset = perpendicular.map(|x| x * h);
        let plus = std::array::from_fn(|i| in_plane[i] + offset[i]);
        let minus = std::array::from_fn(|i| in_plane[i] - offset[i]);
        // The largest change of height is at the outer edge. The
        // resulting displacement bounds the change along any unit axis.
        let margin = radius.hypot(h - (1.0 - outer * outer).sqrt());
        let direction = if allowed(plus, 0.0) && !allowed(minus, margin) {
            plus
        } else if allowed(minus, 0.0) && !allowed(plus, margin) {
            minus
        } else {
            return None;
        };
        // For height h above the clean plane, dh = -p.dp/h.
        let trace = planar_trace + dot3(in_plane, mat3_vec(noise, in_plane)) / missing2;
        let angular = (0.5 * trace.max(0.0)).sqrt().max(SIGMA_FLOOR);
        return Some((direction, angular));
    } else if span < PARALLEL_SINE && dot3(sun, sun) < 1.0 - CSS_LIT_SIGMAS * CSS_RIDGE {
        return None;
    }
    allowed(unit, 0.0).then_some((unit, sigma))
}

/// One body-frame Sun direction from all lit coarse Sun sensors; see the
/// Python ``coarse_sun_direction`` for the model. Sensors whose normal points
/// away from the first solution are dropped and the least squares solved once
/// more. Returns the unit direction and its angular sigma.
fn coarse_sun_direction(
    readings: &[f64],
    config: &SensorConfig,
    weights: &[f64],
) -> Option<([f64; 3], f64)> {
    let mut rows: Vec<CssRow> = Vec::new();
    let mut clipped = false;
    for i in 0..config.code.len() {
        if !config.enabled[i] || config.code[i] != SENSOR_COARSE_SUN_SENSOR {
            continue;
        }
        let off = config.offsets[i];
        if off >= readings.len() {
            continue;
        }
        let value = readings[off];
        let sensitivity = config.scalars[i][1];
        let noise = config.scalars[i][2];
        if !value.is_finite() || sensitivity <= 0.0 {
            continue;
        }
        let back = conj4(norm4(mul4(config.misalignment[i], config.orientation[i])));
        let panel = rotate_vector(back, config.normal[i]);
        let panel_norm = norm3(panel);
        if panel_norm <= 0.0 {
            continue;
        }
        let signal = value - config.bias[i][0];
        if !(signal > CSS_LIT_SIGMAS * noise) {
            continue;
        }
        let scale = sensitivity * panel_norm;
        let sigma = (noise / scale).max(SIGMA_FLOOR);
        let ceiling = config.scalars[i][0];
        let at_limit = ceiling > 0.0 && value >= ceiling;
        clipped |= at_limit;
        rows.push(CssRow {
            axis: [panel[0] / panel_norm, panel[1] / panel_norm, panel[2] / panel_norm],
            cosine: (signal / scale).min(1.0),
            info: sensor_weight(weights, i) / (sigma * sigma),
            gate: CSS_LIT_SIGMAS * noise / scale,
            used: !at_limit,
            bound: if at_limit {
                (ceiling - config.bias[i][0] - CSS_LIT_SIGMAS * noise) / scale
            } else {
                0.0
            },
        });
    }
    if rows.is_empty() {
        return None;
    }
    let initial = css_solve(&rows)?;
    let sun = initial.sun;
    let mut dropped = false;
    for row in rows.iter_mut() {
        if row.used && dot3(row.axis, sun) <= 0.0 {
            row.used = false;
            dropped = true;
        }
    }
    let SunFit {
        sun,
        unit,
        sigma,
        noise,
    } = if dropped { css_solve(&rows)? } else { initial };
    if clipped {
        return css_check_bounds(&rows, sun, unit, sigma, noise);
    }
    Some((unit, sigma))
}

/// Body direction, reference direction and angular sigma of one observation.
#[derive(Clone, Copy)]
struct Observation {
    body: [f64; 3],
    reference: [f64; 3],
    sigma: f64,
}

/// Check clipping in sensor axes before subtracting the calibration bias.
fn determination_gyro(readings: &[f64], config: &SensorConfig) -> Option<usize> {
    (0..config.code.len()).rev().find(|&i| {
        if !config.enabled[i] || config.code[i] != SENSOR_GYROSCOPE {
            return false;
        }
        let off = config.offsets[i];
        let limit = config.scalars[i][0];
        off + 3 <= readings.len()
            && (0..3).all(|k| {
                let raw = readings[off + k];
                (raw - config.bias[i][k]).is_finite() && !(limit > 0.0 && raw.abs() >= limit)
            })
    })
}

/// Body rate from the last enabled gyro with a complete, unsaturated reading.
pub(crate) fn determination_rate(readings: &[f64], config: &SensorConfig) -> Option<[f64; 3]> {
    let i = determination_gyro(readings, config)?;
    let off = config.offsets[i];
    let value = std::array::from_fn(|k| readings[off + k] - config.bias[i][k]);
    let back = conj4(norm4(mul4(config.misalignment[i], config.orientation[i])));
    Some(rotate_vector(back, value))
}

/// Directions and sigmas of one tick, and the body rate of the last enabled
/// gyroscope with a complete, unsaturated reading; see the Python
/// ``determination_observations``.
// Index loops follow the matrix formulas of the other backends.
#[allow(clippy::needless_range_loop)]
fn determination_observations(
    readings: &[f64],
    config: &SensorConfig,
    mag_ref: [f64; 3],
    sun_ref: [f64; 3],
    earth_ref: [f64; 3],
    weights: &[f64],
) -> (Vec<Observation>, Option<[f64; 3]>) {
    let mut out = Vec::with_capacity(config.code.len() + 1);
    let rate = determination_rate(readings, config);
    for i in 0..config.code.len() {
        if !config.enabled[i]
            || !matches!(
                config.code[i],
                SENSOR_MAGNETOMETER | SENSOR_FINE_SUN_SENSOR | SENSOR_FINE_EARTH_SENSOR
            )
        {
            continue;
        }
        let kind_i = config.code[i];
        let back = conj4(norm4(mul4(config.misalignment[i], config.orientation[i])));
        let off = config.offsets[i];
        let b = config.bias[i];
        if kind_i == SENSOR_MAGNETOMETER {
            if off + 3 > readings.len() {
                continue;
            }
            // A clipped axis is no longer parallel to the field; like the
            // gyro, test the raw reading before removing the bias.
            let limit = config.scalars[i][0];
            if limit > 0.0 && readings[off..off + 3].iter().any(|raw| raw.abs() >= limit) {
                continue;
            }
            let v = [
                readings[off] - b[0],
                readings[off + 1] - b[1],
                readings[off + 2] - b[2],
            ];
            if !v.iter().all(|x| x.is_finite()) {
                continue;
            }
            let length = norm3(v);
            let ref_length = norm3(mag_ref);
            if length <= 0.0 || !(ref_length > 0.0) {
                continue;
            }
            let l = config.noise_cholesky[i];
            let noise: [[f64; 3]; 3] = std::array::from_fn(|r| {
                std::array::from_fn(|c| (0..3).map(|k| l[r][k] * l[c][k]).sum::<f64>())
            });
            let sigma = angular_sigma(v, noise).max(SIGMA_FLOOR);
            out.push(Observation {
                body: rotate_vector(back, [v[0] / length, v[1] / length, v[2] / length]),
                reference: [
                    mag_ref[0] / ref_length,
                    mag_ref[1] / ref_length,
                    mag_ref[2] / ref_length,
                ],
                sigma: sigma / sensor_weight(weights, i).sqrt(),
            });
        } else if kind_i == SENSOR_FINE_SUN_SENSOR || kind_i == SENSOR_FINE_EARTH_SENSOR {
            if off + 2 > readings.len() {
                continue;
            }
            let a0 = readings[off] - b[0];
            let a1 = readings[off + 1] - b[1];
            if !a0.is_finite() || !a1.is_finite() {
                continue;
            }
            if a0.abs() >= std::f64::consts::FRAC_PI_2 || a1.abs() >= std::f64::consts::FRAC_PI_2 {
                continue;
            }
            let reference = if kind_i == SENSOR_FINE_SUN_SENSOR {
                sun_ref
            } else {
                earth_ref
            };
            let ref_length = norm3(reference);
            if !(ref_length > 0.0) {
                continue;
            }
            let tangents = [a0.tan(), a1.tan(), 1.0];
            let length = norm3(tangents);
            let d = [tangents[0] / length, tangents[1] / length, tangents[2] / length];
            // d direction / d angles = (I - d d^T) diag(sec^2 a0, sec^2 a1) / |u|
            let sec2 = [1.0 / (a0.cos() * a0.cos()), 1.0 / (a1.cos() * a1.cos())];
            let jacobian: [[f64; 2]; 3] = std::array::from_fn(|r| {
                std::array::from_fn(|c| {
                    ((if r == c { 1.0 } else { 0.0 }) - d[r] * d[c]) * sec2[c] / length
                })
            });
            let l = config.noise_cholesky[i];
            let noise: [[f64; 2]; 2] = std::array::from_fn(|r| {
                std::array::from_fn(|c| (0..2).map(|k| l[r][k] * l[c][k]).sum::<f64>())
            });
            let mut trace = 0.0;
            for r in 0..3 {
                for p in 0..2 {
                    for q in 0..2 {
                        trace += jacobian[r][p] * noise[p][q] * jacobian[r][q];
                    }
                }
            }
            let sigma = (0.5 * trace).max(0.0).sqrt().max(SIGMA_FLOOR);
            out.push(Observation {
                body: rotate_vector(back, d),
                reference: [
                    reference[0] / ref_length,
                    reference[1] / ref_length,
                    reference[2] / ref_length,
                ],
                sigma: sigma / sensor_weight(weights, i).sqrt(),
            });
        }
    }
    let sun_length = norm3(sun_ref);
    if sun_length > 0.0 {
        if let Some((sun, sigma)) = coarse_sun_direction(readings, config, weights) {
            out.push(Observation {
                body: sun,
                reference: [
                    sun_ref[0] / sun_length,
                    sun_ref[1] / sun_length,
                    sun_ref[2] / sun_length,
                ],
                sigma,
            });
        }
    }
    (out, rate)
}

/// ``[sum_i sigma_i^-2 (I - b_i b_i^T)]^-1``: Shuster and Oh's covariance of
/// the optimal (QUEST) attitude, as the body-frame rotation-vector error.
fn wahba_covariance(obs: &[Observation]) -> Option<[[f64; 3]; 3]> {
    let mut information = [[0.0; 3]; 3];
    for o in obs {
        let inv_var = 1.0 / (o.sigma * o.sigma);
        for r in 0..3 {
            for c in 0..3 {
                let ident = if r == c { 1.0 } else { 0.0 };
                information[r][c] += (ident - o.body[r] * o.body[c]) * inv_var;
            }
        }
    }
    let p = inverse3(information)?;
    Some(std::array::from_fn(|r| std::array::from_fn(|c| 0.5 * (p[r][c] + p[c][r]))))
}

/// Shuster and Oh's TRIAD covariance for unit body directions ``b1`` (the
/// primary) and ``b2``.
fn triad_covariance(b1: [f64; 3], b2: [f64; 3], sigma1: f64, sigma2: f64) -> [[f64; 3]; 3] {
    let cr = cross3(b1, b2);
    let s2 = dot3(cr, cr);
    let c = dot3(b1, b2);
    let v1 = sigma1 * sigma1;
    let v2 = sigma2 * sigma2;
    let p: [[f64; 3]; 3] = std::array::from_fn(|r| {
        std::array::from_fn(|k| {
            let ident = if r == k { 1.0 } else { 0.0 };
            v1 * ident
                + ((v2 - v1) * b1[r] * b1[k] + v1 * c * (b1[r] * b2[k] + b2[r] * b1[k])) / s2
        })
    });
    std::array::from_fn(|r| std::array::from_fn(|k| 0.5 * (p[r][k] + p[k][r])))
}

/// Attitude quaternion of the profile matrix ``B = sum w_i b_i r_i^T``, with
/// ``z = sum w_i b_i x r_i`` its antisymmetric part: the unit eigenvector of
/// the largest eigenvalue of Davenport's 4x4 matrix; see [`quest`].
// Index loops follow the matrix formulas of the other backends.
#[allow(clippy::needless_range_loop)]
fn davenport_quaternion(b_mat: [[f64; 3]; 3], z: [f64; 3]) -> Result<[f64; 4], &'static str> {
    let mut s = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            s[i][j] = b_mat[i][j] + b_mat[j][i];
        }
    }
    let sigma = b_mat[0][0] + b_mat[1][1] + b_mat[2][2];
    // Davenport's 4x4 matrix. The attitude is the unit eigenvector of its
    // largest eigenvalue, computed with the Jacobi eigenvalue algorithm, which
    // stays accurate at 180 degrees from the reference and for extreme weight
    // ratios, where the quartic-Newton root with closed-form eigenvector loses
    // precision.
    let mut a = [[0.0; 4]; 4];
    a[0][0] = sigma;
    for i in 1..4 {
        a[0][i] = z[i - 1];
        a[i][0] = z[i - 1];
    }
    for i in 1..4 {
        for j in 1..4 {
            a[i][j] = s[i - 1][j - 1] - if i == j { sigma } else { 0.0 };
        }
    }
    let mut v = [[0.0; 4]; 4];
    for i in 0..4 {
        v[i][i] = 1.0;
    }
    for _ in 0..100 {
        let mut off: f64 = 0.0;
        let mut scale: f64 = 0.0;
        for p in 0..4 {
            for q in 0..4 {
                scale = scale.max(a[p][q].abs());
                if q > p {
                    off = off.max(a[p][q].abs());
                }
            }
        }
        if off <= 1e-15 * scale.max(1.0) {
            break;
        }
        // Largest off-diagonal entry first; the ascending scan makes the
        // choice deterministic under ties.
        let (mut pi, mut pj) = (0usize, 1usize);
        let mut best = a[0][1].abs();
        for p in 0..4 {
            for q in p + 1..4 {
                if a[p][q].abs() > best {
                    best = a[p][q].abs();
                    pi = p;
                    pj = q;
                }
            }
        }
        let theta = if a[pi][pi] == a[pj][pj] {
            if a[pi][pj] > 0.0 {
                std::f64::consts::FRAC_PI_4
            } else {
                -std::f64::consts::FRAC_PI_4
            }
        } else {
            0.5 * (2.0 * a[pi][pj]).atan2(a[pi][pi] - a[pj][pj])
        };
        let c = theta.cos();
        let s_rot = theta.sin();
        let a_ii = a[pi][pi];
        let a_jj = a[pj][pj];
        let a_ij = a[pi][pj];
        let new_ii = c * c * a_ii + s_rot * s_rot * a_jj + 2.0 * c * s_rot * a_ij;
        let new_jj = s_rot * s_rot * a_ii + c * c * a_jj - 2.0 * c * s_rot * a_ij;
        for k in 0..4 {
            if k != pi && k != pj {
                let a_ki = a[k][pi];
                let a_kj = a[k][pj];
                a[pi][k] = c * a_ki + s_rot * a_kj;
                a[k][pi] = a[pi][k];
                a[pj][k] = -s_rot * a_ki + c * a_kj;
                a[k][pj] = a[pj][k];
            }
        }
        a[pi][pi] = new_ii;
        a[pj][pj] = new_jj;
        a[pi][pj] = 0.0;
        a[pj][pi] = 0.0;
        for k in 0..4 {
            let v_ki = v[k][pi];
            let v_kj = v[k][pj];
            v[k][pi] = c * v_ki + s_rot * v_kj;
            v[k][pj] = -s_rot * v_ki + c * v_kj;
        }
    }
    let mut best = 0usize;
    for k in 1..4 {
        if a[k][k] > a[best][best] {
            best = k;
        }
    }
    let vcol = [v[0][best], v[1][best], v[2][best], v[3][best]];
    let norm = (vcol[0] * vcol[0] + vcol[1] * vcol[1] + vcol[2] * vcol[2]
        + vcol[3] * vcol[3])
        .sqrt();
    if norm == 0.0 || !vcol.iter().all(|x| x.is_finite()) {
        return Err("quest found no attitude; observations are degenerate");
    }
    // The Davenport eigenvector is Shuster's attitude quaternion in the
    // (scalar, vector) frame that the DCM conversion conjugates, so return
    // the conjugate to match ``body = dcm(q) @ reference``.
    Ok([
        vcol[0] / norm,
        -vcol[1] / norm,
        -vcol[2] / norm,
        -vcol[3] / norm,
    ])
}

pub fn quest(
    bodies: &[[f64; 3]],
    references: &[[f64; 3]],
    weights: &[f64],
) -> Result<[f64; 4], &'static str> {
    if bodies.len() != references.len() || bodies.len() < 2 {
        return Err("bodies and references must be matching (n, 3) arrays with n >= 2");
    }
    if weights.len() != bodies.len() {
        return Err("weights must have one entry per direction pair");
    }
    let mut b_mat = [[0.0; 3]; 3];
    let mut z = [0.0; 3];
    let mut total = 0.0;
    for i in 0..bodies.len() {
        let bn = norm3(bodies[i]);
        let rn = norm3(references[i]);
        if bn == 0.0 || rn == 0.0 {
            return Err("directions must be nonzero");
        }
        let b = [bodies[i][0] / bn, bodies[i][1] / bn, bodies[i][2] / bn];
        let r = [
            references[i][0] / rn,
            references[i][1] / rn,
            references[i][2] / rn,
        ];
        let w = weights[i];
        for r_i in 0..3 {
            for c_i in 0..3 {
                b_mat[r_i][c_i] += w * b[r_i] * r[c_i];
            }
        }
        let cr = cross3(b, r);
        z[0] += w * cr[0];
        z[1] += w * cr[1];
        z[2] += w * cr[2];
        total += w;
    }
    if total <= 0.0 {
        return Err("quest weights must sum to a positive value");
    }
    // Some pair must span a frame: not parallel in either frame (see
    // PARALLEL_SINE); a common direction leaves the roll about it
    // unobservable.
    let mut any_span = false;
    for i in 0..bodies.len() {
        for j in i + 1..bodies.len() {
            if spans(bodies[i], bodies[j], references[i], references[j]) {
                any_span = true;
            }
        }
    }
    if !any_span {
        return Err("quest found no attitude; observations are degenerate");
    }
    davenport_quaternion(b_mat, z)
}

pub fn triad(
    b1: [f64; 3],
    b2: [f64; 3],
    r1: [f64; 3],
    r2: [f64; 3],
) -> Result<[[f64; 3]; 3], &'static str> {
    let b1n = norm3(b1);
    let r1n = norm3(r1);
    if b1n == 0.0 || r1n == 0.0 {
        return Err("TRIAD directions must be nonzero");
    }
    let b1u = [b1[0] / b1n, b1[1] / b1n, b1[2] / b1n];
    let r1u = [r1[0] / r1n, r1[1] / r1n, r1[2] / r1n];
    let b_cross = cross3(b1u, b2);
    let r_cross = cross3(r1u, r2);
    let bn = norm3(b_cross);
    let rn = norm3(r_cross);
    if bn <= 0.0 || rn <= 0.0 || sine(b1, b2) < PARALLEL_SINE || sine(r1, r2) < PARALLEL_SINE {
        return Err("triad needs two non-parallel directions in each frame");
    }
    let b_second = [b_cross[0] / bn, b_cross[1] / bn, b_cross[2] / bn];
    let r_second = [r_cross[0] / rn, r_cross[1] / rn, r_cross[2] / rn];
    let b_third = cross3(b1u, b_second);
    let r_third = cross3(r1u, r_second);
    let bf = [
        [b1u[0], b_second[0], b_third[0]],
        [b1u[1], b_second[1], b_third[1]],
        [b1u[2], b_second[2], b_third[2]],
    ];
    let rft = [
        [r1u[0], r1u[1], r1u[2]],
        [r_second[0], r_second[1], r_second[2]],
        [r_third[0], r_third[1], r_third[2]],
    ];
    Ok(mat3_mul(bf, rft))
}

#[derive(Clone, Debug, PartialEq)]
pub struct AttitudeQUEST {
    pub base: AttitudeEstimator,
    pub weights: Option<Vec<f64>>,
}

impl AttitudeQUEST {
    pub fn new(weights: Option<Vec<f64>>, record: Vec<String>) -> Result<Self, &'static str> {
        if let Some(ref w) = weights {
            if w.len() < 2 || !w.iter().all(|x| x.is_finite() && *x > 0.0) {
                return Err("weights must be a finite 1-D array of at least 2 positive values");
            }
        }
        let base = AttitudeEstimator::new(
            [1.0, 0.0, 0.0, 0.0],
            [0.0; 3],
            [[0.0; 6]; 6],
            [[0.0; 3]; 3],
            record,
        )?;
        Ok(Self { base, weights })
    }

    pub fn resolve(
        &self,
        bodies: &[[f64; 3]],
        references: &[[f64; 3]],
    ) -> Result<[f64; 4], &'static str> {
        if bodies.len() != references.len() || bodies.len() < 2 {
            return Err("bodies and references must be matching (n, 3) arrays with n >= 2");
        }
        for i in 0..bodies.len() {
            if !bodies[i].iter().all(|x| x.is_finite())
                || !references[i].iter().all(|x| x.is_finite())
            {
                return Err("directions must be finite");
            }
            if norm3(bodies[i]) == 0.0 || norm3(references[i]) == 0.0 {
                return Err("directions must be nonzero");
            }
        }
        let default_w;
        let w: &[f64] = match self.weights {
            Some(ref w) => w.as_slice(),
            None => {
                default_w = vec![1.0; bodies.len()];
                &default_w
            }
        };
        quest(bodies, references, w)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct AttitudeTRIAD {
    pub base: AttitudeEstimator,
}

impl AttitudeTRIAD {
    pub fn new(record: Vec<String>) -> Result<Self, &'static str> {
        let base = AttitudeEstimator::new(
            [1.0, 0.0, 0.0, 0.0],
            [0.0; 3],
            [[0.0; 6]; 6],
            [[0.0; 3]; 3],
            record,
        )?;
        Ok(Self { base })
    }

    pub fn resolve(
        &self,
        b1: [f64; 3],
        b2: [f64; 3],
        r1: [f64; 3],
        r2: [f64; 3],
    ) -> Result<[f64; 4], &'static str> {
        for v in [b1, b2, r1, r2] {
            if !v.iter().all(|x| x.is_finite()) {
                return Err("TRIAD directions must be finite");
            }
            if dot3(v, v) == 0.0 {
                return Err("TRIAD directions must be nonzero");
            }
        }
        Ok(dcm_to_quaternion(triad(b1, b2, r1, r2)?))
    }
}

/// Resolve attitude and its covariance from one tick of sensor readings.
///
/// ``use_quest`` selects QUEST (else TRIAD); ``weights`` holds one weight per
/// sensor of the ADCS subsystem (missing entries count as 1.0). See the
/// Python ``step_determination``: without a solution the attitude is held and
/// the attitude block of ``covariance`` is NaN; the other blocks are untouched.
pub fn step_determination(
    use_quest: bool,
    q: &mut [f64; 4],
    w: &mut [f64; 3],
    covariance: &mut super::base::Mat6,
    readings: &[f64],
    config: &SensorConfig,
    mag_ref: [f64; 3],
    sun_ref: [f64; 3],
    earth_ref: [f64; 3],
    weights: &[f64],
) {
    let (obs, rate) =
        determination_observations(readings, config, mag_ref, sun_ref, earth_ref, weights);
    if let Some(r) = rate {
        *w = r;
    }
    for row in covariance.iter_mut().take(3) {
        for v in row.iter_mut().take(3) {
            *v = f64::NAN;
        }
    }
    let n = obs.len();
    let mut any_span = false;
    for a in 0..n {
        for b in a + 1..n {
            if spans(obs[a].body, obs[b].body, obs[a].reference, obs[b].reference) {
                any_span = true;
            }
        }
    }
    if !any_span {
        return;
    }
    let (q_new, p_att) = if use_quest {
        let Some(p_att) = wahba_covariance(&obs) else {
            return;
        };
        let smallest = obs.iter().map(|o| o.sigma).fold(f64::INFINITY, f64::min);
        let bodies: Vec<[f64; 3]> = obs.iter().map(|o| o.body).collect();
        let refs: Vec<[f64; 3]> = obs.iter().map(|o| o.reference).collect();
        let pair_weights: Vec<f64> = obs
            .iter()
            .map(|o| {
                let ratio = smallest / o.sigma;
                ratio * ratio
            })
            .collect();
        let Ok(q_new) = quest(&bodies, &refs, &pair_weights) else {
            return;
        };
        (q_new, p_att)
    } else {
        // TRIAD: the most precise direction is the primary, and the most
        // precise direction that spans a frame with it is the secondary.
        let mut first = 0usize;
        for k in 1..n {
            if obs[k].sigma < obs[first].sigma {
                first = k;
            }
        }
        let mut second: Option<usize> = None;
        for k in 0..n {
            if k == first
                || !spans(obs[first].body, obs[k].body, obs[first].reference, obs[k].reference)
            {
                continue;
            }
            if second.is_none_or(|s| obs[k].sigma < obs[s].sigma) {
                second = Some(k);
            }
        }
        let Some(second) = second else {
            return;
        };
        let Ok(mat) = triad(
            obs[first].body,
            obs[second].body,
            obs[first].reference,
            obs[second].reference,
        ) else {
            return;
        };
        (
            dcm_to_quaternion(mat),
            triad_covariance(obs[first].body, obs[second].body, obs[first].sigma, obs[second].sigma),
        )
    };
    if !q_new.iter().all(|x| x.is_finite()) || !p_att.iter().flatten().all(|x| x.is_finite()) {
        return;
    }
    *q = q_new;
    for r in 0..3 {
        for c in 0..3 {
            covariance[r][c] = p_att[r][c];
        }
    }
}

/// REQUEST memory: ``[m, n, B (9), F (9), U (9), G (9), N (9), X (9)]``, matrices
/// row-major (``G`` the inertial information, ``N`` the noise of the rate that
/// turns the memory next, ``X`` the cross covariance of the weighted attitude
/// error with the held rate error).
pub const REQUEST_MEMORY_SIZE: usize = 56;
/// A REQUEST attitude counts as resolved when ``tr(I^-1) n <= 1 /
/// REQUEST_MIN_INFORMATION`` for both the body information ``F`` and the
/// inertial information ``G``; see the Python backend.
const REQUEST_MIN_INFORMATION: f64 = 25.0;

fn symmetric3(a: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    std::array::from_fn(|r| std::array::from_fn(|c| 0.5 * (a[r][c] + a[c][r])))
}

/// Rotation matrix ``exp([rotation]x)`` by Rodrigues' formula.
fn body_turn(rotation: [f64; 3]) -> [[f64; 3]; 3] {
    let angle2 = dot3(rotation, rotation);
    let k = [
        [0.0, -rotation[2], rotation[1]],
        [rotation[2], 0.0, -rotation[0]],
        [-rotation[1], rotation[0], 0.0],
    ];
    let kk = mat3_mul(k, k);
    let (first, second) = if angle2 < 1e-16 {
        (1.0, 0.5)
    } else {
        let angle = angle2.sqrt();
        (angle.sin() / angle, (1.0 - angle.cos()) / angle2)
    };
    std::array::from_fn(|r| {
        std::array::from_fn(|c| {
            (if r == c { 1.0 } else { 0.0 }) + first * k[r][c] + second * kk[r][c]
        })
    })
}

/// Body-frame noise covariance of the gyroscope that sets the rate.
fn gyro_noise(readings: &[f64], config: &SensorConfig) -> [[f64; 3]; 3] {
    let Some(i) = determination_gyro(readings, config) else {
        return [[0.0; 3]; 3];
    };
    let back = conj4(norm4(mul4(config.misalignment[i], config.orientation[i])));
    let chol = config.noise_cholesky[i];
    let columns: [[f64; 3]; 3] =
        std::array::from_fn(|k| rotate_vector(back, [chol[0][k], chol[1][k], chol[2][k]]));
    std::array::from_fn(|r| {
        std::array::from_fn(|c| (0..3).map(|k| columns[k][r] * columns[k][c]).sum())
    })
}

/// Normalize the information by total weight (trace two) to test rank
/// independently of the weights. The reciprocal inverse trace bounds the
/// weakest eigenvalue from below.
fn request_inverse(
    info: [[f64; 3]; 3],
    weight: f64,
    count: f64,
) -> Option<[[f64; 3]; 3]> {
    let inverse = inverse3(info.map(|row| row.map(|x| x / weight)))?;
    let scatter = trace3(inverse) * count;
    if (0..3).all(|i| inverse[i][i] > 0.0)
        && scatter * (8.0 * f64::EPSILON) < 1.0
        && scatter * REQUEST_MIN_INFORMATION <= weight
    {
        Some(inverse.map(|row| row.map(|x| x / weight)))
    } else {
        None
    }
}

/// One REQUEST tick: turn the memory, add this tick's directions, solve.
///
/// See the Python ``step_request``: ``memory`` is ``[m, n, B, F, U, G, N, X]`` and is
/// updated in place; without a solution the attitude is held and the attitude
/// block of ``covariance`` is NaN; the other blocks are untouched.
pub fn step_request(
    q: &mut [f64; 4],
    w: &mut [f64; 3],
    covariance: &mut super::base::Mat6,
    memory: &mut [f64; REQUEST_MEMORY_SIZE],
    rho: f64,
    dt: f64,
    readings: &[f64],
    config: &SensorConfig,
    mag_ref: [f64; 3],
    sun_ref: [f64; 3],
    earth_ref: [f64; 3],
    weights: &[f64],
) {
    let (obs, rate) =
        determination_observations(readings, config, mag_ref, sun_ref, earth_ref, weights);
    let load = |start: usize| -> [[f64; 3]; 3] {
        std::array::from_fn(|r| std::array::from_fn(|c| memory[start + 3 * r + c]))
    };
    let mut profile = load(2);
    let mut information = load(11);
    let mut spread = load(20);
    let mut inertial = load(29);
    let mut rate_noise = load(38);
    let mut cross = load(47);
    if memory[0] > 0.0 && dt > 0.0 {
        let turn = body_turn([-w[0] * dt, -w[1] * dt, -w[2] * dt]);
        let back = transpose3(turn);
        profile = mat3_mul(turn, profile);
        information = mat3_mul(mat3_mul(turn, information), back);
        // Weighted error becomes turn * error + gain * gyro_error.
        // The same held sample is correlated with every earlier use of it.
        let gain = mat3_mul(information, turn).map(|row| row.map(|x| x * dt));
        let moved = mat3_mul(turn, cross);
        let added = mat3_mul(gain, rate_noise);
        let mixed = mat3_mul(moved, transpose3(gain));
        let rotated = mat3_mul(mat3_mul(turn, spread), back);
        let noise = mat3_mul(added, transpose3(gain));
        for r in 0..3 {
            for c in 0..3 {
                spread[r][c] = rotated[r][c] + noise[r][c] + mixed[r][c] + mixed[c][r];
                cross[r][c] = moved[r][c] + added[r][c];
            }
        }
    }
    if let Some(r) = rate {
        *w = r;
        rate_noise = gyro_noise(readings, config);
        cross = [[0.0; 3]; 3];
    }
    if !obs.is_empty() {
        let mut added_weight = 0.0;
        let mut added_inertial = [[0.0; 3]; 3];
        let mut added_profile = [[0.0; 3]; 3];
        let mut added_information = [[0.0; 3]; 3];
        for o in &obs {
            let weight = 1.0 / (o.sigma * o.sigma);
            added_weight += weight;
            for r in 0..3 {
                for c in 0..3 {
                    let ident = if r == c { 1.0 } else { 0.0 };
                    added_profile[r][c] += weight * (o.body[r] * o.reference[c]);
                    added_information[r][c] += weight * (ident - o.body[r] * o.body[c]);
                    added_inertial[r][c] += weight * (ident - o.reference[r] * o.reference[c]);
                }
            }
        }
        let faded = rho * memory[0];
        let total = faded + added_weight;
        for r in 0..3 {
            for c in 0..3 {
                profile[r][c] = (faded * profile[r][c] + added_profile[r][c]) / total;
                information[r][c] = rho * information[r][c] + added_information[r][c];
                spread[r][c] = rho * rho * spread[r][c] + added_information[r][c];
                cross[r][c] *= rho;
                inertial[r][c] = rho * inertial[r][c] + added_inertial[r][c];
            }
        }
        memory[0] = total;
        memory[1] = rho * memory[1] + obs.len() as f64;
    }
    information = symmetric3(information);
    spread = symmetric3(spread);
    inertial = symmetric3(inertial);
    for r in 0..3 {
        for c in 0..3 {
            memory[29 + 3 * r + c] = inertial[r][c];
            memory[38 + 3 * r + c] = rate_noise[r][c];
            memory[47 + 3 * r + c] = cross[r][c];
            memory[2 + 3 * r + c] = profile[r][c];
            memory[11 + 3 * r + c] = information[r][c];
            memory[20 + 3 * r + c] = spread[r][c];
        }
    }
    for row in covariance.iter_mut().take(3) {
        for v in row.iter_mut().take(3) {
            *v = f64::NAN;
        }
    }
    if !(memory[0] > 0.0) {
        return;
    }
    // The gyro can turn copies of one direction apart. The inertial
    // information is never turned and must independently pass both tests.
    let Some(inverse) = request_inverse(information, memory[0], memory[1]) else {
        return;
    };
    if request_inverse(inertial, memory[0], memory[1]).is_none() {
        return;
    }
    let p_att = symmetric3(mat3_mul(mat3_mul(inverse, spread), inverse));
    let z = [
        profile[1][2] - profile[2][1],
        profile[2][0] - profile[0][2],
        profile[0][1] - profile[1][0],
    ];
    let Ok(q_new) = davenport_quaternion(profile, z) else {
        return;
    };
    if !q_new.iter().all(|x| x.is_finite()) || !p_att.iter().flatten().all(|x| x.is_finite()) {
        return;
    }
    *q = q_new;
    for r in 0..3 {
        for c in 0..3 {
            covariance[r][c] = p_att[r][c];
        }
    }
}

/// Recursive QUEST (REQUEST, Bar-Itzhack 1996): QUEST on a memory of the
/// directions of earlier ticks, turned with the gyroscope rate and faded by
/// ``rho``; see the Python ``AttitudeREQUEST``. ``weights`` holds one weight
/// per sensor of the ADCS subsystem. ``memory`` is the running state
/// ``[m, n, B, F, U, G, N, X]`` and starts empty.
#[derive(Clone, Debug, PartialEq)]
pub struct AttitudeREQUEST {
    pub base: AttitudeEstimator,
    pub rho: f64,
    pub weights: Option<Vec<f64>>,
    pub memory: [f64; REQUEST_MEMORY_SIZE],
}

impl AttitudeREQUEST {
    pub fn new(
        rho: f64,
        weights: Option<Vec<f64>>,
        record: Vec<String>,
    ) -> Result<Self, &'static str> {
        if !rho.is_finite() || rho <= 0.0 || rho > 1.0 {
            return Err("rho must be in (0, 1]");
        }
        if let Some(ref w) = weights {
            if w.len() < 2 || !w.iter().all(|x| x.is_finite() && *x > 0.0) {
                return Err("weights must be a finite 1-D array of at least 2 positive values");
            }
        }
        let base = AttitudeEstimator::new(
            [1.0, 0.0, 0.0, 0.0],
            [0.0; 3],
            [[0.0; 6]; 6],
            [[0.0; 3]; 3],
            record,
        )?;
        Ok(Self {
            base,
            rho,
            weights,
            memory: [0.0; REQUEST_MEMORY_SIZE],
        })
    }
}
