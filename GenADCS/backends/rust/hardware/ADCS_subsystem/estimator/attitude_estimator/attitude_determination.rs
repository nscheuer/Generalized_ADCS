//! Non-recursive attitude determination: QUEST and TRIAD.

use super::attitude_mekf::SensorConfig;
use super::base::AttitudeEstimator;

const QUEST_ITERATIONS: usize = 30;
const DEGENERATE: f64 = 1e-12;
const MAX_PAIRS: usize = 8;
const SUN_FACING_FRACTION: f64 = 0.5;

fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn norm3(a: [f64; 3]) -> f64 {
    dot3(a, a).sqrt()
}

fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn norm4(q: [f64; 4]) -> [f64; 4] {
    let n = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    if n == 0.0 {
        [1.0, 0.0, 0.0, 0.0]
    } else {
        [q[0] / n, q[1] / n, q[2] / n, q[3] / n]
    }
}

fn mul4(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
    [
        a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
        a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
        a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
        a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
    ]
}

fn conj4(q: [f64; 4]) -> [f64; 4] {
    [q[0], -q[1], -q[2], -q[3]]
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

fn mat3_mul_vec(a: [[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [
        a[0][0] * v[0] + a[0][1] * v[1] + a[0][2] * v[2],
        a[1][0] * v[0] + a[1][1] * v[1] + a[1][2] * v[2],
        a[2][0] * v[0] + a[2][1] * v[1] + a[2][2] * v[2],
    ]
}

fn mat3_mul(a: [[f64; 3]; 3], b: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut out = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            out[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j];
        }
    }
    out
}

fn det3(s: [[f64; 3]; 3]) -> f64 {
    s[0][0] * (s[1][1] * s[2][2] - s[1][2] * s[2][1])
        - s[0][1] * (s[1][0] * s[2][2] - s[1][2] * s[2][0])
        + s[0][2] * (s[1][0] * s[2][1] - s[1][1] * s[2][0])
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
    let mut s = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            s[i][j] = b_mat[i][j] + b_mat[j][i];
        }
    }
    let sigma = b_mat[0][0] + b_mat[1][1] + b_mat[2][2];
    let kappa = (s[0][0] * s[1][1] - s[0][1] * s[0][1])
        + (s[0][0] * s[2][2] - s[0][2] * s[0][2])
        + (s[1][1] * s[2][2] - s[1][2] * s[1][2]);
    let delta = det3(s);
    let a = sigma * sigma - kappa;
    let b = sigma * sigma + dot3(z, z);
    let sz = mat3_mul_vec(s, z);
    let s2z = mat3_mul_vec(s, sz);
    let c = delta + dot3(z, sz);
    let d = dot3(z, s2z);

    let mut lam = total;
    for _ in 0..QUEST_ITERATIONS {
        let f = lam.powi(4) - (a + b) * lam.powi(2) - c * lam + (a * b + c * sigma - d);
        let df = 4.0 * lam.powi(3) - 2.0 * (a + b) * lam - c;
        if df == 0.0 {
            break;
        }
        let step = f / df;
        lam -= step;
        if step.abs() <= 1e-14 * lam.abs().max(1.0) {
            break;
        }
    }
    let alpha = lam * lam - sigma * sigma + kappa;
    let gamma = (lam + sigma) * alpha - delta;
    let s2 = mat3_mul(s, s);
    let mut m_x = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            let ident = if i == j { alpha } else { 0.0 };
            m_x[i][j] = ident + (lam - sigma) * s[i][j] + s2[i][j];
        }
    }
    let x = mat3_mul_vec(m_x, z);
    let norm = gamma.hypot(norm3(x));
    if norm == 0.0 {
        return Err("quest found no attitude; observations are degenerate");
    }
    let q_vec = [x[0] / norm, x[1] / norm, x[2] / norm];
    let q_s = gamma / norm;
    let qv2 = dot3(q_vec, q_vec);
    let skew = [
        [0.0, -q_vec[2], q_vec[1]],
        [q_vec[2], 0.0, -q_vec[0]],
        [-q_vec[1], q_vec[0], 0.0],
    ];
    let mut matrix = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            let ident = if i == j { q_s * q_s - qv2 } else { 0.0 };
            matrix[i][j] = ident + 2.0 * q_vec[i] * q_vec[j] - 2.0 * q_s * skew[i][j];
        }
    }
    Ok(dcm_to_quaternion(matrix))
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
    if bn < DEGENERATE || rn < DEGENERATE {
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

pub fn step_determination(
    use_quest: bool,
    q: &mut [f64; 4],
    w: &mut [f64; 3],
    readings: &[f64],
    config: &SensorConfig,
    mag_ref: [f64; 3],
    sun_ref: [f64; 3],
    earth_ref: [f64; 3],
) {
    let mut bodies = [[0.0; 3]; MAX_PAIRS];
    let mut refs_out = [[0.0; 3]; MAX_PAIRS];
    let mut n = 0usize;

    for i in 0..config.code.len() {
        if !config.enabled[i] {
            continue;
        }
        let kind_i = config.code[i];
        let back = conj4(norm4(mul4(config.misalignment[i], config.orientation[i])));
        let off = config.offsets[i];
        if kind_i == 0 {
            if off + 3 <= readings.len() {
                let val = [readings[off], readings[off + 1], readings[off + 2]];
                if val.iter().all(|x| x.is_finite()) {
                    let b = config.bias[i];
                    *w = rotate_vector(back, [val[0] - b[0], val[1] - b[1], val[2] - b[2]]);
                }
            }
            continue;
        }
        if n >= MAX_PAIRS {
            continue;
        }
        if kind_i == 1 {
            if off + 3 > readings.len() {
                continue;
            }
            let b = config.bias[i];
            let val = [
                readings[off] - b[0],
                readings[off + 1] - b[1],
                readings[off + 2] - b[2],
            ];
            if !val.iter().all(|x| x.is_finite()) {
                continue;
            }
            let vn = norm3(val);
            if vn <= 0.0 || dot3(mag_ref, mag_ref) <= 0.0 {
                continue;
            }
            bodies[n] = rotate_vector(back, [val[0] / vn, val[1] / vn, val[2] / vn]);
            refs_out[n] = mag_ref;
            n += 1;
        } else if kind_i == 3 {
            if off >= readings.len() {
                continue;
            }
            let val = readings[off] - config.bias[i][0];
            let sensitivity = config.scalars[i][1];
            if !val.is_finite() || val <= SUN_FACING_FRACTION * sensitivity || sensitivity <= 0.0 {
                continue;
            }
            if dot3(sun_ref, sun_ref) <= 0.0 {
                continue;
            }
            bodies[n] = rotate_vector(back, config.normal[i]);
            refs_out[n] = sun_ref;
            n += 1;
        } else if kind_i == 4 || kind_i == 5 {
            if off + 2 > readings.len() {
                continue;
            }
            let v0 = readings[off];
            let v1 = readings[off + 1];
            if !v0.is_finite() || !v1.is_finite() {
                continue;
            }
            let sf = [
                (v0 - config.bias[i][0]).tan(),
                (v1 - config.bias[i][1]).tan(),
                1.0,
            ];
            if !sf.iter().all(|x| x.is_finite()) {
                continue;
            }
            let reference = if kind_i == 4 { sun_ref } else { earth_ref };
            if dot3(reference, reference) <= 0.0 {
                continue;
            }
            bodies[n] = rotate_vector(back, sf);
            refs_out[n] = reference;
            n += 1;
        }
    }

    if n < 2 {
        return;
    }
    if use_quest {
        let weights = [1.0; MAX_PAIRS];
        if let Ok(q_new) = quest(&bodies[..n], &refs_out[..n], &weights[..n]) {
            if q_new.iter().all(|x| x.is_finite()) {
                *q = q_new;
            }
        }
        return;
    }
    for a in 0..(n - 1) {
        for b in (a + 1)..n {
            let bc = cross3(bodies[a], bodies[b]);
            let rc = cross3(refs_out[a], refs_out[b]);
            if dot3(bc, bc) < 1e-16 || dot3(rc, rc) < 1e-16 {
                continue;
            }
            if let Ok(mat) = triad(bodies[a], bodies[b], refs_out[a], refs_out[b]) {
                let q_new = dcm_to_quaternion(mat);
                if q_new.iter().all(|x| x.is_finite()) {
                    *q = q_new;
                }
                return;
            }
        }
    }
}
