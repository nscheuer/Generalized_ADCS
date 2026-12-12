//! Non-recursive attitude determination: QUEST and TRIAD.

use super::attitude_mekf::SensorConfig;
use super::base::AttitudeEstimator;

const DEGENERATE: f64 = 1e-12;
const MAX_PAIRS: usize = 8;
const SUN_FACING_FRACTION: f64 = 0.5;
// Tikhonov floor for the two small linear solves below (Sun-direction fit and
// Wahba covariance), so a rank-deficient stack still yields a deterministic
// minimum-norm answer instead of failing.
const SOLVE_EPSILON: f64 = 1e-10;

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

fn mat3_mul(a: [[f64; 3]; 3], b: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut out = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            out[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j];
        }
    }
    out
}

/// Solve the 3x3 system ``a x = b`` by cofactors (Cramer's rule); zeros when
/// singular.
fn solve3(a: [[f64; 3]; 3], b: [f64; 3]) -> [f64; 3] {
    let det = a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1])
        - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
        + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0]);
    if det == 0.0 {
        return [0.0; 3];
    }
    [
        ((a[1][1] * a[2][2] - a[1][2] * a[2][1]) * b[0]
            + (a[0][2] * a[2][1] - a[0][1] * a[2][2]) * b[1]
            + (a[0][1] * a[1][2] - a[0][2] * a[1][1]) * b[2])
            / det,
        ((a[1][2] * a[2][0] - a[1][0] * a[2][2]) * b[0]
            + (a[0][0] * a[2][2] - a[0][2] * a[2][0]) * b[1]
            + (a[0][2] * a[1][0] - a[0][0] * a[1][2]) * b[2])
            / det,
        ((a[1][0] * a[2][1] - a[1][1] * a[2][0]) * b[0]
            + (a[0][1] * a[2][0] - a[0][0] * a[2][1]) * b[1]
            + (a[0][0] * a[1][1] - a[0][1] * a[1][0]) * b[2])
            / det,
    ]
}

/// Invert the 3x3 matrix ``a`` by cofactors; zeros when singular.
fn inverse3(a: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let det = a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1])
        - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
        + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0]);
    if det == 0.0 {
        return [[0.0; 3]; 3];
    }
    [
        [
            (a[1][1] * a[2][2] - a[1][2] * a[2][1]) / det,
            (a[0][2] * a[2][1] - a[0][1] * a[2][2]) / det,
            (a[0][1] * a[1][2] - a[0][2] * a[1][1]) / det,
        ],
        [
            (a[1][2] * a[2][0] - a[1][0] * a[2][2]) / det,
            (a[0][0] * a[2][2] - a[0][2] * a[2][0]) / det,
            (a[0][2] * a[1][0] - a[0][0] * a[1][2]) / det,
        ],
        [
            (a[1][0] * a[2][1] - a[1][1] * a[2][0]) / det,
            (a[0][1] * a[2][0] - a[0][0] * a[2][1]) / det,
            (a[0][0] * a[1][1] - a[0][1] * a[1][0]) / det,
        ],
    ]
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
    // The references must span at least a plane; a common direction leaves
    // the roll about it unobservable.
    let mut span: f64 = 0.0;
    for i in 0..bodies.len() {
        let rn = norm3(references[i]);
        let r_i = [
            references[i][0] / rn,
            references[i][1] / rn,
            references[i][2] / rn,
        ];
        for j in i + 1..bodies.len() {
            let rj = norm3(references[j]);
            let r_j = [
                references[j][0] / rj,
                references[j][1] / rj,
                references[j][2] / rj,
            ];
            let cr = cross3(r_i, r_j);
            span = span.max(norm3(cr));
        }
    }
    if span < DEGENERATE {
        return Err("quest found no attitude; observations are degenerate");
    }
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
    covariance: &mut super::base::Mat6,
    readings: &[f64],
    config: &SensorConfig,
    mag_ref: [f64; 3],
    sun_ref: [f64; 3],
    earth_ref: [f64; 3],
    weights: &[f64],
) {
    let mut bodies = [[0.0; 3]; MAX_PAIRS];
    let mut refs_out = [[0.0; 3]; MAX_PAIRS];
    let mut pair_weights = [0.0f64; MAX_PAIRS];
    let mut css_normals = [[0.0; 3]; MAX_PAIRS];
    let mut css_cosines = [0.0f64; MAX_PAIRS];
    let mut n_css = 0usize;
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
        if kind_i == 1 {
            if n >= MAX_PAIRS {
                continue;
            }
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
            pair_weights[n] = weights[n];
            n += 1;
        } else if kind_i == 3 {
            if n_css >= MAX_PAIRS {
                continue;
            }
            if off >= readings.len() {
                continue;
            }
            let val = readings[off] - config.bias[i][0];
            let sensitivity = config.scalars[i][1];
            if !val.is_finite() || sensitivity <= 0.0 {
                continue;
            }
            let panel = rotate_vector(back, config.normal[i]);
            let panel_norm = norm3(panel);
            if panel_norm <= 0.0 {
                continue;
            }
            let cosine = val / (sensitivity * panel_norm);
            if cosine <= SUN_FACING_FRACTION {
                continue;
            }
            css_normals[n_css] = [
                panel[0] / panel_norm,
                panel[1] / panel_norm,
                panel[2] / panel_norm,
            ];
            css_cosines[n_css] = cosine.min(1.0);
            n_css += 1;
        } else if kind_i == 4 || kind_i == 5 {
            if n >= MAX_PAIRS {
                continue;
            }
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
            pair_weights[n] = weights[n];
            n += 1;
        }
    }
    if n_css > 0 && n < MAX_PAIRS && dot3(sun_ref, sun_ref) > 0.0 {
        // Fuse all lit coarse Sun panels into one body-frame Sun direction by
        // least squares, so panels away from the boresight no longer
        // masquerade as boresight pointing.
        let mut gram = [[0.0; 3]; 3];
        for i in 0..3 {
            gram[i][i] = SOLVE_EPSILON;
        }
        let mut rhs = [0.0; 3];
        for k in 0..n_css {
            let p = css_normals[k];
            for r in 0..3 {
                for c in 0..3 {
                    gram[r][c] += p[r] * p[c];
                }
                rhs[r] += css_cosines[k] * p[r];
            }
        }
        let sun_body = solve3(gram, rhs);
        let norm = norm3(sun_body);
        if norm > 0.0 {
            bodies[n] = [sun_body[0] / norm, sun_body[1] / norm, sun_body[2] / norm];
            refs_out[n] = sun_ref;
            pair_weights[n] = weights[n];
            n += 1;
        }
    }
    if n < 2 {
        return;
    }
    if use_quest {
        if let Ok(q_new) = quest(&bodies[..n], &refs_out[..n], &pair_weights[..n]) {
            if q_new.iter().all(|x| x.is_finite()) {
                *q = q_new;
            }
        }
    } else {
        // TRIAD: the most precise pair (largest weight, earliest on ties) is
        // the primary; the first remaining pair that spans a frame in both
        // coordinate systems completes it.
        let mut primary = 0usize;
        for i in 1..n {
            if pair_weights[i] > pair_weights[primary] {
                primary = i;
            }
        }
        for b in 0..n {
            if b == primary {
                continue;
            }
            let bc = cross3(bodies[primary], bodies[b]);
            let rc = cross3(refs_out[primary], refs_out[b]);
            if dot3(bc, bc) < 1e-16 || dot3(rc, rc) < 1e-16 {
                continue;
            }
            if let Ok(mat) = triad(bodies[primary], bodies[b], refs_out[primary], refs_out[b]) {
                let q_new = dcm_to_quaternion(mat);
                if q_new.iter().all(|x| x.is_finite()) {
                    *q = q_new;
                }
                break;
            }
        }
    }
    // Weighted least-squares (Wahba) attitude covariance from the collected
    // pairs; the rate block keeps its previous (zero) value.
    let mut information = [[0.0; 3]; 3];
    for i in 0..3 {
        information[i][i] = SOLVE_EPSILON;
    }
    for k in 0..n {
        let rn = norm3(refs_out[k]);
        let r = [refs_out[k][0] / rn, refs_out[k][1] / rn, refs_out[k][2] / rn];
        let wt = pair_weights[k];
        for a in 0..3 {
            for b in 0..3 {
                let ident = if a == b { 1.0 } else { 0.0 };
                information[a][b] += wt * (ident - r[a] * r[b]);
            }
        }
    }
    let p_att = inverse3(information);
    if p_att.iter().flatten().all(|x| x.is_finite()) {
        for a in 0..3 {
            for b in 0..3 {
                covariance[a][b] = p_att[a][b];
            }
        }
    }
}
