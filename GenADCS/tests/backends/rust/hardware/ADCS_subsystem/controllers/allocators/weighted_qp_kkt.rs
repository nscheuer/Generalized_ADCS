//! Independent optimality check for the weighted box-constrained allocation
//! `min ||W (M u - tau)||^2`, `|u_i| <= u_max_i`, `M = [A_rw  -[B]x A_mtq]`.
//! Written from the KKT conditions of that problem; it does not call the allocator code under
//! test.

use nalgebra::{DMatrix, DVector, Matrix3, Vector3};

pub fn torque_columns(a_rw: &DMatrix<f64>, a_mtq: &DMatrix<f64>, b: [f64; 3]) -> DMatrix<f64> {
    let n_rw = a_rw.ncols();
    let mut m = DMatrix::zeros(3, n_rw + a_mtq.ncols());
    for j in 0..n_rw {
        for i in 0..3 {
            m[(i, j)] = a_rw[(i, j)];
        }
    }
    let bv = Vector3::new(b[0], b[1], b[2]);
    for j in 0..a_mtq.ncols() {
        let a = Vector3::new(a_mtq[(0, j)], a_mtq[(1, j)], a_mtq[(2, j)]);
        let c = a.cross(&bv);
        for i in 0..3 {
            m[(i, n_rw + j)] = c[i];
        }
    }
    m
}

/// Square-root weight of the direction-weighted problem.
pub fn qpw_weight(tau: [f64; 3], w_par: f64, w_perp: f64) -> Matrix3<f64> {
    let t = Vector3::new(tau[0], tau[1], tau[2]).normalize();
    let p_par = t * t.transpose();
    p_par * w_par.sqrt() + (Matrix3::identity() - p_par) * w_perp.sqrt()
}

/// Square-root weight of the body-rate-weighted problem.
pub fn qpg_weight(omega: [f64; 3], gamma: f64) -> Matrix3<f64> {
    let om = Vector3::new(omega[0], omega[1], omega[2]);
    let om2 = om.norm_squared();
    if om2 < 1e-12 || gamma.abs() < 1e-15 {
        return Matrix3::identity();
    }
    Matrix3::identity() + om * om.transpose() * (gamma / om2)
}

/// True when `u` is feasible and satisfies the KKT sign conditions, with the gradient scaled to
/// the dimensionless problem on [-1, 1].
pub fn satisfies_kkt(
    w: &Matrix3<f64>,
    m: &DMatrix<f64>,
    tau: [f64; 3],
    u: &[f64],
    u_max: &[f64],
    tol: f64,
) -> bool {
    let n = m.ncols();
    let wd = DMatrix::from_fn(3, 3, |i, j| w[(i, j)]);
    let wm = &wd * m;
    let wt = &wd * DVector::from_row_slice(&tau);
    let mut scale = wt.norm();
    for i in 0..n {
        scale = scale.max(wm.column(i).norm() * u_max[i]);
    }
    if scale == 0.0 {
        return true;
    }
    let uv = DVector::from_row_slice(u);
    let g = wm.transpose() * (&wm * uv - wt);
    for i in 0..n {
        let gi = g[i] * u_max[i] / (scale * scale);
        let lim = u_max[i];
        if u[i].abs() > lim * (1.0 + 1e-12) + 1e-300 {
            return false;
        }
        if u[i] >= lim * (1.0 - 1e-9) {
            if gi > tol {
                return false;
            }
        } else if u[i] <= -lim * (1.0 - 1e-9) {
            if gi < -tol {
                return false;
            }
        } else if gi.abs() > tol {
            return false;
        }
    }
    true
}

/// Deterministic pseudo-random numbers in [-1, 1) (64-bit LCG, Knuth MMIX).
pub struct Lcg(u64);

impl Lcg {
    pub fn new(seed: u64) -> Self {
        Self(seed)
    }

    pub fn next(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 11) as f64 / 4503599627370496.0 - 1.0
    }
}

pub fn pyramid() -> DMatrix<f64> {
    let beta = 54.735610317245346_f64.to_radians();
    let (s, c) = (beta.sin(), beta.cos());
    DMatrix::from_row_slice(3, 4, &[s, 0.0, -s, 0.0, 0.0, s, 0.0, -s, c, c, c, c])
}

pub fn skew_four() -> DMatrix<f64> {
    let a = 1.0 / 3.0_f64.sqrt();
    DMatrix::from_row_slice(3, 4, &[1.0, 0.0, 0.0, a, 0.0, 1.0, 0.0, a, 0.0, 0.0, 1.0, a])
}

pub fn concat(a: &[f64], b: &[f64]) -> Vec<f64> {
    a.iter().chain(b.iter()).copied().collect()
}
