//! Direction-weighted QP (QPW) combined reaction-wheel and magnetorquer allocator.
//!
//! Weighted box-constrained least-squares allocation: O. Härkegård, "Efficient active set
//! algorithms for solving constrained least squares problems in aircraft control allocation,"
//! Proc. 41st IEEE CDC, 2002, pp. 1295-1300, doi:10.1109/CDC.2002.1184694; T. A. Johansen and
//! T. I. Fossen, "Control allocation—A survey," Automatica 49(5), 2013, pp. 1087-1103,
//! doi:10.1016/j.automatica.2013.01.035.

use nalgebra::DMatrix;

use super::allocator::{Allocator, ALLOC_QPW};
use super::qpallocator::allocate_qp;

/// Minimize `||W ([A_rw  -[B]x A_mtq] u - tau_ref)||^2` within the actuator bounds, with `W`
/// the 3x3 square-root weight, by passing the weighted columns and target to `allocate_qp`.
///
/// Returns `(u_rw, u_mtq)`.
pub fn allocate_weighted_qp(
    weight_sqrt: &[[f64; 3]; 3],
    tau_ref: [f64; 3],
    a_rw: &DMatrix<f64>,
    a_mtq: &DMatrix<f64>,
    b_body: [f64; 3],
    rw_max_torque: &[f64],
    mtq_max_dipole: &[f64],
) -> (Vec<f64>, Vec<f64>) {
    solve_weighted_qp(
        weight_sqrt, tau_ref, a_rw, a_mtq, b_body, rw_max_torque, mtq_max_dipole, false,
    )
}

// Each projection is compared with its own input before the QP is normalized.
fn clear_projection_roundoff(v: &mut [f64], x: f64, y: f64, z: f64) {
    let bound = 16.0 * f64::EPSILON * x.abs().max(y.abs()).max(z.abs());
    if v.iter().all(|a| a.abs() <= bound) {
        v.fill(0.0);
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn solve_weighted_qp(
    w: &[[f64; 3]; 3],
    tau_ref: [f64; 3],
    a_rw: &DMatrix<f64>,
    a_mtq: &DMatrix<f64>,
    b_body: [f64; 3],
    rw_max_torque: &[f64],
    mtq_max_dipole: &[f64],
    projection: bool,
) -> (Vec<f64>, Vec<f64>) {
    let n_rw = a_rw.ncols();
    let n_mtq = a_mtq.ncols();
    let n_u = n_rw + n_mtq;
    let mut cols = DMatrix::<f64>::zeros(3, n_u);
    let mut u_max = vec![0.0; n_u];
    for j in 0..n_rw {
        u_max[j] = rw_max_torque[j];
        for i in 0..3 {
            cols[(i, j)] =
                w[i][0] * a_rw[(0, j)] + w[i][1] * a_rw[(1, j)] + w[i][2] * a_rw[(2, j)];
        }
        if projection {
            clear_projection_roundoff(
                cols.column_mut(j).as_mut_slice(), a_rw[(0, j)], a_rw[(1, j)], a_rw[(2, j)],
            );
        }
    }
    let [bx, by, bz] = b_body;
    for j in 0..n_mtq {
        let ax = a_mtq[(0, j)];
        let ay = a_mtq[(1, j)];
        let az = a_mtq[(2, j)];
        // -[B]_x a = a x B
        let cx = ay * bz - az * by;
        let cy = az * bx - ax * bz;
        let cz = ax * by - ay * bx;
        let col = n_rw + j;
        u_max[col] = mtq_max_dipole[j];
        for i in 0..3 {
            cols[(i, col)] = w[i][0] * cx + w[i][1] * cy + w[i][2] * cz;
        }
        if projection {
            clear_projection_roundoff(cols.column_mut(col).as_mut_slice(), cx, cy, cz);
        }
    }
    let mut tau_w = [0.0; 3];
    for i in 0..3 {
        tau_w[i] = w[i][0] * tau_ref[0] + w[i][1] * tau_ref[1] + w[i][2] * tau_ref[2];
    }
    if projection {
        clear_projection_roundoff(&mut tau_w, tau_ref[0], tau_ref[1], tau_ref[2]);
    }
    let (u_all, _) = allocate_qp(
        tau_w,
        &cols,
        &DMatrix::zeros(3, 0),
        b_body,
        &u_max,
        &[],
    );
    (u_all[..n_rw].to_vec(), u_all[n_rw..n_u].to_vec())
}

/// Direction-weighted QP (QPW): `W = sqrt(parallel_weight) P_par + sqrt(perpendicular_weight)
/// P_perp` about the requested torque direction. A zero request returns zeros.
#[allow(clippy::too_many_arguments)]
pub fn allocate_qpw(
    tau_ref: [f64; 3],
    a_rw: &DMatrix<f64>,
    a_mtq: &DMatrix<f64>,
    b_body: [f64; 3],
    rw_max_torque: &[f64],
    mtq_max_dipole: &[f64],
    parallel_weight: f64,
    perpendicular_weight: f64,
) -> (Vec<f64>, Vec<f64>) {
    let tau_norm =
        (tau_ref[0] * tau_ref[0] + tau_ref[1] * tau_ref[1] + tau_ref[2] * tau_ref[2]).sqrt();
    if tau_norm <= 1e-15 {
        return (vec![0.0; a_rw.ncols()], vec![0.0; a_mtq.ncols()]);
    }
    // Normalize before the solver checks the weighted torque for zero.
    let s_perp = (perpendicular_weight / parallel_weight).sqrt();
    let mut w = [[0.0; 3]; 3];
    for i in 0..3 {
        let ti = tau_ref[i] / tau_norm;
        for j in 0..3 {
            let p_par = ti * (tau_ref[j] / tau_norm);
            let eye = if i == j { 1.0 } else { 0.0 };
            w[i][j] = p_par + s_perp * (eye - p_par);
        }
    }
    allocate_weighted_qp(&w, tau_ref, a_rw, a_mtq, b_body, rw_max_torque, mtq_max_dipole)
}

/// Direction-weighted QP combined RW + MTQ torque allocator (0.2.2's `MTQ_w_RW_QPW`).
///
/// The defaults 1 and 100 are 0.2.2's weights. Only their ratio changes the solution.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QPWAllocator {
    pub parallel_weight: f64,
    pub perpendicular_weight: f64,
}

impl QPWAllocator {
    pub fn new(parallel_weight: f64, perpendicular_weight: f64) -> Result<Self, String> {
        if !parallel_weight.is_finite() || parallel_weight <= 0.0 {
            return Err("QPWAllocator parallel_weight must be finite and positive".into());
        }
        if !perpendicular_weight.is_finite() || perpendicular_weight <= 0.0 {
            return Err("QPWAllocator perpendicular_weight must be finite and positive".into());
        }
        let ratio = perpendicular_weight / parallel_weight;
        if !ratio.is_finite() || ratio <= 0.0 {
            return Err("QPWAllocator weight ratio must be finite and positive".into());
        }
        Ok(Self {
            parallel_weight,
            perpendicular_weight,
        })
    }
}

impl Default for QPWAllocator {
    fn default() -> Self {
        Self {
            parallel_weight: 1.0,
            perpendicular_weight: 100.0,
        }
    }
}

impl Allocator for QPWAllocator {
    fn kind(&self) -> i32 {
        ALLOC_QPW
    }

    /// `[perpendicular_weight / parallel_weight]`
    fn to_params(&self) -> Vec<f64> {
        vec![self.perpendicular_weight / self.parallel_weight]
    }
}
