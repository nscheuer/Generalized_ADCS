//! Body-rate-weighted QP (QPG) combined reaction-wheel and magnetorquer allocator.
//!
//! Weighted box-constrained least-squares allocation (Härkegård 2002; Johansen and Fossen
//! 2013); see `qpwallocator.rs` for the references.

use nalgebra::DMatrix;

use super::allocator::{Allocator, ALLOC_QPG};
use super::qpwallocator::solve_weighted_qp;

/// Body-rate-weighted QP (QPG): `W = I + gamma * omega omega^T / |omega|^2`, or `W = I` when
/// `|omega|^2 < 1e-12` or `|gamma| < 1e-15`. Returns `(u_rw, u_mtq)`.
#[allow(clippy::too_many_arguments)]
pub fn allocate_qpg(
    tau_ref: [f64; 3],
    a_rw: &DMatrix<f64>,
    a_mtq: &DMatrix<f64>,
    b_body: [f64; 3],
    rw_max_torque: &[f64],
    mtq_max_dipole: &[f64],
    omega: [f64; 3],
    gamma: f64,
) -> (Vec<f64>, Vec<f64>) {
    let om2 = omega[0] * omega[0] + omega[1] * omega[1] + omega[2] * omega[2];
    let mut w = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    if om2 >= 1e-12 && gamma.abs() >= 1e-15 {
        for i in 0..3 {
            for j in 0..3 {
                w[i][j] += gamma * omega[i] * omega[j] / om2;
            }
        }
    }
    solve_weighted_qp(
        &w, tau_ref, a_rw, a_mtq, b_body, rw_max_torque, mtq_max_dipole,
        om2 >= 1e-12 && gamma == -1.0,
    )
}

/// Body-rate-weighted QP combined RW + MTQ torque allocator (0.2.2's `MTQ_w_RW_QPG`).
///
/// The spin-axis torque error is weighted by `(1 + gamma)^2`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QPGAllocator {
    pub gamma: f64,
}

impl QPGAllocator {
    pub fn new(gamma: f64) -> Result<Self, String> {
        if !gamma.is_finite() {
            return Err("QPGAllocator gamma must be finite".into());
        }
        Ok(Self { gamma })
    }
}

impl Allocator for QPGAllocator {
    fn kind(&self) -> i32 {
        ALLOC_QPG
    }

    /// `[gamma]`
    fn to_params(&self) -> Vec<f64> {
        vec![self.gamma]
    }
}
