use nalgebra::DMatrix;

use crate::controllers::allocator::{
    allocate_lp, allocate_qp, Allocator, QPAllocator, ALLOC_QP,
};

fn achieved_torque(
    a_rw: &DMatrix<f64>,
    a_mtq: &DMatrix<f64>,
    b_body: [f64; 3],
    u_rw: &[f64],
    u_mtq: &[f64],
) -> [f64; 3] {
    let mut tau = [0.0; 3];
    for j in 0..a_rw.ncols() {
        for i in 0..3 {
            tau[i] += a_rw[(i, j)] * u_rw[j];
        }
    }
    if a_mtq.ncols() > 0 {
        let mut m = [0.0; 3];
        for j in 0..a_mtq.ncols() {
            for i in 0..3 {
                m[i] += a_mtq[(i, j)] * u_mtq[j];
            }
        }
        // m x b_body
        tau[0] += m[1] * b_body[2] - m[2] * b_body[1];
        tau[1] += m[2] * b_body[0] - m[0] * b_body[2];
        tau[2] += m[0] * b_body[1] - m[1] * b_body[0];
    }
    tau
}

#[test]
fn test_qp_allocator_kind_and_exact_3rw_3mtq() {
    assert_eq!(QPAllocator.kind(), ALLOC_QP);
    assert_eq!(ALLOC_QP, 3);

    let a_rw = DMatrix::identity(3, 3);
    let a_mtq = DMatrix::identity(3, 3);
    let b_body = [2e-5, -1e-5, 3e-5];
    let rw_max = [0.1; 3];
    let mtq_max = [1.0; 3];
    let tau_ref = [0.04, -0.02, 0.03];

    let (u_rw, u_mtq) = allocate_qp(tau_ref, &a_rw, &a_mtq, b_body, &rw_max, &mtq_max);
    let tau = achieved_torque(&a_rw, &a_mtq, b_body, &u_rw, &u_mtq);
    for i in 0..3 {
        assert!((tau[i] - tau_ref[i]).abs() < 1e-10);
        assert!(u_rw[i].abs() <= rw_max[i] + 1e-12);
        assert!(u_mtq[i].abs() <= mtq_max[i] + 1e-12);
    }
}

#[test]
fn test_qp_allocator_underactuated_1rw_3mtq_exact() {
    let a_rw = DMatrix::from_row_slice(3, 1, &[0.0, 0.0, 1.0]);
    let a_mtq = DMatrix::identity(3, 3);
    let b_body = [0.0, 0.0, 4e-5];
    let rw_max = [0.05];
    let mtq_max = [2.0; 3];
    let tau_ref = [3e-5, -4e-5, 0.02];

    let (u_rw, u_mtq) = allocate_qp(tau_ref, &a_rw, &a_mtq, b_body, &rw_max, &mtq_max);
    let tau = achieved_torque(&a_rw, &a_mtq, b_body, &u_rw, &u_mtq);
    for i in 0..3 {
        assert!((tau[i] - tau_ref[i]).abs() < 1e-10);
    }
}

#[test]
fn test_qp_allocator_minimizes_l2_error_on_saturation() {
    let a_rw = DMatrix::from_row_slice(3, 1, &[0.0, 0.0, 1.0]);
    let a_mtq = DMatrix::identity(3, 3);
    let b_body = [0.0, 0.0, 4e-5];
    let rw_max = [0.01];
    let mtq_max = [1.0; 3];
    let tau_ref = [2e-5, 1e-5, 0.05];

    let (u_rw_qp, u_mtq_qp) = allocate_qp(tau_ref, &a_rw, &a_mtq, b_body, &rw_max, &mtq_max);
    let (u_rw_lp, u_mtq_lp) = allocate_lp(tau_ref, &a_rw, &a_mtq, b_body, &rw_max, &mtq_max);
    let tau_qp = achieved_torque(&a_rw, &a_mtq, b_body, &u_rw_qp, &u_mtq_qp);
    let tau_lp = achieved_torque(&a_rw, &a_mtq, b_body, &u_rw_lp, &u_mtq_lp);

    // QP matches x, y, and saturates z at 0.01 -> smaller L2 error than LP
    let expected = [2e-5, 1e-5, 0.01];
    let mut err_qp_sq = 0.0;
    let mut err_lp_sq = 0.0;
    for i in 0..3 {
        assert!((tau_qp[i] - expected[i]).abs() < 1e-10);
        err_qp_sq += (tau_qp[i] - tau_ref[i]).powi(2);
        err_lp_sq += (tau_lp[i] - tau_ref[i]).powi(2);
    }
    assert!(err_qp_sq.sqrt() < err_lp_sq.sqrt());
}

#[test]
fn test_qp_allocator_projects_infeasible_direction_and_handles_zero() {
    // 3 MTQs only (0 RWs) with B along z -> projects onto xy-plane
    let a_rw = DMatrix::zeros(3, 0);
    let a_mtq = DMatrix::identity(3, 3);
    let b_body = [0.0, 0.0, 3e-5];
    let rw_max: [f64; 0] = [];
    let mtq_max = [1.0; 3];

    let (u_rw, u_mtq) = allocate_qp(
        [1e-5, -5e-6, 1e-5],
        &a_rw,
        &a_mtq,
        b_body,
        &rw_max,
        &mtq_max,
    );
    let tau = achieved_torque(&a_rw, &a_mtq, b_body, &u_rw, &u_mtq);
    assert!(u_rw.is_empty());
    let expected = [1e-5, -5e-6, 0.0];
    for i in 0..3 {
        assert!((tau[i] - expected[i]).abs() < 1e-12);
    }

    let (u_rw2, u_mtq2) = allocate_qp(
        [0.0, 0.0, 0.0],
        &DMatrix::identity(3, 3),
        &a_mtq,
        b_body,
        &[0.1; 3],
        &mtq_max,
    );
    for &v in &u_rw2 {
        assert!(v.abs() < 1e-14);
    }
    for &v in &u_mtq2 {
        assert!(v.abs() < 1e-14);
    }
}
