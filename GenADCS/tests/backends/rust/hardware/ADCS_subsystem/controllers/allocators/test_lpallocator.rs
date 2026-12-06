use nalgebra::DMatrix;

use crate::controllers::allocator::{allocate_lp, Allocator, LPAllocator, ALLOC_LP};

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
fn test_lp_allocator_kind_and_exact_3rw_3mtq() {
    assert_eq!(LPAllocator.kind(), ALLOC_LP);
    assert_eq!(ALLOC_LP, 2);

    let a_rw = DMatrix::identity(3, 3);
    let a_mtq = DMatrix::identity(3, 3);
    let b_body = [2e-5, -1e-5, 3e-5];
    let rw_max = [0.1; 3];
    let mtq_max = [1.0; 3];
    let tau_ref = [0.04, -0.02, 0.03];

    let (u_rw, u_mtq) = allocate_lp(tau_ref, &a_rw, &a_mtq, b_body, &rw_max, &mtq_max);
    let tau = achieved_torque(&a_rw, &a_mtq, b_body, &u_rw, &u_mtq);
    for i in 0..3 {
        assert!((tau[i] - tau_ref[i]).abs() < 1e-10);
        assert!(u_rw[i].abs() <= rw_max[i] + 1e-12);
        assert!(u_mtq[i].abs() <= mtq_max[i] + 1e-12);
    }
}

#[test]
fn test_lp_allocator_underactuated_1rw_3mtq() {
    let a_rw = DMatrix::from_row_slice(3, 1, &[0.0, 0.0, 1.0]);
    let a_mtq = DMatrix::identity(3, 3);
    let b_body = [0.0, 0.0, 4e-5];
    let rw_max = [0.05];
    let mtq_max = [2.0; 3];
    let tau_ref = [3e-5, -4e-5, 0.02];

    let (u_rw, u_mtq) = allocate_lp(tau_ref, &a_rw, &a_mtq, b_body, &rw_max, &mtq_max);
    let tau = achieved_torque(&a_rw, &a_mtq, b_body, &u_rw, &u_mtq);
    for i in 0..3 {
        assert!((tau[i] - tau_ref[i]).abs() < 1e-11);
        assert!(u_mtq[i].abs() <= mtq_max[i] + 1e-12);
    }
    assert!(u_rw[0].abs() <= rw_max[0] + 1e-12);
}

#[test]
fn test_lp_allocator_preserves_direction_on_saturation() {
    let a_rw = DMatrix::from_row_slice(3, 1, &[0.0, 0.0, 1.0]);
    let a_mtq = DMatrix::identity(3, 3);
    let b_body = [0.0, 0.0, 4e-5];
    let rw_max = [0.01];
    let mtq_max = [1.0; 3];
    // z-torque exceeds rw_max (0.01), x/y torque can be provided by MTQs
    let tau_ref = [2e-5, 1e-5, 0.05];

    let (u_rw, u_mtq) = allocate_lp(tau_ref, &a_rw, &a_mtq, b_body, &rw_max, &mtq_max);
    let tau = achieved_torque(&a_rw, &a_mtq, b_body, &u_rw, &u_mtq);
    let tau_norm = (tau[0] * tau[0] + tau[1] * tau[1] + tau[2] * tau[2]).sqrt();
    let ref_norm =
        (tau_ref[0] * tau_ref[0] + tau_ref[1] * tau_ref[1] + tau_ref[2] * tau_ref[2]).sqrt();
    let t_scale = tau_norm / ref_norm;
    assert!(t_scale > 0.0 && t_scale < 1.0);
    for i in 0..3 {
        assert!((tau[i] - t_scale * tau_ref[i]).abs() < 1e-11);
    }
    assert!((tau[2] - 0.01).abs() < 1e-10);
}

#[test]
fn test_lp_allocator_returns_zero_when_infeasible_or_zero_ref() {
    // 3 MTQs only (0 RWs) cannot produce torque parallel to B
    let a_rw = DMatrix::zeros(3, 0);
    let a_mtq = DMatrix::identity(3, 3);
    let b_body = [0.0, 0.0, 3e-5];
    let rw_max: [f64; 0] = [];
    let mtq_max = [1.0; 3];

    let (u_rw, u_mtq) = allocate_lp([1e-5, 0.0, 1e-5], &a_rw, &a_mtq, b_body, &rw_max, &mtq_max);
    assert!(u_rw.is_empty());
    for &v in &u_mtq {
        assert!(v.abs() < 1e-14);
    }

    // Zero reference torque -> zero commands
    let a_rw_3 = DMatrix::identity(3, 3);
    let (u_rw2, u_mtq2) = allocate_lp(
        [0.0, 0.0, 0.0],
        &a_rw_3,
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

#[test]
fn test_lp_allocator_pyramid_min_effort_analytic() {
    // Magic-angle pyramid: tan(b) = sqrt(2). For tau = [t, 0, 0] the unique
    // minimum of sum |u_k| is u = [t / (2 sin b), 0, -t / (2 sin b), 0]; for
    // tau = [0, 0, t] every minimum has sum |u_k| = t / cos b with all u_k >= 0.
    let sb = (2.0_f64 / 3.0).sqrt();
    let cb = (1.0_f64 / 3.0).sqrt();
    let a_rw = DMatrix::from_row_slice(
        3,
        4,
        &[sb, 0.0, -sb, 0.0, 0.0, sb, 0.0, -sb, cb, cb, cb, cb],
    );
    let a_mtq = DMatrix::zeros(3, 0);
    let b_body = [2e-5, -1e-5, 3e-5];
    let rw_max = [5e-3; 4];
    let mtq_max: [f64; 0] = [];
    let t = 1e-6;

    let (u_x, m_x) = allocate_lp([t, 0.0, 0.0], &a_rw, &a_mtq, b_body, &rw_max, &mtq_max);
    let expected = [t / (2.0 * sb), 0.0, -t / (2.0 * sb), 0.0];
    for k in 0..4 {
        assert!((u_x[k] - expected[k]).abs() <= 1e-15, "u_x = {u_x:?}");
    }
    assert!(m_x.is_empty());

    let (u_z, _) = allocate_lp([0.0, 0.0, t], &a_rw, &a_mtq, b_body, &rw_max, &mtq_max);
    let effort: f64 = u_z.iter().map(|v| v.abs()).sum();
    assert!((effort - t / cb).abs() <= 1e-15, "u_z = {u_z:?}");
    assert!(u_z.iter().all(|&v| v >= -1e-18), "u_z = {u_z:?}");
    let tau = achieved_torque(&a_rw, &a_mtq, b_body, &u_z, &[]);
    assert!(tau[0].abs() <= 1e-18 && tau[1].abs() <= 1e-18 && (tau[2] - t).abs() <= 1e-18);
}

#[test]
fn test_lp_allocator_prefers_wheels_over_mtqs_for_small_request() {
    // Wheels are far cheaper per unit of normalized effort than MTQs here,
    // so the unique minimum is u_rw = tau_ref, u_mtq = 0.
    let a_rw = DMatrix::identity(3, 3);
    let a_mtq = DMatrix::identity(3, 3);
    let b_body = [2e-5, -1e-5, 3e-5];
    let rw_max = [5e-3; 3];
    let mtq_max = [0.2; 3];
    let tau_ref = [1e-6, -2e-7, 3e-7];

    let (u_rw, u_mtq) = allocate_lp(tau_ref, &a_rw, &a_mtq, b_body, &rw_max, &mtq_max);
    for i in 0..3 {
        assert!((u_rw[i] - tau_ref[i]).abs() <= 1e-15, "u_rw = {u_rw:?}");
        assert!(u_mtq[i].abs() <= 1e-15, "u_mtq = {u_mtq:?}");
    }
}
