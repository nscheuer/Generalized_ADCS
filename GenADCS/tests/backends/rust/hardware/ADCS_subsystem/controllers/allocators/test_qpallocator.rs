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

/// 4-RW pyramid spin axes as columns, tilt acos(1/sqrt(3)) so A A^T = (4/3) I.
fn pyramid_axes() -> DMatrix<f64> {
    let s = (2.0_f64 / 3.0).sqrt();
    let c = 1.0 / 3.0_f64.sqrt();
    DMatrix::from_row_slice(3, 4, &[s, 0.0, -s, 0.0, 0.0, s, 0.0, -s, c, c, c, c])
}

/// Closed-form min ||u / u_max||^2 s.t. A u = tau (valid when no limit binds).
fn least_effort(a_full: &DMatrix<f64>, u_max: &[f64], tau: [f64; 3]) -> Vec<f64> {
    let d2 = DMatrix::from_diagonal(&nalgebra::DVector::from_iterator(
        u_max.len(),
        u_max.iter().map(|v| v * v),
    ));
    let m = a_full * &d2 * a_full.transpose();
    let m_inv = m.try_inverse().expect("A D^2 A^T is invertible");
    let x = d2 * a_full.transpose() * m_inv * nalgebra::DVector::from_column_slice(&tau);
    x.iter().copied().collect()
}

#[test]
fn test_qp_allocator_least_effort_on_redundant_4rw_pyramid() {
    // Four wheels, three axes: many commands give the same torque. With equal
    // limits the least-effort one is the pseudo-inverse, (3/4) A^T tau.
    let a_rw = pyramid_axes();
    let a_mtq = DMatrix::zeros(3, 0);
    let b_body = [0.0; 3];
    let mtq_max: [f64; 0] = [];
    let tau_ref = [0.008, -0.006, 0.010];

    let (u_rw, _) = allocate_qp(tau_ref, &a_rw, &a_mtq, b_body, &[0.02; 4], &mtq_max);
    for j in 0..4 {
        let a_dot_tau: f64 = (0..3).map(|i| a_rw[(i, j)] * tau_ref[i]).sum();
        let expected = 0.75 * a_dot_tau;
        assert!(
            (u_rw[j] - expected).abs() <= 1e-12,
            "wheel {j}: {} vs {expected}",
            u_rw[j]
        );
    }

    // Unequal limits weight the effort: u = D^2 A^T (A D^2 A^T)^-1 tau.
    let rw_max = [0.02, 0.02, 0.01, 0.03];
    let (u_rw, _) = allocate_qp(tau_ref, &a_rw, &a_mtq, b_body, &rw_max, &mtq_max);
    let expected = least_effort(&a_rw, &rw_max, tau_ref);
    for j in 0..4 {
        let err = (u_rw[j] - expected[j]).abs();
        assert!(err <= 1e-12, "wheel {j}: {} vs {}", u_rw[j], expected[j]);
    }
}

#[test]
fn test_qp_allocator_least_effort_on_4rw_pyramid_with_mtqs() {
    let a_rw = pyramid_axes();
    let a_mtq = DMatrix::identity(3, 3);
    let b_body = [2.1e-5, -1.3e-5, 3.4e-5];
    let rw_max = [0.02; 4];
    let mtq_max = [0.5; 3];
    let tau_ref = [0.008, -0.006, 0.010];

    // MTQ torque columns a_j x B.
    let mut a_full = DMatrix::zeros(3, 7);
    a_full.columns_mut(0, 4).copy_from(&a_rw);
    for j in 0..3 {
        let a = [a_mtq[(0, j)], a_mtq[(1, j)], a_mtq[(2, j)]];
        a_full[(0, 4 + j)] = a[1] * b_body[2] - a[2] * b_body[1];
        a_full[(1, 4 + j)] = a[2] * b_body[0] - a[0] * b_body[2];
        a_full[(2, 4 + j)] = a[0] * b_body[1] - a[1] * b_body[0];
    }
    let u_max = [0.02, 0.02, 0.02, 0.02, 0.5, 0.5, 0.5];
    let expected = least_effort(&a_full, &u_max, tau_ref);

    let (u_rw, u_mtq) = allocate_qp(tau_ref, &a_rw, &a_mtq, b_body, &rw_max, &mtq_max);
    for (j, &v) in u_rw.iter().chain(u_mtq.iter()).enumerate() {
        assert!(
            (v - expected[j]).abs() <= 1e-12,
            "actuator {j}: {v} vs {}",
            expected[j]
        );
    }
}

#[test]
fn test_qp_allocator_least_effort_with_one_limit_binding() {
    // The unconstrained least-effort split wants 0.0218 on wheel 2 (limit 0.02), so
    // wheel 2 sits at its limit and the other three wheels make up the rest exactly:
    // A_f u_f = tau - 0.02 a_2.
    let a_rw = pyramid_axes();
    let a_mtq = DMatrix::zeros(3, 0);
    let mtq_max: [f64; 0] = [];
    let rw_max = [0.02, 0.02, 0.01, 0.03];
    let tau_ref = [0.01, 0.02, 0.02];

    let a_free = DMatrix::from_columns(&[a_rw.column(0), a_rw.column(2), a_rw.column(3)]);
    let rest = nalgebra::DVector::from_column_slice(&tau_ref) - a_rw.column(1) * 0.02;
    let u_free = a_free.try_inverse().expect("free wheels span R^3") * rest;
    let expected = [u_free[0], 0.02, u_free[1], u_free[2]];

    let (u_rw, _) = allocate_qp(tau_ref, &a_rw, &a_mtq, [0.0; 3], &rw_max, &mtq_max);
    for j in 0..4 {
        let err = (u_rw[j] - expected[j]).abs();
        assert!(err <= 1e-12, "wheel {j}: {} vs {}", u_rw[j], expected[j]);
    }
}

#[test]
fn test_qp_allocator_effort_term_does_not_shrink_mtq_torque_at_large_demand() {
    // One z wheel + 3 MTQ, B along z, demand 1000x the wheel limit. The wheel
    // saturates and the MTQs give the x/y torque exactly, with
    // m = (-tau_y / B_z, tau_x / B_z, 0).
    let a_rw = DMatrix::from_row_slice(3, 1, &[0.0, 0.0, 1.0]);
    let a_mtq = DMatrix::identity(3, 3);
    let b_body = [0.0, 0.0, 5e-5];
    let tau_ref = [2e-6, -1e-6, 5.0];

    let (u_rw, u_mtq) = allocate_qp(tau_ref, &a_rw, &a_mtq, b_body, &[5e-3], &[0.2; 3]);
    assert!((u_rw[0] - 5e-3).abs() <= 1e-15, "wheel: {}", u_rw[0]);
    let m_expected = [-tau_ref[1] / b_body[2], tau_ref[0] / b_body[2], 0.0];
    for j in 0..3 {
        let err = (u_mtq[j] - m_expected[j]).abs();
        assert!(err <= 1e-7, "mtq {j}: {} vs {}", u_mtq[j], m_expected[j]);
    }
    let tau = achieved_torque(&a_rw, &a_mtq, b_body, &u_rw, &u_mtq);
    let err_xy = ((tau[0] - tau_ref[0]).powi(2) + (tau[1] - tau_ref[1]).powi(2)).sqrt();
    let norm_xy = (tau_ref[0].powi(2) + tau_ref[1].powi(2)).sqrt();
    assert!(err_xy <= 1e-6 * norm_xy, "x/y torque error {err_xy}");
}

#[test]
fn test_qp_allocator_mtq_only_puts_no_dipole_along_b_at_large_demand() {
    // MTQ only, demand mostly along B (about 150x what the MTQs can make). Only the
    // part of tau normal to B is reachable; the least-effort dipole for it is
    // m = (B x tau) / |B|^2, with nothing along B.
    let b = nalgebra::Vector3::new(2.1e-5, -1.3e-5, 3.4e-5);
    let perp = 2e-6 * b.cross(&nalgebra::Vector3::x()).normalize();
    let tau = perp + 1e-3 * b.normalize();
    let m_expected = b.cross(&tau) / b.norm_squared();

    let a_rw = DMatrix::zeros(3, 0);
    let a_mtq = DMatrix::identity(3, 3);
    let rw_max: [f64; 0] = [];
    let (_, u_mtq) = allocate_qp(
        [tau[0], tau[1], tau[2]],
        &a_rw,
        &a_mtq,
        [b[0], b[1], b[2]],
        &rw_max,
        &[0.2; 3],
    );
    for j in 0..3 {
        let err = (u_mtq[j] - m_expected[j]).abs();
        assert!(err <= 1e-10, "mtq {j}: {} vs {}", u_mtq[j], m_expected[j]);
    }
}

/// MTQ frame rotated by Rz(0.5) Rx(0.9), so the columns a_j x B are not exact.
fn rotated_mtq_axes() -> nalgebra::Matrix3<f64> {
    let (sp, cp) = 0.5_f64.sin_cos();
    let (s, c) = 0.9_f64.sin_cos();
    nalgebra::Matrix3::new(cp, -sp * c, sp * s, sp, cp * c, -cp * s, 0.0, s, c)
}

/// Closed-form least-effort dipole (min sum (m_j / m_max_j)^2) for the part of tau
/// normal to B: m = D K^T (K K^T + tr(K K^T) bh bh^T)^-1 P tau with
/// K = [a_j x B m_max_j]. K K^T has rank 2 and range normal to B; the added term
/// only fills the direction along B.
fn least_effort_dipole_normal_to_b(
    a_mtq: &nalgebra::Matrix3<f64>,
    m_max: &nalgebra::Vector3<f64>,
    b: &nalgebra::Vector3<f64>,
    tau: &nalgebra::Vector3<f64>,
) -> nalgebra::Vector3<f64> {
    let bh = b.normalize();
    let mut k = nalgebra::Matrix3::zeros();
    for j in 0..3 {
        k.set_column(j, &(a_mtq.column(j).cross(b) * m_max[j]));
    }
    let kkt = k * k.transpose();
    let m = kkt + kkt.trace() * bh * bh.transpose();
    let tau_perp = tau - bh * bh.dot(tau);
    m_max.component_mul(&(k.transpose() * (m.try_inverse().unwrap() * tau_perp)))
}

#[test]
fn test_qp_allocator_rotated_mtqs_put_no_dipole_along_b_at_large_demand() {
    // Rotated MTQ frame and unequal limits, demand along B about 300x what the
    // MTQs can make, without and with one saturated wheel. The MTQ columns are
    // normal to B only up to rounding; the command must still be the
    // least-effort dipole for the torque normal to B.
    let a = rotated_mtq_axes();
    let a_mtq = DMatrix::from_column_slice(3, 3, a.as_slice());
    let mtq_max = nalgebra::Vector3::new(0.2, 0.1, 0.05);
    let b = nalgebra::Vector3::new(2.1e-5, -1.3e-5, 3.4e-5);
    let b_hat = b.normalize();
    let tau: nalgebra::Vector3<f64> =
        1e-6 * b_hat.cross(&nalgebra::Vector3::x()).normalize() + 2.5e-3 * b_hat;
    let rw_max: [f64; 0] = [];

    let (_, u_mtq) = allocate_qp(
        [tau[0], tau[1], tau[2]],
        &DMatrix::zeros(3, 0),
        &a_mtq,
        [b[0], b[1], b[2]],
        &rw_max,
        mtq_max.as_slice(),
    );
    let m_expected = least_effort_dipole_normal_to_b(&a, &mtq_max, &b, &tau);
    for j in 0..3 {
        let err = (u_mtq[j] - m_expected[j]).abs();
        assert!(
            err <= 1e-10,
            "mtq only {j}: {} vs {}",
            u_mtq[j],
            m_expected[j]
        );
    }

    // A 4 uN m wheel mostly along B saturates; the MTQs cancel the rest.
    let a_w = nalgebra::Vector3::new(0.3, -0.2, 0.9).normalize();
    let a_rw = DMatrix::from_column_slice(3, 1, a_w.as_slice());
    let (u_rw, u_mtq) = allocate_qp(
        [tau[0], tau[1], tau[2]],
        &a_rw,
        &a_mtq,
        [b[0], b[1], b[2]],
        &[4e-6],
        mtq_max.as_slice(),
    );
    assert!((u_rw[0] - 4e-6).abs() <= 1e-15, "wheel: {}", u_rw[0]);
    let m_expected = least_effort_dipole_normal_to_b(&a, &mtq_max, &b, &(tau - 4e-6 * a_w));
    for j in 0..3 {
        let err = (u_mtq[j] - m_expected[j]).abs();
        assert!(
            err <= 1e-10,
            "with wheel {j}: {} vs {}",
            u_mtq[j],
            m_expected[j]
        );
    }
}

#[test]
fn test_magnetic_only_perpendicular_projection() {
    let (wheel, dipole) = allocate_qp(
        [2e-6, -4e-6, 6e-6],
        &DMatrix::zeros(3, 0),
        &DMatrix::identity(3, 3),
        [0.0, 0.0, 4e-5],
        &[],
        &[0.2; 3],
    );
    assert!(wheel.is_empty());
    assert_eq!(dipole.len(), 3);
    for (actual, expected) in dipole.iter().zip([0.1, 0.05, 0.0]) {
        assert!((actual - expected).abs() < 2e-13);
    }
}

/// More actuators than the allocators keep on the stack: splitting every wheel into three
/// with a third of its torque changes nothing that the satellite feels.
#[test]
fn split_wheels_give_the_same_torque_as_whole_wheels() {
    let s = 1.0 / 3f64.sqrt();
    let whole = DMatrix::from_row_slice(3, 4, &[s, s, -s, -s, s, -s, s, -s, s, s, s, s]);
    let split = DMatrix::from_fn(3, 12, |i, j| whole[(i, j / 3)]);
    let none = DMatrix::<f64>::zeros(3, 0);
    for tau in [[1e-3, -5e-4, 8e-4], [6e-3, -5e-3, 4e-3]] {
        for allocate in [allocate_lp, allocate_qp] {
            let (a, _) = allocate(tau, &whole, &none, [0.0; 3], &[3e-3; 4], &[]);
            let (b, _) = allocate(tau, &split, &none, [0.0; 3], &[1e-3; 12], &[]);
            let ta = achieved_torque(&whole, &none, [0.0; 3], &a, &[]);
            let tb = achieved_torque(&split, &none, [0.0; 3], &b, &[]);
            for i in 0..3 {
                assert!((ta[i] - tb[i]).abs() < 1e-12, "{ta:?} {tb:?}");
            }
        }
    }
}
