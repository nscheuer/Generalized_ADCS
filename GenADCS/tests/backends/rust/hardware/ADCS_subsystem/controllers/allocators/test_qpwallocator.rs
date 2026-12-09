//! Native tests for QPWAllocator and allocate_qpw. Expected values are solved by hand from the
//! weighted problem or checked with its KKT conditions.

// Command checks use 1e-10: allocate_qp's least-effort term (1e-12 in units of
// the largest actuator torque) moves an optimum by up to about 5e-11 here.

use std::sync::Arc;

use nalgebra::DMatrix;

use super::weighted_qp_kkt::{
    concat, pyramid, qpw_weight, satisfies_kkt, skew_four, torque_columns, Lcg,
};
use crate::controllers::allocator::{allocate_qpw, Allocator, QPWAllocator, ALLOC_QPW};
use crate::controllers::{
    init_controller_work, prepare_controllers, step_controller, AttitudeController,
    ControllerTable, MRPFeedbackLinearized, NoDesaturation, Passthrough, SensorConfig,
};

/// One AttitudeController step on three unit-limit orthogonal wheels. With unit inertia, zero
/// wheel momentum and the attitude on its goal, the MRP feedback-linearized law reduces to
/// `tau_c = -kd (omega - w_goal)` with kd = 1.
fn controller_step_wheel_torque(
    allocator: Arc<dyn Allocator>,
    omega: [f64; 3],
    w_goal: [f64; 3],
) -> Vec<f64> {
    let ctrl = AttitudeController::new(
        Arc::new(MRPFeedbackLinearized::new(1.0, 1.0).unwrap()),
        Some(Arc::new(Passthrough)),
        Some(allocator),
        Some(Arc::new(NoDesaturation)),
    );
    let mut table = ControllerTable::new();
    let idx = table.register_attitude(ctrl);
    let eye = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let rt = prepare_controllers(
        &[],
        &[],
        vec![],
        vec![],
        Some(&mut table),
        Some(eye.to_vec()),
        Some(vec![1.0; 3]),
        Some(eye),
        Some(eye),
    )
    .unwrap();
    let identity = [1.0, 0.0, 0.0, 0.0];
    let mut ctrl_work = init_controller_work();
    let mut wheel_cmd = vec![0.0; 3];
    let mut dipole_cmd: Vec<f64> = vec![];
    step_controller(
        idx,
        0.1,
        identity,
        omega,
        identity,
        w_goal,
        &[0.0; 3],
        &[],
        &SensorConfig::default(),
        &rt,
        &mut ctrl_work,
        &mut wheel_cmd,
        &mut dipole_cmd,
    );
    wheel_cmd
}

fn none() -> DMatrix<f64> {
    DMatrix::zeros(3, 0)
}

#[test]
fn test_qpw_allocator_kind_defaults_and_validation() {
    assert_eq!(ALLOC_QPW, 4);
    let alloc = QPWAllocator::default();
    assert_eq!(alloc.kind(), ALLOC_QPW);
    assert_eq!(alloc.parallel_weight, 1.0);
    assert_eq!(alloc.perpendicular_weight, 100.0);
    assert_eq!(alloc.to_params(), vec![100.0]);
    assert_eq!(QPWAllocator::new(2.0, 50.0).unwrap().to_params(), vec![25.0]);
    assert!(QPWAllocator::new(0.0, 1.0).is_err());
    assert!(QPWAllocator::new(1.0, -1.0).is_err());
    assert!(QPWAllocator::new(f64::NAN, 1.0).is_err());
    assert!(QPWAllocator::new(1.0, f64::INFINITY).is_err());
}

#[test]
fn test_qpw_unsaturated_three_wheels_tracks_request() {
    let eye = DMatrix::identity(3, 3);
    let tau = [0.3, -0.2, 0.5];
    for (wp, wq) in [(1.0, 100.0), (1.0, 1.0), (3.0, 0.5)] {
        let (u, m) = allocate_qpw(tau, &eye, &none(), [0.0; 3], &[1.0; 3], &[], wp, wq);
        assert!(m.is_empty());
        for i in 0..3 {
            assert!((u[i] - tau[i]).abs() <= 1e-10);
        }
    }
}

/// Identity axes, u_max = 1, tau = (2, 1, 0): u = (1, y, 0), y = (3 + 2r) / (1 + 4r).
#[test]
fn test_qpw_hand_solved_saturation_and_weight_direction() {
    let eye = DMatrix::identity(3, 3);
    let tau = [2.0, 1.0, 0.0];
    let mut prev_angle = 1e9;
    for r in [1.0, 4.0, 100.0, 1e4] {
        let (u, _) = allocate_qpw(tau, &eye, &none(), [0.0; 3], &[1.0; 3], &[], 1.0, r);
        let y = (3.0 + 2.0 * r) / (1.0 + 4.0 * r);
        assert!((u[0] - 1.0).abs() <= 1e-10);
        assert!((u[1] - y).abs() <= 1e-10, "r={r}: {} vs {y}", u[1]);
        assert!(u[2].abs() <= 1e-10);
        let dot = u[0] * tau[0] + u[1] * tau[1];
        let un = (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]).sqrt();
        let angle = (dot / (un * 5.0_f64.sqrt())).acos();
        assert!(angle < prev_angle);
        prev_angle = angle;
        let m = torque_columns(&eye, &none(), [0.0; 3]);
        assert!(satisfies_kkt(&qpw_weight(tau, 1.0, r), &m, tau, &u, &[1.0; 3], 1e-10));
    }
    let (u1, _) = allocate_qpw(tau, &eye, &none(), [0.0; 3], &[1.0; 3], &[], 5.0, 5.0);
    assert!((u1[0] - 1.0).abs() <= 1e-10 && (u1[1] - 1.0).abs() <= 1e-10);
    let (ua, _) = allocate_qpw(tau, &eye, &none(), [0.0; 3], &[1.0; 3], &[], 1.0, 100.0);
    let (ub, _) = allocate_qpw(tau, &eye, &none(), [0.0; 3], &[1.0; 3], &[], 7.0, 700.0);
    for i in 0..3 {
        assert!((ua[i] - ub[i]).abs() <= 1e-10);
    }
    let (uc, _) =
        allocate_qpw([2.0, 1.0, 0.3], &eye, &none(), [0.0; 3], &[1.0; 3], &[], 2.0, 2.0);
    let expect = [1.0, 1.0, 0.3];
    for i in 0..3 {
        assert!((uc[i] - expect[i]).abs() <= 1e-10);
    }
}

#[test]
fn test_qpw_four_wheel_unique_optima() {
    let a_rw = skew_four();
    let a = 1.0 / 3.0_f64.sqrt();
    let ones4 = [1.0; 4];
    let tau_diag = [10.0, 10.0, 10.0];
    let (u_d, _) = allocate_qpw(tau_diag, &a_rw, &none(), [0.0; 3], &ones4, &[], 1.0, 100.0);
    for v in &u_d {
        assert!((v - 1.0).abs() <= 1e-10);
    }
    assert!(satisfies_kkt(&qpw_weight(tau_diag, 1.0, 100.0), &a_rw, tau_diag, &u_d, &ones4, 1e-10));
    let tau_face = [4.0, 4.0, 0.0];
    let expect = [1.0, 1.0, -a, 1.0];
    for r in [1.0, 100.0] {
        let (u_f, _) = allocate_qpw(tau_face, &a_rw, &none(), [0.0; 3], &ones4, &[], 1.0, r);
        for i in 0..4 {
            assert!((u_f[i] - expect[i]).abs() <= 1e-10);
        }
        assert!(satisfies_kkt(&qpw_weight(tau_face, 1.0, r), &a_rw, tau_face, &u_f, &ones4, 1e-10));
    }
}

/// One MTQ along x in B = (0, 0, 2e-5), tau = (1, -1, 0) * 1e-5: m = 1 / (1 + r), clipped.
#[test]
fn test_qpw_single_magnetorquer_projection() {
    let a_mtq = DMatrix::from_row_slice(3, 1, &[1.0, 0.0, 0.0]);
    let b = [0.0, 0.0, 2e-5];
    let tau = [1e-5, -1e-5, 0.0];
    for r in [1.0, 100.0] {
        let (u_rw, m) = allocate_qpw(tau, &none(), &a_mtq, b, &[], &[10.0], 1.0, r);
        assert!(u_rw.is_empty());
        assert!((m[0] - 1.0 / (1.0 + r)).abs() <= 1e-12);
    }
    let (_, m_c) = allocate_qpw(tau, &none(), &a_mtq, b, &[], &[0.2], 1.0, 1.0);
    assert!((m_c[0] - 0.2).abs() <= 1e-12);
}

#[test]
fn test_qpw_zero_request_returns_zeros() {
    let eye = DMatrix::identity(3, 3);
    let (u_rw, u_mtq) =
        allocate_qpw([0.0; 3], &eye, &eye, [1e-5, 0.0, 2e-5], &[1.0; 3], &[1.0; 3], 1.0, 100.0);
    assert!(u_rw.iter().chain(u_mtq.iter()).all(|&v| v == 0.0));
}

#[test]
fn test_qpw_kkt_on_random_cases() {
    let eye = DMatrix::<f64>::identity(3, 3);
    let pyr = pyramid();
    let mut rng = Lcg::new(20261208);
    for trial in 0..200 {
        let a_rw = if trial % 2 == 0 { pyr.clone() } else { eye.clone() };
        let n_mtq = trial % 4;
        let a_mtq = DMatrix::from_fn(3, n_mtq, |i, j| if i == j { 1.0 } else { 0.0 });
        let b = [2e-5 * rng.next(), 2e-5 * rng.next(), 2e-5 * rng.next()];
        let rw_max: Vec<f64> = (0..a_rw.ncols()).map(|_| 0.01 * (1.5 + rng.next())).collect();
        let mtq_max = vec![0.5; n_mtq];
        let mag = if trial % 3 == 0 { 0.1 } else { 0.01 };
        let tau = [mag * rng.next(), mag * rng.next(), mag * rng.next()];
        let w_par = 1.0 + 0.5 * rng.next();
        let w_perp = 50.0 * (1.5 + rng.next());
        let (u_rw, u_mtq) = allocate_qpw(tau, &a_rw, &a_mtq, b, &rw_max, &mtq_max, w_par, w_perp);
        let m = torque_columns(&a_rw, &a_mtq, b);
        assert!(
            satisfies_kkt(
                &qpw_weight(tau, w_par, w_perp),
                &m,
                tau,
                &concat(&u_rw, &u_mtq),
                &concat(&rw_max, &mtq_max),
                1e-9
            ),
            "trial {trial}"
        );
    }
}

/// The controller must pass the weight ratio, not its inverse: omega = (-2, -1, 0) gives
/// tau_c = (2, 1, 0), so u = (1, (3 + 2r)/(1 + 4r), 0) with r = perpendicular / parallel.
#[test]
fn test_qpw_controller_step_matches_hand_solution() {
    let omega = [-2.0, -1.0, 0.0];
    for (w_par, w_perp) in [(1.0, 100.0), (2.0, 200.0), (1.0, 10.0), (1.0, 1.0)] {
        let r: f64 = w_perp / w_par;
        let u = controller_step_wheel_torque(
            Arc::new(QPWAllocator::new(w_par, w_perp).unwrap()),
            omega,
            [0.0; 3],
        );
        assert!((u[0] - 1.0).abs() <= 1e-10, "{u:?}");
        assert!((u[1] - (3.0 + 2.0 * r) / (1.0 + 4.0 * r)).abs() <= 1e-10, "{u:?}");
        assert!(u[2].abs() <= 1e-10, "{u:?}");
    }
    let u = controller_step_wheel_torque(Arc::new(QPWAllocator::default()), omega, [0.0; 3]);
    assert!((u[1] - 203.0 / 401.0).abs() <= 1e-10, "{u:?}");
}
