//! Native tests for QPGAllocator and allocate_qpg. Expected values are solved by hand from the
//! weighted problem or checked with its KKT conditions.

// Command checks use 1e-10: allocate_qp's least-effort term (1e-12 in units of
// the largest actuator torque) moves an optimum by up to about 5e-11 here.

use std::sync::Arc;

use nalgebra::DMatrix;

use super::weighted_qp_kkt::{
    concat, pyramid, qpg_weight, satisfies_kkt, skew_four, torque_columns, Lcg,
};
use crate::controllers::allocator::{allocate_qpg, Allocator, QPGAllocator, ALLOC_QPG};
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

const S2: f64 = std::f64::consts::FRAC_1_SQRT_2;
const OMEGA_XY: [f64; 3] = [S2, S2, 0.0];

#[test]
fn test_qpg_allocator_kind_and_validation() {
    assert_eq!(ALLOC_QPG, 5);
    let alloc = QPGAllocator::new(0.1).unwrap();
    assert_eq!(alloc.kind(), ALLOC_QPG);
    assert_eq!(alloc.gamma, 0.1);
    assert_eq!(alloc.to_params(), vec![0.1]);
    assert_eq!(QPGAllocator::new(-0.5).unwrap().gamma, -0.5);
    assert!(QPGAllocator::new(f64::NAN).is_err());
    assert!(QPGAllocator::new(f64::INFINITY).is_err());
}

#[test]
fn test_qpg_unsaturated_three_wheels_tracks_request() {
    let eye = DMatrix::identity(3, 3);
    let tau = [0.3, -0.2, 0.5];
    for gamma in [0.0, 0.1, 3.0] {
        let (u, _) = allocate_qpg(tau, &eye, &none(), [0.0; 3], &[1.0; 3], &[], OMEGA_XY, gamma);
        for i in 0..3 {
            assert!((u[i] - tau[i]).abs() <= 1e-10);
        }
    }
}

/// Identity axes, u_max = 1, tau = (2, 0, 0), omega along (1, 1, 0):
/// u = (1, y, 0), y = c / (2 + c), c = 2 gamma + gamma^2.
#[test]
fn test_qpg_hand_solved_saturation_and_weight_direction() {
    let eye = DMatrix::identity(3, 3);
    let tau = [2.0, 0.0, 0.0];
    let omega3 = [3.0 * S2, 3.0 * S2, 0.0];
    let mut prev = 1e9;
    for gamma in [0.0, 0.1, 1.0, 10.0] {
        let (u, _) = allocate_qpg(tau, &eye, &none(), [0.0; 3], &[1.0; 3], &[], omega3, gamma);
        let c = 2.0 * gamma + gamma * gamma;
        let y = c / (2.0 + c);
        assert!((u[0] - 1.0).abs() <= 1e-10);
        assert!((u[1] - y).abs() <= 1e-10, "gamma={gamma}: {} vs {y}", u[1]);
        assert!(u[2].abs() <= 1e-10);
        if gamma > 0.0 {
            assert!(u[1] > 0.0);
        }
        let spin_residual = (S2 * (u[0] - tau[0]) + S2 * (u[1] - tau[1])).abs();
        assert!(spin_residual < prev);
        prev = spin_residual;
        let m = torque_columns(&eye, &none(), [0.0; 3]);
        assert!(satisfies_kkt(&qpg_weight(OMEGA_XY, gamma), &m, tau, &u, &[1.0; 3], 1e-10));
    }
    let (u0, _) = allocate_qpg(tau, &eye, &none(), [0.0; 3], &[1.0; 3], &[], [0.0; 3], 5.0);
    let (ug, _) = allocate_qpg(tau, &eye, &none(), [0.0; 3], &[1.0; 3], &[], OMEGA_XY, 0.0);
    for u in [u0, ug] {
        assert!((u[0] - 1.0).abs() <= 1e-10 && u[1].abs() <= 1e-10 && u[2].abs() <= 1e-10);
    }
}

#[test]
fn test_qpg_four_wheel_unique_optima() {
    let a_rw = skew_four();
    let a = 1.0 / 3.0_f64.sqrt();
    let ones4 = [1.0; 4];
    let tau_diag = [10.0, 10.0, 10.0];
    let omega_perp = [1.0, -1.0, 0.0];
    let (u_d, _) = allocate_qpg(tau_diag, &a_rw, &none(), [0.0; 3], &ones4, &[], omega_perp, 2.0);
    for v in &u_d {
        assert!((v - 1.0).abs() <= 1e-10);
    }
    assert!(satisfies_kkt(&qpg_weight(omega_perp, 2.0), &a_rw, tau_diag, &u_d, &ones4, 1e-10));
    let tau_face = [4.0, 4.0, 0.0];
    let expect = [1.0, 1.0, -a, 1.0];
    for om in [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]] {
        let (u_f, _) = allocate_qpg(tau_face, &a_rw, &none(), [0.0; 3], &ones4, &[], om, 1.5);
        for i in 0..4 {
            assert!((u_f[i] - expect[i]).abs() <= 1e-10);
        }
        assert!(satisfies_kkt(&qpg_weight(om, 1.5), &a_rw, tau_face, &u_f, &ones4, 1e-10));
    }
}

/// One MTQ along x in B = (0, 0, 2e-5), tau = (1, -1, 0) * 1e-5, omega along (1, 1, 0):
/// m = 1 / (2 + c), c = 2 gamma + gamma^2.
#[test]
fn test_qpg_single_magnetorquer_projection() {
    let a_mtq = DMatrix::from_row_slice(3, 1, &[1.0, 0.0, 0.0]);
    let b = [0.0, 0.0, 2e-5];
    let tau = [1e-5, -1e-5, 0.0];
    for gamma in [0.0, 1.0] {
        let (_, m) = allocate_qpg(tau, &none(), &a_mtq, b, &[], &[10.0], OMEGA_XY, gamma);
        let c = 2.0 * gamma + gamma * gamma;
        assert!((m[0] - 1.0 / (2.0 + c)).abs() <= 1e-12);
    }
    let (_, m_c) = allocate_qpg(tau, &none(), &a_mtq, b, &[], &[0.1], OMEGA_XY, 0.0);
    assert!((m_c[0] - 0.1).abs() <= 1e-12);
}

#[test]
fn test_qpg_zero_request_returns_zeros() {
    let eye = DMatrix::identity(3, 3);
    let (u_rw, u_mtq) =
        allocate_qpg([0.0; 3], &eye, &eye, [1e-5, 0.0, 2e-5], &[1.0; 3], &[1.0; 3], OMEGA_XY, 0.1);
    assert!(u_rw.iter().chain(u_mtq.iter()).all(|&v| v == 0.0));
}

#[test]
fn test_qpg_kkt_on_random_cases() {
    let eye = DMatrix::<f64>::identity(3, 3);
    let pyr = pyramid();
    let mut rng = Lcg::new(8122026);
    for trial in 0..200 {
        let a_rw = if trial % 2 == 0 { pyr.clone() } else { eye.clone() };
        let n_mtq = trial % 4;
        let a_mtq = DMatrix::from_fn(3, n_mtq, |i, j| if i == j { 1.0 } else { 0.0 });
        let b = [2e-5 * rng.next(), 2e-5 * rng.next(), 2e-5 * rng.next()];
        let rw_max: Vec<f64> = (0..a_rw.ncols()).map(|_| 0.01 * (1.5 + rng.next())).collect();
        let mtq_max = vec![0.5; n_mtq];
        let mag = if trial % 3 == 0 { 0.1 } else { 0.01 };
        let tau = [mag * rng.next(), mag * rng.next(), mag * rng.next()];
        let omega = [rng.next(), rng.next(), rng.next()];
        let gamma = 2.5 + 2.0 * rng.next();
        let (u_rw, u_mtq) = allocate_qpg(tau, &a_rw, &a_mtq, b, &rw_max, &mtq_max, omega, gamma);
        let m = torque_columns(&a_rw, &a_mtq, b);
        assert!(
            satisfies_kkt(
                &qpg_weight(omega, gamma),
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

/// QPG must weight along the body rate, not the rate error: omega = (-1, -1, 0) and goal rate
/// (1, -1, 0) give tau_c = (2, 0, 0); the rate error is parallel to tau_c and would give
/// u_y = 0. Expected u = (1, c/(2 + c), 0) with c = 2 gamma + gamma^2.
#[test]
fn test_qpg_controller_step_matches_hand_solution() {
    let omega = [-1.0, -1.0, 0.0];
    let w_goal = [1.0, -1.0, 0.0];
    for gamma in [1.0_f64, 3.0, 0.5] {
        let c = 2.0 * gamma + gamma * gamma;
        let u = controller_step_wheel_torque(
            Arc::new(QPGAllocator::new(gamma).unwrap()),
            omega,
            w_goal,
        );
        assert!((u[0] - 1.0).abs() <= 1e-10, "{u:?}");
        assert!((u[1] - c / (2.0 + c)).abs() <= 1e-10, "{u:?}");
        assert!(u[2].abs() <= 1e-10, "{u:?}");
    }
}

#[test]
fn test_qpg_singular_projection() {
    let spin = [0.01_f64, 0.02, 0.03];
    let norm = spin.iter().map(|x| x * x).sum::<f64>().sqrt();
    let empty = DMatrix::zeros(3, 0);
    let mut axis = DMatrix::from_column_slice(3, 1, &spin) / norm;
    let (wheel, _) = allocate_qpg(
        [1e-7, 0., 0.], &axis, &empty, [0.; 3], &[0.01], &[], spin, -1.,
    );
    assert_eq!(wheel[0], 0.);
    // The coil axis is transverse but its torque is parallel to the spin.
    axis = DMatrix::from_column_slice(3, 1, &[1., 0., 0.]);
    let (_, coil) = allocate_qpg(
        [0., 1e-9, -1e-9], &empty, &axis, [0., 3e-5, -2e-5],
        &[], &[1.], [0., 0.02, 0.03], -1.,
    );
    assert_eq!(coil[0], 0.);
    axis[(1, 0)] = 1e-10;
    let (small, _) = allocate_qpg(
        [0., 4e-13, 0.], &axis, &empty, [0.; 3], &[0.01], &[], [1., 0., 0.], -1.,
    );
    assert!((small[0] - 0.004).abs() < 1e-12);
}
