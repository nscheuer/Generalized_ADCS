use std::f64::consts::PI;

use crate::controllers::feedback::{
    mrp_feedback_linearized_step, Feedback, MRPFeedbackLinearized,
};

#[test]
fn test_mrp_feedback_linearized_gain_validation() {
    let fb = MRPFeedbackLinearized::new(0.5, [1.0, 1.2, 1.4]).unwrap();
    let (kp, kd) = fb.to_matrices();
    assert_eq!(kp.len(), 3);
    assert_eq!(kd.len(), 3);
    assert!(MRPFeedbackLinearized::new(f64::NAN, 1.0).is_err());
    assert!(MRPFeedbackLinearized::new(0.5, f64::INFINITY).is_err());
}

#[test]
fn test_mrp_feedback_linearized_step_produces_restoring_torque() {
    let q = [(PI / 6.0).cos(), (PI / 6.0).sin(), 0.0, 0.0];
    let w = [0.0; 3];
    let qd = [1.0, 0.0, 0.0, 0.0];
    let wd = [0.0; 3];
    let inertia = [[0.15, 0.0, 0.0], [0.0, 0.12, 0.0], [0.0, 0.0, 0.08]];
    let eye = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let kp = [[0.5, 0.0, 0.0], [0.0, 0.5, 0.0], [0.0, 0.0, 0.5]];
    let kd = [[1.4, 0.0, 0.0], [0.0, 1.4, 0.0], [0.0, 0.0, 1.4]];
    let tau = mrp_feedback_linearized_step(
        q,
        w,
        qd,
        wd,
        wd,
        wd,
        &[0.0; 3],
        &inertia,
        &inertia,
        &eye,
        &kp,
        &kd,
    );
    assert!(tau[0] > 0.0);
    assert!(tau[1].abs() < 1e-12);
    assert!(tau[2].abs() < 1e-12);
}

#[test]
fn test_identity_damping_and_desired_acceleration() {
    let q = [1.0, 0.0, 0.0, 0.0];
    let eye = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let j = [[0.15, 0.0, 0.0], [0.0, 0.15, 0.0], [0.0, 0.0, 0.15]];
    let kd = [[0.1, 0.0, 0.0], [0.0, 0.2, 0.0], [0.0, 0.0, 0.3]];
    let u = mrp_feedback_linearized_step(
        q,
        [0.1, -0.2, 0.3],
        q,
        [-0.1, 0.25, 0.0],
        [0.05, -0.03, 0.08],
        [0.0, 0.0, 0.004],
        &[0.0; 3],
        &j,
        &j,
        &eye,
        &eye,
        &kd,
    );
    // For spherical inertia the command is J (a_d - Kd (w - w_d)) + feedforward.
    for (actual, expected) in u.iter().zip([0.0045, 0.009, 0.0025]) {
        assert!((actual - expected).abs() < 2e-14);
    }
}

#[test]
fn test_short_way_across_shadow_boundary() {
    let half = 85.0 * PI / 180.0;
    let s = (half / 2.0).tan();
    let eye = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let j = [[0.15, 0.0, 0.0], [0.0, 0.15, 0.0], [0.0, 0.0, 0.15]];
    let kp = [[0.5, 0.0, 0.0], [0.0, 0.5, 0.0], [0.0, 0.0, 0.5]];
    let zero = [0.0; 3];
    let u = mrp_feedback_linearized_step(
        [half.cos(), half.sin(), 0.0, 0.0],
        zero,
        [half.cos(), -half.sin(), 0.0, 0.0],
        zero,
        zero,
        zero,
        &zero,
        &j,
        &j,
        &eye,
        &kp,
        &eye,
    );
    let expected = -0.3 * (1.0 / s - s) / (1.0 + s * s);
    assert!((u[0] - expected).abs() < 2e-14);
    assert!(u[1].abs() < 2e-14 && u[2].abs() < 2e-14);
}
