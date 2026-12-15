use std::f64::consts::PI;

use crate::controllers::feedback::{
    quaternion_pd_step, Feedback, QuaternionPD, FB_QUATERNION_PD,
};

#[test]
fn test_quaternion_pd_gain_validation() {
    let fb = QuaternionPD::new(0.5, [1.0, 1.2, 1.4]).unwrap();
    assert_eq!(fb.kind(), FB_QUATERNION_PD);
    let (kp, kd) = fb.to_matrices();
    assert_eq!(kp.len(), 3);
    assert_eq!(kd.len(), 3);
    assert!(QuaternionPD::new(0.0, 1.0).is_err());
    assert!(QuaternionPD::new(0.5, -0.1).is_err());
}

#[test]
fn test_quaternion_pd_step_restoring_and_gyroscopic_torque() {
    let q = [(PI / 6.0).cos(), (PI / 6.0).sin(), 0.0, 0.0];
    let w = [0.1, -0.2, 0.3];
    let qd = [1.0, 0.0, 0.0, 0.0];
    let wd = [0.05, 0.0, -0.1];
    let ff = [0.01, -0.02, 0.03];
    let wheel_momenta = [0.02, -0.01, 0.04];
    let inertia = [[0.15, 0.0, 0.0], [0.0, 0.12, 0.0], [0.0, 0.0, 0.08]];
    let eye = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let kp = [[0.5, 0.0, 0.0], [0.0, 0.5, 0.0], [0.0, 0.0, 0.5]];
    let kd = [[1.0, 0.0, 0.0], [0.0, 1.2, 0.0], [0.0, 0.0, 1.4]];

    let tau = quaternion_pd_step(
        q,
        w,
        qd,
        wd,
        ff,
        &wheel_momenta,
        &inertia,
        &eye,
        &kp,
        &kd,
    );

    let q_e = [-(PI / 6.0).sin(), 0.0, 0.0];
    let h_tot = [
        inertia[0][0] * w[0] + wheel_momenta[0],
        inertia[1][1] * w[1] + wheel_momenta[1],
        inertia[2][2] * w[2] + wheel_momenta[2],
    ];
    let gyro = [
        w[1] * h_tot[2] - w[2] * h_tot[1],
        w[2] * h_tot[0] - w[0] * h_tot[2],
        w[0] * h_tot[1] - w[1] * h_tot[0],
    ];
    let expected = [
        -kp[0][0] * q_e[0] - kd[0][0] * (w[0] - wd[0]) + gyro[0] + ff[0],
        -kp[1][1] * q_e[1] - kd[1][1] * (w[1] - wd[1]) + gyro[1] + ff[1],
        -kp[2][2] * q_e[2] - kd[2][2] * (w[2] - wd[2]) + gyro[2] + ff[2],
    ];
    for i in 0..3 {
        assert!((tau[i] - expected[i]).abs() < 1e-12);
    }
}

#[test]
fn test_quaternion_pd_step_shortest_path_sign_flip() {
    let q = [(PI / 6.0).cos(), (PI / 6.0).sin(), 0.0, 0.0];
    let qd_pos = [1.0, 0.0, 0.0, 0.0];
    let qd_neg = [-1.0, 0.0, 0.0, 0.0];
    let w = [0.0; 3];
    let inertia = [[0.15, 0.0, 0.0], [0.0, 0.12, 0.0], [0.0, 0.0, 0.08]];
    let eye = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let kp = [[0.5, 0.0, 0.0], [0.0, 0.5, 0.0], [0.0, 0.0, 0.5]];
    let kd = [[1.4, 0.0, 0.0], [0.0, 1.4, 0.0], [0.0, 0.0, 1.4]];

    let tau_pos = quaternion_pd_step(q, w, qd_pos, w, w, &[0.0; 3], &inertia, &eye, &kp, &kd);
    let tau_neg = quaternion_pd_step(q, w, qd_neg, w, w, &[0.0; 3], &inertia, &eye, &kp, &kd);

    assert!(tau_pos[0] > 0.0);
    assert!(tau_pos[1].abs() < 1e-12);
    assert!(tau_pos[2].abs() < 1e-12);
    for i in 0..3 {
        assert!((tau_pos[i] - tau_neg[i]).abs() < 1e-12);
    }
}

#[test]
fn test_noncommuting_quarter_turns_and_target_sign() {
    let c = std::f64::consts::FRAC_1_SQRT_2;
    let eye = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let kp = [[0.8, 0.0, 0.0], [0.0, 0.4, 0.0], [0.0, 0.0, 0.6]];
    // Rotating from x to y gives vector part (-1, 1, 1)/2.0
    for s in [-c, c] {
        let u = quaternion_pd_step(
            [c, c, 0.0, 0.0],
            [0.0; 3],
            [s, 0.0, s, 0.0],
            [0.0; 3],
            [0.0; 3],
            &[0.0; 3],
            &eye,
            &eye,
            &kp,
            &eye,
        );
        for (actual, expected) in u.iter().zip([0.4, -0.2, -0.3]) {
            assert!((actual - expected).abs() < 2e-14);
        }
    }
}

#[test]
fn invalid_attitude_never_produces_a_finite_pd_command() {
    use crate::controllers::feedback::quaternionpd::try_quaternion_pd_step;

    let eye = [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]];
    let zero = [0.; 3];
    let target = [1., 0., 0., 0.];
    for value in [0., f64::NAN, f64::INFINITY, 1e200] {
        let q = [value, value, 0., 0.];
        let checked = try_quaternion_pd_step(
            q, zero, target, zero, zero, &[], &eye, &[], &eye, &eye,
        );
        assert!(checked.is_err());
        let command = quaternion_pd_step(q, zero, target, zero, zero, &[], &eye, &[], &eye, &eye);
        assert!(command.iter().all(|x| x.is_nan()));
    }
}
