// Tests index several arrays at once, like the reference formulas.
#![allow(clippy::needless_range_loop)]

use std::collections::BTreeMap;
use std::sync::Arc;

use nalgebra::{Matrix3, Quaternion, UnitQuaternion, Vector3};

use crate::controllers::{
    init_controller_work, prepare_controllers, step_controller, Controller, ControllerTable,
    MagSpin, SensorConfig,
};
use crate::goals::QuaternionGoal;
use crate::state_machine::{ADCSMode, GOAL_QUATERNION};

fn quat_mul(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
    [
        a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
        a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
        a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
        a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
    ]
}

#[test]
fn test_magspin_validation_and_requires_magnetometer() {
    assert!(MagSpin::new([0.0, 0.0, 0.0], 1e-3, 0.26, 0.15, 1e5, None).is_err());
    assert!(MagSpin::new([0.0, 0.0, 1.0], 0.0, 0.26, 0.15, 1e5, None).is_err());
    assert!(MagSpin::new([0.0, 0.0, 1.0], 1e-3, 0.0, 0.15, 1e5, None).is_err());
    assert!(MagSpin::new([0.0, 0.0, 1.0], 1e-3, 0.26, 0.0, 1e5, None).is_err());
    assert!(MagSpin::new([0.0, 0.0, 1.0], 1e-3, 0.26, 0.15, 0.0, None).is_err());
    assert!(MagSpin::new([0.0, 0.0, 1.0], 1e-3, 0.26, 0.15, f64::INFINITY, None).is_ok());

    let magspin = MagSpin::new([0.0, 0.0, 1.0], 7e-4, 0.26, 0.15, 1e5, None).unwrap();
    let q_goal = Arc::new(QuaternionGoal::new([1.0, 0.0, 0.0, 0.0], None).unwrap());
    let mode_res = ADCSMode::new(
        "bad".to_string(),
        Some(q_goal),
        GOAL_QUATERNION,
        [1.0, 0.0, 0.0, 0.0],
        "QuaternionGoal".to_string(),
        Some(Arc::new(magspin)),
        BTreeMap::new(),
        BTreeMap::new(),
    );
    assert!(mode_res.is_err());

    assert!(magspin.validate_sensors(&[]).is_err());
    assert!(magspin.validate_sensors(&["Gyroscope"]).is_err());
    assert!(magspin.validate_sensors(&["Magnetometer"]).is_ok());
}

#[test]
fn test_magspin_stabilizes_spin_and_points_momentum() {
    let magspin: Arc<dyn Controller> = Arc::new(
        MagSpin::new([0.0, 0.0, 1.0], 7.0e-4, 0.26, 0.15, 1e5, None).unwrap(),
    );
    let mut table = ControllerTable::new();
    let idx = table.register(Some(magspin));
    let total_inertia = [[8.3e-3, 0.0, 0.0], [0.0, 8.3e-3, 0.0], [0.0, 0.0, 3.3e-3]];
    let rt = prepare_controllers(
        &[],
        &["Magnetometer"],
        vec![[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        vec![0.2, 0.2, 0.2],
        Some(&mut table),
        None,
        None,
        Some(total_inertia),
        None,
    )
    .unwrap();

    let mut sc = SensorConfig::default();
    sc.code.push(1);
    sc.orientation.push([1.0, 0.0, 0.0, 0.0]);
    sc.enabled.push(true);
    sc.offsets.push(0);

    let mut ctrl_work = init_controller_work();
    let mut wheel_cmd = vec![];
    let mut dipole_cmd = vec![0.0; 3];

    let mut q = [1.0, 0.0, 0.0, 0.0];
    let mut omega = [0.15, -0.15, 0.15];
    // Target inertial vector along +X (achieved via 90-deg rotation about Y so body +Z -> +X)
    let angle = std::f64::consts::FRAC_PI_4;
    let q_goal = [angle.cos(), 0.0, angle.sin(), 0.0];
    let w_goal = [f64::NAN; 3];

    let inertia = Matrix3::from_diagonal(&Vector3::new(8.3e-3, 8.3e-3, 3.3e-3));
    let inv_inertia = inertia.try_inverse().unwrap();
    let h0 = inertia * Vector3::new(omega[0], omega[1], omega[2]);
    let e_ss0 = (Vector3::new(0.0, 0.0, 1.0) - h0 / 7.0e-4).norm();

    let dt_dyn = 0.25;
    let ctrl_every = 2;
    let dt_ctrl = dt_dyn * ctrl_every as f64;
    let n_steps = 14400; // 3600 s
    let orbit_rate = 0.0011;
    let mut any_nonzero = false;

    for step_i in 0..n_steps {
        let t = step_i as f64 * dt_dyn;
        let phase = orbit_rate * t;
        let b_inertial = Vector3::new(
            2.5e-5 * (2.0 * phase).cos(),
            2.0e-5 * (2.0 * phase).sin(),
            2.5e-5 * phase.sin(),
        );
        let uq = UnitQuaternion::from_quaternion(Quaternion::new(q[0], q[1], q[2], q[3]));
        let b_body_v = uq.transform_vector(&b_inertial);
        if step_i % ctrl_every == 0 {
            let readings = [b_body_v[0], b_body_v[1], b_body_v[2]];
            step_controller(
                idx,
                dt_ctrl,
                q,
                omega,
                q_goal,
                w_goal,
                &[],
                &readings,
                &sc,
                &rt,
                &mut ctrl_work,
                &mut wheel_cmd,
                &mut dipole_cmd,
            )
            .unwrap();
            if dipole_cmd.iter().any(|&v| v.abs() > 0.0) {
                any_nonzero = true;
            }
        }

        let m = Vector3::new(dipole_cmd[0], dipole_cmd[1], dipole_cmd[2]);
        let torque = m.cross(&b_body_v);
        let deriv = |q_s: [f64; 4], w_s: [f64; 3]| -> ([f64; 4], [f64; 3]) {
            let w_v = Vector3::new(w_s[0], w_s[1], w_s[2]);
            let wdot = inv_inertia * (torque - w_v.cross(&(inertia * w_v)));
            let dq = quat_mul([0.0, -w_s[0], -w_s[1], -w_s[2]], q_s);
            (
                [0.5 * dq[0], 0.5 * dq[1], 0.5 * dq[2], 0.5 * dq[3]],
                [wdot[0], wdot[1], wdot[2]],
            )
        };
        let (k1q, k1w) = deriv(q, omega);
        let (k2q, k2w) = deriv(
            [
                q[0] + 0.5 * dt_dyn * k1q[0],
                q[1] + 0.5 * dt_dyn * k1q[1],
                q[2] + 0.5 * dt_dyn * k1q[2],
                q[3] + 0.5 * dt_dyn * k1q[3],
            ],
            [
                omega[0] + 0.5 * dt_dyn * k1w[0],
                omega[1] + 0.5 * dt_dyn * k1w[1],
                omega[2] + 0.5 * dt_dyn * k1w[2],
            ],
        );
        let (k3q, k3w) = deriv(
            [
                q[0] + 0.5 * dt_dyn * k2q[0],
                q[1] + 0.5 * dt_dyn * k2q[1],
                q[2] + 0.5 * dt_dyn * k2q[2],
                q[3] + 0.5 * dt_dyn * k2q[3],
            ],
            [
                omega[0] + 0.5 * dt_dyn * k2w[0],
                omega[1] + 0.5 * dt_dyn * k2w[1],
                omega[2] + 0.5 * dt_dyn * k2w[2],
            ],
        );
        let (k4q, k4w) = deriv(
            [
                q[0] + dt_dyn * k3q[0],
                q[1] + dt_dyn * k3q[1],
                q[2] + dt_dyn * k3q[2],
                q[3] + dt_dyn * k3q[3],
            ],
            [
                omega[0] + dt_dyn * k3w[0],
                omega[1] + dt_dyn * k3w[1],
                omega[2] + dt_dyn * k3w[2],
            ],
        );
        for i in 0..3 {
            omega[i] += (dt_dyn / 6.0) * (k1w[i] + 2.0 * k2w[i] + 2.0 * k3w[i] + k4w[i]);
        }
        for i in 0..4 {
            q[i] += (dt_dyn / 6.0) * (k1q[i] + 2.0 * k2q[i] + 2.0 * k3q[i] + k4q[i]);
        }
        let qn = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
        for i in 0..4 {
            q[i] /= qn;
        }
    }

    assert!(any_nonzero);
    let h1 = inertia * Vector3::new(omega[0], omega[1], omega[2]);
    let e_ss1 = (Vector3::new(0.0, 0.0, 1.0) - h1 / 7.0e-4).norm();
    assert!(
        e_ss1 < e_ss0,
        "expected e_ss1 ({e_ss1}) < e_ss0 ({e_ss0})"
    );
}
