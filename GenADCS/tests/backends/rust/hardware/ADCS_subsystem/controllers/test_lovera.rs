// Tests index several arrays at once, like the reference formulas.
#![allow(clippy::needless_range_loop)]

use std::sync::Arc;

use nalgebra::{Matrix3, Quaternion, UnitQuaternion, Vector3};

use crate::controllers::{
    init_controller_work, prepare_controllers, step_controller, Controller, ControllerTable,
    GainInput, Lovera, SensorConfig,
};

fn quat_mul(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
    [
        a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
        a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
        a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
        a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
    ]
}

fn attitude_angle(q: [f64; 4]) -> f64 {
    2.0 * q[0].abs().clamp(0.0, 1.0).acos()
}

#[test]
fn test_lovera_validation_and_requires_magnetometer() {
    assert!(Lovera::new(GainInput::Scalar(f64::NAN), GainInput::Scalar(1.0), 1.0).is_err());
    assert!(Lovera::new(
        GainInput::Scalar(1.0),
        GainInput::Scalar(f64::INFINITY),
        1.0
    )
    .is_err());
    assert!(Lovera::new(GainInput::Scalar(1.0), GainInput::Scalar(1.0), 0.0).is_err());
    assert!(Lovera::new(GainInput::Scalar(1.0), GainInput::Scalar(1.0), f64::NAN).is_err());

    let lovera = Lovera::new(GainInput::Scalar(0.05), GainInput::Scalar(0.2), 1.0).unwrap();
    assert!(lovera.validate_sensors(&[]).is_err());
    assert!(lovera.validate_sensors(&["Gyroscope"]).is_err());
    assert!(lovera.validate_sensors(&["Magnetometer"]).is_ok());
}

#[test]
fn test_lovera_reduces_attitude_error_in_inclined_orbit() {
    let lovera: Arc<dyn Controller> = Arc::new(
        Lovera::new(GainInput::Scalar(4e-4), GainInput::Scalar(2e-2), 0.05).unwrap(),
    );
    let mut table = ControllerTable::new();
    let idx = table.register(Some(lovera));
    let rt = prepare_controllers(
        &[],
        &["Magnetometer"],
        vec![[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        vec![1.0, 1.0, 1.0],
        Some(&mut table),
        None,
        None,
        None,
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

    let mut q = [0.25_f64.cos(), 0.25_f64.sin(), 0.0, 0.0];
    let initial_err = attitude_angle(q);
    let mut omega = [0.0005, -0.0005, 0.0005];
    let q_goal = [1.0, 0.0, 0.0, 0.0];
    let w_goal = [0.0, 0.0, 0.0];

    let inertia = Matrix3::from_diagonal(&Vector3::new(0.15, 0.12, 0.08));
    let inv_inertia = inertia.try_inverse().unwrap();
    let dt_dyn = 0.5;
    let ctrl_every = 4;
    let dt_ctrl = dt_dyn * ctrl_every as f64;
    let n_steps = 7200;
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
        let w_v = Vector3::new(omega[0], omega[1], omega[2]);
        let torque = m.cross(&b_body_v);
        let wdot = inv_inertia * (torque - w_v.cross(&(inertia * w_v)));
        omega = [
            omega[0] + dt_dyn * wdot[0],
            omega[1] + dt_dyn * wdot[1],
            omega[2] + dt_dyn * wdot[2],
        ];
        let dq = quat_mul([0.0, -omega[0], -omega[1], -omega[2]], q);
        for i in 0..4 {
            q[i] += 0.5 * dt_dyn * dq[i];
        }
        let qn = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
        for i in 0..4 {
            q[i] /= qn;
        }
    }

    assert!(any_nonzero);
    let final_err = attitude_angle(q);
    assert!(
        final_err < initial_err,
        "expected final_err ({final_err}) < initial_err ({initial_err})"
    );
}
