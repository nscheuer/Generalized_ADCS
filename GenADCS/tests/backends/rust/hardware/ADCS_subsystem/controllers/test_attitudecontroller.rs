// Tests index several arrays at once, like the reference formulas.
#![allow(clippy::needless_range_loop)]

use std::f64::consts::PI;
use std::sync::Arc;

use nalgebra::{Matrix3, Vector3};

use crate::controllers::{
    init_controller_work, prepare_controllers, step_controller, validate_desaturation_targets,
    AttitudeController, ControllerTable, HoganSchaubManagement, L2Allocator, LInfinityAllocator,
    MRPFeedbackLinearized, NoDesaturation, Passthrough, SensorConfig,
};

fn quat_mul(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
    [
        a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
        a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
        a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
        a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
    ]
}

fn rk4_step(
    q: &mut [f64; 4],
    omega: &mut [f64; 3],
    wheel_h: &mut [f64],
    wheel_cmd: &[f64],
    wheel_axes: &[[f64; 3]],
    inertia: &Matrix3<f64>,
    inv_bus: &Matrix3<f64>,
    dt: f64,
) {
    let mut tau_rw = Vector3::zeros();
    for (ax, &cmd) in wheel_axes.iter().zip(wheel_cmd.iter()) {
        tau_rw += Vector3::new(ax[0], ax[1], ax[2]) * cmd;
    }

    let rhs = |qs: [f64; 4], ws: [f64; 3], hs: &[f64]| -> ([f64; 4], Vector3<f64>, Vec<f64>) {
        let dq = quat_mul([0.0, -ws[0], -ws[1], -ws[2]], qs);
        let qdot = [0.5 * dq[0], 0.5 * dq[1], 0.5 * dq[2], 0.5 * dq[3]];
        let wv = Vector3::new(ws[0], ws[1], ws[2]);
        let mut h_tot = inertia * wv;
        for (ax, &h) in wheel_axes.iter().zip(hs.iter()) {
            h_tot += Vector3::new(ax[0], ax[1], ax[2]) * h;
        }
        let wdot = inv_bus * (tau_rw - wv.cross(&h_tot));
        let hdot: Vec<f64> = wheel_cmd.iter().map(|&c| -c).collect();
        (qdot, wdot, hdot)
    };

    let (k1q, k1w, k1h) = rhs(*q, *omega, wheel_h);
    let q2 = [
        q[0] + 0.5 * dt * k1q[0],
        q[1] + 0.5 * dt * k1q[1],
        q[2] + 0.5 * dt * k1q[2],
        q[3] + 0.5 * dt * k1q[3],
    ];
    let w2 = [
        omega[0] + 0.5 * dt * k1w[0],
        omega[1] + 0.5 * dt * k1w[1],
        omega[2] + 0.5 * dt * k1w[2],
    ];
    let h2: Vec<f64> = wheel_h
        .iter()
        .zip(&k1h)
        .map(|(h, k)| h + 0.5 * dt * k)
        .collect();
    let (k2q, k2w, k2h) = rhs(q2, w2, &h2);

    let q3 = [
        q[0] + 0.5 * dt * k2q[0],
        q[1] + 0.5 * dt * k2q[1],
        q[2] + 0.5 * dt * k2q[2],
        q[3] + 0.5 * dt * k2q[3],
    ];
    let w3 = [
        omega[0] + 0.5 * dt * k2w[0],
        omega[1] + 0.5 * dt * k2w[1],
        omega[2] + 0.5 * dt * k2w[2],
    ];
    let h3: Vec<f64> = wheel_h
        .iter()
        .zip(&k2h)
        .map(|(h, k)| h + 0.5 * dt * k)
        .collect();
    let (k3q, k3w, k3h) = rhs(q3, w3, &h3);

    let q4 = [
        q[0] + dt * k3q[0],
        q[1] + dt * k3q[1],
        q[2] + dt * k3q[2],
        q[3] + dt * k3q[3],
    ];
    let w4 = [
        omega[0] + dt * k3w[0],
        omega[1] + dt * k3w[1],
        omega[2] + dt * k3w[2],
    ];
    let h4: Vec<f64> = wheel_h
        .iter()
        .zip(&k3h)
        .map(|(h, k)| h + dt * k)
        .collect();
    let (k4q, k4w, k4h) = rhs(q4, w4, &h4);

    for i in 0..4 {
        q[i] += (dt / 6.0) * (k1q[i] + 2.0 * k2q[i] + 2.0 * k3q[i] + k4q[i]);
    }
    let qn = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    for i in 0..4 {
        q[i] /= qn;
    }
    for i in 0..3 {
        omega[i] += (dt / 6.0) * (k1w[i] + 2.0 * k2w[i] + 2.0 * k3w[i] + k4w[i]);
    }
    for i in 0..wheel_h.len() {
        wheel_h[i] += (dt / 6.0) * (k1h[i] + 2.0 * k2h[i] + 2.0 * k3h[i] + k4h[i]);
    }
}

#[test]
fn test_attitude_controller_tracks_quaternion_goal() {
    let inertia_arr = [[0.15, 0.0, 0.0], [0.0, 0.12, 0.0], [0.0, 0.0, 0.08]];
    let inertia = Matrix3::from_diagonal(&Vector3::new(0.15, 0.12, 0.08));
    let inv_bus = inertia.try_inverse().unwrap();
    let wheel_axes = vec![[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let wheel_max = vec![0.2, 0.2, 0.2];

    let ctrl = AttitudeController::new(
        Arc::new(MRPFeedbackLinearized::new(0.5, 1.4).unwrap()),
        Some(Arc::new(Passthrough)),
        Some(Arc::new(L2Allocator)),
        Some(Arc::new(NoDesaturation)),
    );

    let mut table = ControllerTable::new();
    let idx = table.register_attitude(ctrl);
    let rt = prepare_controllers(
        &[],
        &[],
        vec![],
        vec![],
        Some(&mut table),
        Some(wheel_axes.clone()),
        Some(wheel_max),
        Some(inertia_arr),
        Some(inertia_arr),
    )
    .unwrap();

    let mut q = [(PI / 6.0).cos(), (PI / 6.0).sin(), 0.0, 0.0];
    let mut omega = [0.05, -0.04, 0.03];
    let mut wheel_h = vec![0.0; 3];
    let target_q = [1.0, 0.0, 0.0, 0.0];
    let target_w = [0.0, 0.0, 0.0];

    let sc = SensorConfig::default();
    let mut ctrl_work = init_controller_work();
    let mut wheel_cmd = vec![0.0; 3];
    let mut dipole_cmd = vec![];
    let dt = 0.05;

    for _ in 0..400 {
        step_controller(
            idx,
            dt,
            q,
            omega,
            target_q,
            target_w,
            &wheel_h,
            &[],
            &sc,
            &rt,
            &mut ctrl_work,
            &mut wheel_cmd,
            &mut dipole_cmd,
        )
        .unwrap();
        rk4_step(
            &mut q,
            &mut omega,
            &mut wheel_h,
            &wheel_cmd,
            &wheel_axes,
            &inertia,
            &inv_bus,
            dt,
        );
    }

    let dot = q[0] * target_q[0] + q[1] * target_q[1] + q[2] * target_q[2] + q[3] * target_q[3];
    let w_norm = (omega[0] * omega[0] + omega[1] * omega[1] + omega[2] * omega[2]).sqrt();
    assert!(dot.abs() > 0.999);
    assert!(w_norm < 1e-3);
}

#[test]
fn test_attitude_controller_4_wheels_linfinity_and_hogan_schaub() {
    let s3 = 1.0 / 3.0_f64.sqrt();
    let wheel_axes = vec![
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [s3, s3, s3],
    ];
    let wheel_max = vec![0.2; 4];
    let inertia_arr = [[0.15, 0.0, 0.0], [0.0, 0.12, 0.0], [0.0, 0.0, 0.08]];
    let inertia = Matrix3::from_diagonal(&Vector3::new(0.15, 0.12, 0.08));
    let inv_bus = inertia.try_inverse().unwrap();

    let ctrl = AttitudeController::new(
        Arc::new(MRPFeedbackLinearized::new(0.5, 1.4).unwrap()),
        Some(Arc::new(Passthrough)),
        Some(Arc::new(LInfinityAllocator)),
        Some(Arc::new(HoganSchaubManagement::new(0.5, 0.0, 0.0).unwrap())),
    );

    let mut table = ControllerTable::new();
    let idx = table.register_attitude(ctrl);
    let rt = prepare_controllers(
        &[],
        &[],
        vec![],
        vec![],
        Some(&mut table),
        Some(wheel_axes.clone()),
        Some(wheel_max),
        Some(inertia_arr),
        Some(inertia_arr),
    )
    .unwrap();

    let mut wheel_h: Vec<f64> = (0..4).map(|i| 0.4 * rt.null_basis[(i, 0)]).collect();
    let h0_norm = wheel_h.iter().map(|h| h * h).sum::<f64>().sqrt();
    let mut q = [1.0, 0.0, 0.0, 0.0];
    let mut omega = [0.0; 3];

    let sc = SensorConfig::default();
    let mut ctrl_work = init_controller_work();
    let mut wheel_cmd = vec![0.0; 4];
    let mut dipole_cmd = vec![];
    let dt = 0.05;

    for _ in 0..300 {
        step_controller(
            idx,
            dt,
            q,
            omega,
            [1.0, 0.0, 0.0, 0.0],
            [0.0; 3],
            &wheel_h,
            &[],
            &sc,
            &rt,
            &mut ctrl_work,
            &mut wheel_cmd,
            &mut dipole_cmd,
        )
        .unwrap();
        rk4_step(
            &mut q,
            &mut omega,
            &mut wheel_h,
            &wheel_cmd,
            &wheel_axes,
            &inertia,
            &inv_bus,
            dt,
        );
    }

    let h_final_norm = wheel_h.iter().map(|h| h * h).sum::<f64>().sqrt();
    assert!(h_final_norm < 0.05 * h0_norm);
}

#[test]
fn test_mtq_pinv_and_rw_null_basis_generalizability() {
    use crate::controllers::{allocate_dipoles, sync_actuator_enable};

    let s3 = 1.0 / 3.0_f64.sqrt();
    let mtq_axes = vec![[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [s3, s3, s3]];
    let base_mtq_max = vec![10.0; 4];

    let wheel_axes = vec![
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [s3, s3, s3],
        [s3, -s3, s3],
    ];
    let base_rw_max = vec![0.2; 5];

    let ctrl = AttitudeController::new(
        Arc::new(MRPFeedbackLinearized::new(0.5, 1.4).unwrap()),
        Some(Arc::new(Passthrough)),
        Some(Arc::new(LInfinityAllocator)),
        Some(Arc::new(HoganSchaubManagement::new(0.5, 0.0, 0.0).unwrap())),
    );
    let mut table = ControllerTable::new();
    let idx = table.register_attitude(ctrl);
    let mut rt = prepare_controllers(
        &[],
        &[],
        mtq_axes.clone(),
        base_mtq_max.clone(),
        Some(&mut table),
        Some(wheel_axes.clone()),
        Some(base_rw_max.clone()),
        None,
        None,
    )
    .unwrap();

    assert_eq!(rt.mtq_pinv.nrows(), 4);
    assert_eq!(rt.mtq_pinv.ncols(), 3);
    let desired = [1.2, -0.7, 0.5];
    let mut dipole_cmd = vec![0.0; 4];
    allocate_dipoles(desired, &rt.mtq_pinv, &rt.mtq_max_dipole, &mut dipole_cmd);
    let mut realized = [0.0; 3];
    for (ax, &c) in mtq_axes.iter().zip(dipole_cmd.iter()) {
        for r in 0..3 {
            realized[r] += ax[r] * c;
        }
    }
    for r in 0..3 {
        assert!((realized[r] - desired[r]).abs() < 1e-12);
    }

    assert_eq!(rt.null_basis.nrows(), 5);
    assert_eq!(rt.null_basis.ncols(), 5);
    assert_eq!(rt.null_dim, 2);
    let nb = rt.null_basis.columns(0, rt.null_dim);
    for c in 0..2 {
        for r in 0..3 {
            let dot: f64 = (0..5).map(|w| wheel_axes[w][r] * nb[(w, c)]).sum();
            assert!(dot.abs() < 1e-12);
        }
    }

    let mut rw_en = vec![true, false, true, false, true];
    let mtq_en = vec![true, true, true, false];
    let mut rw_cmd = vec![1.0; 5];
    sync_actuator_enable(
        &rw_en,
        &mtq_en,
        &base_rw_max,
        &base_mtq_max,
        &mut rt,
        &mut rw_cmd,
        &mut dipole_cmd,
    );
    assert_eq!(rw_cmd[1], 0.0);
    assert_eq!(rw_cmd[3], 0.0);
    assert_eq!(dipole_cmd[3], 0.0);
    assert_eq!(rt.null_dim, 0);

    let sc = SensorConfig::default();
    let mut ctrl_work = init_controller_work();
    let output = step_controller(
        idx,
        0.05,
        [0.1_f64.cos(), 0.1_f64.sin(), 0.0, 0.0],
        [0.05, -0.02, 0.01],
        [1.0, 0.0, 0.0, 0.0],
        [0.0; 3],
        &[0.1; 5],
        &[],
        &sc,
        &rt,
        &mut ctrl_work,
        &mut rw_cmd,
        &mut dipole_cmd,
    )
    .unwrap();
    assert_eq!(output.feedforward_torque, [0.0; 3]);
    assert_eq!(output.feedforward_attitude, [1.0, 0.0, 0.0, 0.0]);
    assert_eq!(output.feedforward_rate, [0.0; 3]);
    assert!(output.reference_torque.iter().any(|&v| v.abs() > 0.0));
    assert_eq!(rw_cmd[1], 0.0);
    assert_eq!(rw_cmd[3], 0.0);

    rw_en[3] = true;
    sync_actuator_enable(
        &rw_en,
        &mtq_en,
        &base_rw_max,
        &base_mtq_max,
        &mut rt,
        &mut rw_cmd,
        &mut dipole_cmd,
    );
    assert_eq!(rt.null_dim, 1);
    for c in 0..5 {
        assert!(rt.null_basis[(1, c)].abs() < 1e-12);
    }
    let norm: f64 = (0..5).map(|w| rt.null_basis[(w, 0)].powi(2)).sum::<f64>().sqrt();
    assert!((norm - 1.0).abs() < 1e-12);
}

fn pyramid_axes() -> Vec<[f64; 3]> {
    let s3 = 1.0 / 3.0_f64.sqrt();
    vec![[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [s3, s3, s3]]
}

fn hs_controller(desat: HoganSchaubManagement) -> AttitudeController {
    AttitudeController::new(
        Arc::new(MRPFeedbackLinearized::new(0.5, 1.4).unwrap()),
        Some(Arc::new(Passthrough)),
        Some(Arc::new(L2Allocator)),
        Some(Arc::new(desat)),
    )
}

const INERTIA_ARR: [[f64; 3]; 3] = [[0.15, 0.0, 0.0], [0.0, 0.12, 0.0], [0.0, 0.0, 0.08]];

#[test]
fn test_desat_target_table_and_validation() {
    let t = vec![0.1, -0.1, 0.05, 0.0];
    let mut table = ControllerTable::new();
    let i_scalar = table.register_attitude(hs_controller(
        HoganSchaubManagement::new(0.5, 0.02, 0.0).unwrap(),
    ));
    // Registered through the plain trait-object path, not register_attitude.
    let i_vec = table.register(Some(Arc::new(hs_controller(
        HoganSchaubManagement::new_per_wheel(0.5, t.clone(), 0.0).unwrap(),
    ))));
    let rt = prepare_controllers(
        &[],
        &[],
        vec![],
        vec![],
        Some(&mut table),
        Some(pyramid_axes()),
        Some(vec![0.2; 4]),
        Some(INERTIA_ARR),
        Some(INERTIA_ARR),
    )
    .unwrap();
    assert_eq!(rt.desat_targets.len(), 3);
    assert_eq!(rt.desat_targets[0], vec![0.0; 4]);
    assert_eq!(rt.desat_targets[i_scalar], vec![0.02; 4]);
    assert_eq!(rt.desat_targets[i_vec], t);

    // |h*_i| == h_max,i passes (equality allowed, as in 0.2.2).
    assert!(validate_desaturation_targets(&rt, &[0.1; 4]).is_ok());
    // A negative target beyond -h_max fails (two-sided check).
    assert!(validate_desaturation_targets(&rt, &[0.1, 0.09, 0.1, 0.1]).is_err());
    // The scalar target is checked as well.
    assert!(validate_desaturation_targets(&rt, &[0.015; 4]).is_err());

    // Wrong length fails when the runtime is built.
    let mut bad_table = ControllerTable::new();
    bad_table.register_attitude(hs_controller(
        HoganSchaubManagement::new_per_wheel(0.5, vec![0.0; 3], 0.0).unwrap(),
    ));
    assert!(prepare_controllers(
        &[],
        &[],
        vec![],
        vec![],
        Some(&mut bad_table),
        Some(pyramid_axes()),
        Some(vec![0.2; 4]),
        Some(INERTIA_ARR),
        Some(INERTIA_ARR),
    )
    .is_err());
}

#[test]
fn test_4_wheels_converge_to_per_wheel_targets() {
    // Pyramid null vector n = (1, 1, 1, -sqrt(3)) / sqrt(6): A n = 0.
    // Start at h0 = t + c n with the attitude at the goal and omega = 0, so the
    // body torque is zero and u = P_null k (h - t) = k c n. With h_dot = -u and a
    // zero-order hold of dt, c_{j+1} = (1 - k dt) c_j, so
    // h_N = t + c (1 - k dt)^N n (continuous limit: c e^{-k t}).
    let axes = pyramid_axes();
    let t = [0.02, -0.01, 0.03, 0.015];
    let s6 = 6.0_f64.sqrt();
    let n = [1.0 / s6, 1.0 / s6, 1.0 / s6, -3.0_f64.sqrt() / s6];
    let (k, c, dt, steps) = (0.5, 0.04, 0.05, 400);

    let mut table = ControllerTable::new();
    let idx = table.register_attitude(hs_controller(
        HoganSchaubManagement::new_per_wheel(k, t.to_vec(), 0.0).unwrap(),
    ));
    let rt = prepare_controllers(
        &[],
        &[],
        vec![],
        vec![],
        Some(&mut table),
        Some(axes.clone()),
        Some(vec![0.2; 4]),
        Some(INERTIA_ARR),
        Some(INERTIA_ARR),
    )
    .unwrap();
    validate_desaturation_targets(&rt, &[1.0; 4]).unwrap();

    let mut wheel_h: Vec<f64> = (0..4).map(|i| t[i] + c * n[i]).collect();
    let q = [1.0, 0.0, 0.0, 0.0];
    let sc = SensorConfig::default();
    let mut ctrl_work = init_controller_work();
    let mut wheel_cmd = vec![0.0; 4];
    let mut dipole_cmd = vec![];
    let expected_at = |j: i32| -> Vec<f64> {
        let cj = c * (1.0 - k * dt).powi(j);
        (0..4).map(|i| t[i] + cj * n[i]).collect()
    };
    for step in 0..steps {
        step_controller(
            idx,
            dt,
            q,
            [0.0; 3],
            q,
            [0.0; 3],
            &wheel_h,
            &[],
            &sc,
            &rt,
            &mut ctrl_work,
            &mut wheel_cmd,
            &mut dipole_cmd,
        )
        .unwrap();
        for j in 0..3 {
            let body: f64 = (0..4).map(|i| axes[i][j] * wheel_cmd[i]).sum();
            assert!(body.abs() < 1e-15);
        }
        for i in 0..4 {
            wheel_h[i] -= dt * wheel_cmd[i];
        }
        if step == 99 {
            for (h, e) in wheel_h.iter().zip(expected_at(100)) {
                assert!((h - e).abs() < 1e-14);
            }
        }
    }
    for (h, e) in wheel_h.iter().zip(expected_at(steps)) {
        assert!((h - e).abs() < 1e-14);
    }
    // Every wheel sits at its own target: residual c (1 - k dt)^N |n_i| < 2e-6.
    for i in 0..4 {
        assert!((wheel_h[i] - t[i]).abs() < 2e-6);
    }
}

#[test]
fn test_3_wheels_mtq_dump_converges_to_per_wheel_targets() {
    // Orthogonal wheels, attitude held at the goal, B_body rotating in the xy
    // plane. The dipole m = k_m (e x B)/|B|^2, e = h - t, gives a magnetic torque
    // m x B = -k_m (I - b b^T) e that the wheels cancel, so h_dot = -u =
    // -k_m (I - b b^T) e. With b_z = 0 the z error obeys exactly
    // e_z,N = (1 - k_m dt)^N e_z,0; the xy error decays at k_m/2 on average.
    let axes = vec![[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let t = [0.03, -0.02, 0.01];
    let (k_m, dt, big_omega, steps) = (0.05, 0.05, 1.0, 8000);

    let mut table = ControllerTable::new();
    let idx = table.register_attitude(hs_controller(
        HoganSchaubManagement::new_per_wheel(0.5, t.to_vec(), k_m).unwrap(),
    ));
    let rt = prepare_controllers(
        &[],
        &["Magnetometer"],
        axes.clone(),
        vec![1e4; 3],
        Some(&mut table),
        Some(axes.clone()),
        Some(vec![0.2; 3]),
        Some(INERTIA_ARR),
        Some(INERTIA_ARR),
    )
    .unwrap();

    let mut sc = SensorConfig::default();
    sc.code.push(1);
    sc.orientation.push([1.0, 0.0, 0.0, 0.0]);
    sc.enabled.push(true);
    sc.offsets.push(0);

    let mut wheel_h = vec![0.06, 0.01, -0.02];
    let e0: Vec<f64> = (0..3).map(|i| wheel_h[i] - t[i]).collect();
    let norm = |v: &[f64]| v.iter().map(|x| x * x).sum::<f64>().sqrt();
    let q = [1.0, 0.0, 0.0, 0.0];
    let mut ctrl_work = init_controller_work();
    let mut wheel_cmd = vec![0.0; 3];
    let mut dipole_cmd = vec![0.0; 3];
    let mut prev_err = norm(&e0);
    for step in 0..steps {
        let ang = big_omega * dt * f64::from(step);
        let b = [3e-5 * ang.cos(), 3e-5 * ang.sin(), 0.0];
        step_controller(
            idx,
            dt,
            q,
            [0.0; 3],
            q,
            [0.0; 3],
            &wheel_h,
            &b,
            &sc,
            &rt,
            &mut ctrl_work,
            &mut wheel_cmd,
            &mut dipole_cmd,
        )
        .unwrap();
        // Net body torque is zero: wheels cancel the magnetic torque m x B.
        let m = &dipole_cmd;
        let mxb = [
            m[1] * b[2] - m[2] * b[1],
            m[2] * b[0] - m[0] * b[2],
            m[0] * b[1] - m[1] * b[0],
        ];
        let net: Vec<f64> = (0..3).map(|i| wheel_cmd[i] + mxb[i]).collect();
        assert!(norm(&net) < 1e-15);
        for i in 0..3 {
            wheel_h[i] -= dt * wheel_cmd[i];
        }
        let err: Vec<f64> = (0..3).map(|i| wheel_h[i] - t[i]).collect();
        assert!(norm(&err) <= prev_err * (1.0 + 1e-12));
        prev_err = norm(&err);
    }
    let ez = e0[2] * (1.0 - k_m * dt).powi(steps);
    assert!(((wheel_h[2] - t[2]) - ez).abs() < 1e-14);
    let exy = norm(&[wheel_h[0] - t[0], wheel_h[1] - t[1]]);
    assert!(exy < 1e-4 * norm(&e0[..2]));
    for i in 0..3 {
        assert!((wheel_h[i] - t[i]).abs() < 1e-5);
    }
}
