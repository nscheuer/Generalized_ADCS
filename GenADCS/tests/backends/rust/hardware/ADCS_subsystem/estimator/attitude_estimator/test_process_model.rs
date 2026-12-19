//! Process-model propagation of the plain filters against closed forms.

// Tests index several arrays at once, like the reference formulas.
#![allow(clippy::needless_range_loop)]

use super::attitude_batched_ukf;
use super::attitude_ekf;
use super::attitude_mekf::{self, SensorConfig};
use super::attitude_sequential_srukf;
use super::attitude_sequential_ukf;
use super::base::{Mat3, Mat6};
use super::process_model::{
    body_torque, error_jacobians, error_transition, propagate, ProcessInputs, ProcessModel,
    PropagationOptions, Propagation, ENVIRONMENT_SIZE, GRAVITY_GRADIENT, RESIDUAL_DIPOLE,
    THRUSTER,
};

fn diag3(a: f64, b: f64, c: f64) -> Mat3 {
    [[a, 0.0, 0.0], [0.0, b, 0.0], [0.0, 0.0, c]]
}

fn eye6(scale: f64) -> Mat6 {
    std::array::from_fn(|i| std::array::from_fn(|j| if i == j { scale } else { 0.0 }))
}

/// Model with no actuators; a constant body torque enters as the thruster term.
fn model(inertia: Mat3) -> ProcessModel {
    ProcessModel::new(
        THRUSTER,
        inertia,
        vec![],
        vec![],
        vec![],
        &[],
        vec![],
        vec![],
        vec![],
        vec![],
        vec![],
        [0.0; 3],
        3.986004418e14,
    )
    .unwrap()
}

fn inputs(torque: [f64; 3]) -> ProcessInputs {
    let mut env = [0.0; ENVIRONMENT_SIZE];
    env[0] = 7.0e6;
    env[6..9].copy_from_slice(&[f64::NAN; 3]);
    env[14..17].copy_from_slice(&torque);
    ProcessInputs {
        commands: vec![],
        momentum: vec![],
        start: env,
        end: env,
    }
}

fn q_mul(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
    [
        a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
        a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
        a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
        a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
    ]
}

/// Closed form for rotation about a fixed body axis: q(t) = Exp(-theta n) q0.
fn rotated(q0: [f64; 4], axis: [f64; 3], theta: f64) -> [f64; 4] {
    let s = (0.5 * theta).sin();
    q_mul([(0.5 * theta).cos(), -s * axis[0], -s * axis[1], -s * axis[2]], q0)
}

fn quat_close(a: [f64; 4], b: [f64; 4], tol: f64) {
    let sign = if a.iter().zip(&b).map(|(x, y)| x * y).sum::<f64>() < 0.0 { -1.0 } else { 1.0 };
    for i in 0..4 {
        assert!((a[i] - sign * b[i]).abs() < tol, "{a:?} != {b:?}");
    }
}

/// Body-from-inertial rotation, written out independently of the model.
fn body_from_inertial(q: [f64; 4]) -> Mat3 {
    let (w, x, y, z) = (q[0], q[1], q[2], q[3]);
    [
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
        [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
        [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
    ]
}

fn inertial_momentum(q: [f64; 4], body: [f64; 3]) -> [f64; 3] {
    let r = body_from_inertial(q);
    std::array::from_fn(|i| (0..3).map(|k| r[k][i] * body[k]).sum())
}

#[test]
fn spherical_torque_free_mean_keeps_constant_rate() {
    let q0: [f64; 4] = [0.9, 0.1, -0.3, 0.2];
    let n = q0.iter().map(|x| x * x).sum::<f64>().sqrt();
    let q0 = q0.map(|x| x / n);
    let w0 = [0.02, -0.01, 0.03];
    let m = model(diag3(2.0, 2.0, 2.0));
    let u = inputs([0.0; 3]);
    let (mut q, mut w) = (q0, w0);
    for _ in 0..200 {
        (q, w) = propagate(q, w, &m, &u, 0.5).unwrap();
    }
    let rate = (w0[0] * w0[0] + w0[1] * w0[1] + w0[2] * w0[2]).sqrt();
    let axis = w0.map(|x| x / rate);
    // Normalized RK4 carries an O((w dt)^5) attitude error per step.
    quat_close(q, rotated(q0, axis, rate * 100.0), 1e-8);
    for i in 0..3 {
        assert!((w[i] - w0[i]).abs() < 1e-15);
    }
}

#[test]
fn fast_rotation_is_split_into_substeps() {
    // 2.5 rad in one 5 s prediction: a single RK4 step is off by ~1e-3 rad,
    // 25 substeps of 0.1 rad keep the closed form to ~1e-7.
    let q0 = [1.0, 0.0, 0.0, 0.0];
    let (q, _) = propagate(
        q0, [0.0, 0.3, 0.4], &model(diag3(1.0, 1.0, 1.0)), &inputs([0.0; 3]), 5.0,
    )
    .unwrap();
    quat_close(q, rotated(q0, [0.0, 0.6, 0.8], 2.5), 1e-6);
}

#[test]
fn axisymmetric_torque_free_rate_nutates_at_the_closed_form_frequency() {
    // Euler: w1' = -lambda w2, w2' = lambda w1, lambda = (I3 - It) / It * w3.
    let (it, i3) = (0.10, 0.05);
    let w0 = [0.03, -0.01, 0.04];
    let lambda = (i3 - it) / it * w0[2];
    let m = model(diag3(it, it, i3));
    let u = inputs([0.0; 3]);
    let q0 = [1.0, 0.0, 0.0, 0.0];
    let (mut q, mut w) = (q0, w0);
    let dt = 0.25;
    let h0 = inertial_momentum(q0, [it * w0[0], it * w0[1], i3 * w0[2]]);
    for _ in 0..800 {
        (q, w) = propagate(q, w, &m, &u, dt).unwrap();
    }
    let t = 800.0 * dt;
    let expected = [
        w0[0] * (lambda * t).cos() - w0[1] * (lambda * t).sin(),
        w0[0] * (lambda * t).sin() + w0[1] * (lambda * t).cos(),
        w0[2],
    ];
    for i in 0..3 {
        assert!((w[i] - expected[i]).abs() < 1e-9, "{w:?} != {expected:?}");
    }
    // Inertial angular momentum is conserved by the attitude.
    let h = inertial_momentum(q, [it * w[0], it * w[1], i3 * w[2]]);
    for i in 0..3 {
        assert!((h[i] - h0[i]).abs() < 1e-10, "{h:?} != {h0:?}");
    }
}

#[test]
fn constant_torque_along_the_rate_follows_the_closed_form() {
    // Spherical body, torque parallel to w0: w(t) = w0 + tau t / I and the
    // body turns about the fixed axis by |w0| t + |tau| t^2 / (2 I).
    let inertia = 0.4;
    let axis = [0.6, 0.0, 0.8];
    let (w0n, taun) = (0.01, 2e-4);
    let m = model(diag3(inertia, inertia, inertia));
    let u = inputs(axis.map(|a| a * taun));
    let q0 = [0.8, 0.0, 0.6, 0.0];
    let (mut q, mut w) = (q0, axis.map(|a| a * w0n));
    let dt = 1.0;
    for _ in 0..60 {
        (q, w) = propagate(q, w, &m, &u, dt).unwrap();
    }
    let t = 60.0;
    let rate = w0n + taun * t / inertia;
    for i in 0..3 {
        assert!((w[i] - axis[i] * rate).abs() < 1e-14);
    }
    let theta = w0n * t + taun * t * t / (2.0 * inertia);
    quat_close(q, rotated(q0, axis, theta), 1e-8);
}

#[test]
fn internal_wheel_torque_conserves_total_inertial_momentum() {
    let inertia = [[0.12, 0.01, 0.0], [0.01, 0.10, -0.004], [0.0, -0.004, 0.06]];
    let axes = vec![[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let rotor = vec![2e-4, 2e-4, 3e-4];
    let model = ProcessModel::new(
        0,
        inertia,
        axes.clone(),
        rotor,
        vec![],
        &[0.0; 3],
        vec![],
        vec![],
        vec![],
        vec![],
        vec![],
        [0.0; 3],
        3.986004418e14,
    )
    .unwrap();
    let mut env = [0.0; ENVIRONMENT_SIZE];
    env[6..9].copy_from_slice(&[f64::NAN; 3]);
    let mut q = [1.0, 0.0, 0.0, 0.0];
    let mut w = [0.01, -0.02, 0.015];
    let mut h = vec![0.002, -0.001, 0.0005];
    let total = |q: [f64; 4], w: [f64; 3], h: &[f64]| {
        let jw: [f64; 3] = std::array::from_fn(|i| (0..3).map(|k| inertia[i][k] * w[k]).sum());
        inertial_momentum(q, std::array::from_fn(|i| jw[i] + h[i]))
    };
    let h_total0 = total(q, w, &h);
    let commands = vec![1e-5, -2e-5, 5e-6];
    for _ in 0..400 {
        let inputs = ProcessInputs {
            commands: commands.clone(),
            momentum: h.clone(),
            start: env,
            end: env,
        };
        let (qn, wn, hn) = super::process_model::rk4_step(q, w, &h, &model, &inputs, 0.25).unwrap();
        q = qn;
        w = wn;
        h = hn;
    }
    let h_total = total(q, w, &h);
    for i in 0..3 {
        // Bound: RK4 truncation, about (|w| dt)^5 |H| per step.
        assert!((h_total[i] - h_total0[i]).abs() < 1e-10, "{h_total:?} vs {h_total0:?}");
    }
    // The wheels absorbed the commanded torque: h moved by about -u t.
    assert!((h[0] - (0.002 - 1e-5 * 100.0)).abs() < 5e-4);
}

/// Phi as the numerical derivative of the propagated mean over left errors:
/// central differences with steps h, h/2, h/4 (h = 1e-3), Richardson
/// extrapolated, good to about 1e-10 here.
fn numerical_transition(
    q: [f64; 4],
    w: [f64; 3],
    m: &ProcessModel,
    u: &ProcessInputs,
    dt: f64,
) -> Mat6 {
    let (q1, w1) = propagate(q, w, m, u, dt).unwrap();
    let error = |d: [f64; 6]| -> [f64; 6] {
        let angle = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
        let s = (0.5 * angle).sin();
        let dq = if angle > 0.0 {
            [
                (0.5 * angle).cos(),
                s * d[0] / angle,
                s * d[1] / angle,
                s * d[2] / angle,
            ]
        } else {
            [1.0, 0.0, 0.0, 0.0]
        };
        let perturbed = [w[0] + d[3], w[1] + d[4], w[2] + d[5]];
        let (qp, wp) = propagate(q_mul(dq, q), perturbed, m, u, dt).unwrap();
        // Left error of the perturbed result: Log(qp q1^*).
        let rel = q_mul(qp, [q1[0], -q1[1], -q1[2], -q1[3]]);
        let rel = if rel[0] < 0.0 { rel.map(|x| -x) } else { rel };
        let vnorm = (rel[1] * rel[1] + rel[2] * rel[2] + rel[3] * rel[3]).sqrt();
        let scale = if vnorm > 0.0 {
            2.0 * vnorm.atan2(rel[0]) / vnorm
        } else {
            2.0
        };
        [
            rel[1] * scale,
            rel[2] * scale,
            rel[3] * scale,
            wp[0] - w1[0],
            wp[1] - w1[1],
            wp[2] - w1[2],
        ]
    };
    let mut phi = [[0.0; 6]; 6];
    for j in 0..6 {
        let central = |h: f64| -> [f64; 6] {
            let mut d = [0.0; 6];
            d[j] = h;
            let plus = error(d);
            d[j] = -h;
            let minus = error(d);
            std::array::from_fn(|i| (plus[i] - minus[i]) / (2.0 * h))
        };
        let h = 1e-3;
        let (d1, d2, d3) = (central(h), central(h / 2.0), central(h / 4.0));
        for i in 0..6 {
            let r1 = (4.0 * d2[i] - d1[i]) / 3.0;
            let r2 = (4.0 * d3[i] - d2[i]) / 3.0;
            phi[i][j] = (16.0 * r2 - r1) / 15.0;
        }
    }
    phi
}

fn assert_mat6_close(actual: &Mat6, expected: &Mat6, tol: f64) {
    for i in 0..6 {
        for j in 0..6 {
            assert!(
                (actual[i][j] - expected[i][j]).abs() < tol,
                "Phi[{i}][{j}] = {} vs {}",
                actual[i][j],
                expected[i][j]
            );
        }
    }
}

/// The filters' Phi is the RK4 step's own derivative (issue #882, part 4), so
/// it matches the Richardson difference to its error; exp(F dt) with F frozen
/// at the step start differed by 3.6e-7.
#[test]
fn error_transition_matches_the_derivative_of_the_rk4_step() {
    let inertia = diag3(0.12, 0.09, 0.05);
    let m = model(inertia);
    let u = inputs([1e-5, -2e-5, 3e-5]);
    let q = [0.9, 0.3, -0.2, 0.1];
    let n = q.iter().map(|x: &f64| x * x).sum::<f64>().sqrt();
    let q = q.map(|x| x / n);
    let w = [0.04, -0.03, 0.05];
    let dt = 0.02;
    let phi = error_transition(q, w, &m, &u, dt, None, 0).unwrap().phi;
    assert_mat6_close(&phi, &numerical_transition(q, w, &m, &u, dt), 1e-10);
}

#[test]
fn zero_rate_spherical_dynamics_matches_the_constant_rate_predict() {
    // With w = 0 and no torque both models have F = [[0, -I], [0, 0]], so the
    // Van Loan covariance equals the closed-form white-acceleration one.
    let m = model(diag3(1.0, 1.0, 1.0));
    let u = inputs([0.0; 3]);
    let q = [1.0, 0.0, 0.0, 0.0];
    let p = eye6(1e-3);
    let psd = diag3(2e-6, 3e-6, 4e-6);
    let a = attitude_mekf::predict(q, [0.0; 3], p, psd, 3.0).unwrap();
    let b = attitude_mekf::predict_dynamics(q, [0.0; 3], p, psd, 3.0, &m, &u).unwrap();
    for i in 0..6 {
        for j in 0..6 {
            assert!((a.2[i][j] - b.2[i][j]).abs() < 1e-17);
        }
    }
}

#[test]
fn dynamics_predictors_reject_invalid_steps() {
    let m = model(diag3(1.0, 1.0, 1.0));
    let u = inputs([0.0; 3]);
    let q = [1.0, 0.0, 0.0, 0.0];
    let w = [0.0; 3];
    let p = eye6(1e-6);
    let psd = [[0.0; 3]; 3];
    for dt in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -0.1] {
        assert!(attitude_mekf::predict_dynamics(q, w, p, psd, dt, &m, &u).is_err());
        assert!(attitude_ekf::predict_dynamics(q, w, [[0.0; 7]; 7], psd, dt, &m, &u).is_err());
        for predict in [
            attitude_sequential_ukf::predict_dynamics,
            attitude_sequential_srukf::predict_dynamics,
        ] {
            assert!(predict(q, w, p, psd, dt, 1.0, 2.0, 0.0, &m, &u).is_err());
        }
    }
}

#[test]
fn gravity_gradient_requires_a_nonzero_sampled_position() {
    let mut m = model(diag3(1.0, 2.0, 3.0));
    let mut u = inputs([0.0; 3]);
    let predict = |m: &ProcessModel, u: &ProcessInputs| {
        attitude_mekf::predict_dynamics(
            [1.0, 0.0, 0.0, 0.0], [0.0; 3], eye6(1e-3), [[0.0; 3]; 3], 1.0, m, u,
        )
    };
    u.start[0] = 0.0;
    u.end[0] = 0.0;
    // With no gravity-gradient term, the position slots are unused.
    assert!(predict(&m, &u).is_ok());
    m.flags = GRAVITY_GRADIENT;
    for (start, end) in [(0.0, 0.0), (7e6, 0.0), (7e6, -7e6)] {
        u.start[0] = start;
        u.end[0] = end;
        assert_eq!(predict(&m, &u).unwrap_err(), "gravity gradient is undefined at the body's centre");
    }
    // A single RK4 step samples 0, 1/2 and 1, never the crossing at 1/4.
    u.end[0] = -21e6;
    assert!(predict(&m, &u).is_ok());
    // At 0.15 rad/s the prediction uses two substeps and now samples 1/4.
    let result = attitude_mekf::predict_dynamics(
        [1.0, 0.0, 0.0, 0.0], [0.15, 0.0, 0.0], eye6(1e-3), [[0.0; 3]; 3], 1.0, &m, &u,
    );
    assert_eq!(result.unwrap_err(), "gravity gradient is undefined at the body's centre");
}

#[test]
fn every_plain_filter_mean_follows_the_constant_torque_closed_form() {
    let inertia = 0.4;
    let axis = [0.0, 0.6, 0.8];
    let (w0n, taun) = (0.01, 2e-4);
    let m = model(diag3(inertia, inertia, inertia));
    let u = inputs(axis.map(|a| a * taun));
    let q0 = [1.0, 0.0, 0.0, 0.0];
    let w0 = axis.map(|a| a * w0n);
    let p = eye6(1e-10);
    let psd = diag3(1e-12, 1e-12, 1e-12);
    let dt = 2.0;
    let rate = w0n + taun * dt / inertia;
    let expected_q = rotated(q0, axis, w0n * dt + taun * dt * dt / (2.0 * inertia));
    // RK4 is exact for the rate (constant wdot); the attitude carries the
    // O((w dt)^5) RK4 truncation error.
    let check = |q: [f64; 4], w: [f64; 3], tol: f64| {
        quat_close(q, expected_q, 1e-8);
        for i in 0..3 {
            assert!((w[i] - axis[i] * rate).abs() < tol);
        }
    };
    let (q, w, _) = attitude_mekf::predict_dynamics(q0, w0, p, psd, dt, &m, &u).unwrap();
    check(q, w, 1e-14);
    let mut p7 = [[0.0; 7]; 7];
    for i in 0..7 {
        p7[i][i] = 1e-10;
    }
    let (q, w, _) = attitude_ekf::predict_dynamics(q0, w0, p7, psd, dt, &m, &u).unwrap();
    check(q, w, 1e-14);
    let (q, w, _) =
        attitude_sequential_ukf::predict_dynamics(q0, w0, p, psd, dt, 1.0, 2.0, 0.0, &m, &u)
            .unwrap();
    check(q, w, 1e-10);
    let (q, w, _) =
        attitude_batched_ukf::predict_dynamics(q0, w0, p, psd, dt, 1.0, 2.0, 0.0, &m, &u).unwrap();
    check(q, w, 1e-10);
    let (q, w, _) =
        attitude_sequential_srukf::predict_dynamics(q0, w0, p, psd, dt, 1.0, 2.0, 0.0, &m, &u)
            .unwrap();
    check(q, w, 1e-10);
}

#[test]
fn constant_rate_option_is_bit_identical_to_the_previous_step() {
    let config = SensorConfig::default();
    let q = [0.9, 0.1, -0.3, 0.2];
    let n = q.iter().map(|x: &f64| x * x).sum::<f64>().sqrt();
    let q = q.map(|x| x / n);
    let w = [0.02, -0.01, 0.03];
    let p = eye6(1e-4);
    let psd = diag3(1e-8, 2e-8, 3e-8);
    let a = attitude_mekf::step(q, w, p, psd, 1.5, &[], &config).unwrap();
    let b = attitude_mekf::step_process(q, w, p, psd, 1.5, &[], &config, None).unwrap();
    assert_eq!(a, b);
    let a = attitude_sequential_ukf::predict(q, w, p, psd, 1.5, 1.0, 2.0, 0.0).unwrap();
    let b = attitude_sequential_ukf::predict_with(q, w, p, psd, 1.5, 1.0, 2.0, 0.0, None).unwrap();
    assert_eq!(a, b);
    let mut p7 = [[0.0; 7]; 7];
    for i in 0..7 {
        p7[i][i] = 1e-4;
    }
    let a = attitude_ekf::step(q, w, p7, psd, 1.5, &[], &config).unwrap();
    let b = attitude_ekf::step_process(q, w, p7, psd, 1.5, &[], &config, None).unwrap();
    assert_eq!(a, b);
}

#[test]
fn process_inertia_is_symmetric_before_validation_and_use() {
    let options = |j| PropagationOptions::new("dynamics", Some(j), vec![], None);
    let mut j = diag3(10.0, 10.0, 10.0);
    j[0][1] = 1e-7;
    let mut expected = j;
    expected[0][1] = 5e-8;
    expected[1][0] = 5e-8;
    assert_eq!(options(j).unwrap().inertia, Some(expected));
    assert_eq!(model(j).inertia, expected);
    j[0][1] = 0.200001;
    j[1][0] = 0.2;
    assert!(options(j).is_err());
    // The lower triangle alone would give a positive definite matrix.
    j[0][1] = 10.0 + 2e-8;
    j[1][0] = 10.0 - 1e-8;
    assert!(options(j).is_err());
}

#[test]
fn propagation_options_validate_names_and_values() {
    let options = PropagationOptions::new(
        "dynamics",
        Some(diag3(1.0, 2.0, 3.0)),
        vec!["drag".into(), "gravity_gradient".into()],
        Some(vec![1e-4, 0.1]),
    )
    .unwrap();
    assert_eq!(options.propagation, Propagation::Dynamics);
    assert_eq!(options.flags(), 1 | 4);
    assert_eq!(PropagationOptions::default().propagation, Propagation::Dynamics);
    assert!(PropagationOptions::new("rk4", None, vec![], None).is_err());
    assert!(PropagationOptions::new("dynamics", Some(diag3(1.0, -1.0, 1.0)), vec![], None).is_err());
    assert!(PropagationOptions::new("dynamics", None, vec!["sgp4".into()], None).is_err());
    assert!(
        PropagationOptions::new("dynamics", None, vec!["drag".into(), "drag".into()], None)
            .is_err()
    );
    assert!(PropagationOptions::new("dynamics", None, vec![], Some(vec![-1.0])).is_err());
    assert_eq!(
        PropagationOptions::new("constant_rate", None, vec![], None).unwrap().propagation,
        Propagation::ConstantRate
    );
}

// Hand-computed torques: m x (R B) for the magnetorquers, d x (R B) for the
// residual dipole and 3 mu / r^3 rhat x (J rhat) for gravity gradient, with
// the field and position interpolated linearly at the requested fraction.
const MTQ_AXES: [[f64; 3]; 3] = [[1.0, 0.0, 0.0], [0.0, 0.6, 0.8], [0.0, -0.8, 0.6]];
const COMMAND: [f64; 3] = [0.2, -0.4, 0.3];
const DIPOLE: [f64; 3] = [0.05, -0.03, 0.02];
const FIELD0: [f64; 3] = [2.0e-5, -1.0e-5, 3.0e-5];
const FIELD1: [f64; 3] = [2.4e-5, -0.6e-5, 2.6e-5];
const POS0: [f64; 3] = [7.0e6, 1.0e5, -2.0e5];
const POS1: [f64; 3] = [6.9e6, 3.0e5, -1.0e5];
const J_DIAG: [f64; 3] = [0.13, 0.10, 0.05];
const MU: f64 = 3.986004418e14;

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

fn apply(r: Mat3, v: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|i| (0..3).map(|k| r[i][k] * v[k]).sum())
}

fn norm(v: [f64; 3]) -> f64 {
    v.iter().map(|x| x * x).sum::<f64>().sqrt()
}

fn torque_model(flags: u32) -> ProcessModel {
    ProcessModel::new(
        flags,
        diag3(J_DIAG[0], J_DIAG[1], J_DIAG[2]),
        vec![],
        vec![],
        MTQ_AXES.to_vec(),
        &[0.0; 3],
        vec![],
        vec![],
        vec![],
        vec![],
        vec![],
        DIPOLE,
        MU,
    )
    .unwrap()
}

fn torque_inputs() -> ProcessInputs {
    let mut start = [0.0; ENVIRONMENT_SIZE];
    let mut end = [0.0; ENVIRONMENT_SIZE];
    start[0..3].copy_from_slice(&POS0);
    start[6..9].copy_from_slice(&FIELD0);
    end[0..3].copy_from_slice(&POS1);
    end[6..9].copy_from_slice(&FIELD1);
    ProcessInputs { commands: COMMAND.to_vec(), momentum: vec![], start, end }
}

fn torque_q() -> [f64; 4] {
    let q = [0.9, 0.1, -0.3, 0.2];
    let n = q.iter().map(|x| x * x).sum::<f64>().sqrt();
    q.map(|x| x / n)
}

fn assert_vec_close(actual: [f64; 3], expected: [f64; 3]) {
    let diff = norm(std::array::from_fn(|i| actual[i] - expected[i]));
    assert!(diff < 1e-12 * norm(expected), "{actual:?} != {expected:?}");
}

#[test]
fn magnetic_and_gravity_torques_match_hand_computation() {
    let (q, s) = (torque_q(), 0.25);
    let r = body_from_inertial(q);
    let field_b = apply(r, std::array::from_fn(|i| (1.0 - s) * FIELD0[i] + s * FIELD1[i]));
    let moment: [f64; 3] =
        std::array::from_fn(|i| (0..3).map(|j| MTQ_AXES[j][i] * COMMAND[j]).sum());
    let mtq = cross(moment, field_b);
    assert_vec_close(body_torque(q, &torque_model(0), &torque_inputs(), s).unwrap(), mtq);

    let position: [f64; 3] = std::array::from_fn(|i| (1.0 - s) * POS0[i] + s * POS1[i]);
    let radius = norm(position);
    let radial = apply(r, position.map(|x| x / radius));
    let j_radial: [f64; 3] = std::array::from_fn(|i| J_DIAG[i] * radial[i]);
    let gg = cross(radial, j_radial).map(|x| 3.0 * MU / radius.powi(3) * x);
    let residual = cross(DIPOLE, field_b);
    let expected: [f64; 3] = std::array::from_fn(|i| mtq[i] + residual[i] + gg[i]);
    let all = body_torque(
        q,
        &torque_model(RESIDUAL_DIPOLE | GRAVITY_GRADIENT),
        &torque_inputs(),
        s,
    )
    .unwrap();
    assert_vec_close(all, expected);
}

#[test]
fn magnetorquer_columns_of_the_jacobian() {
    // B[3..6, j] = J^-1 (a_j x R B_start); the attitude rows are zero.
    let q = torque_q();
    let field_b = apply(body_from_inertial(q), FIELD0);
    let (_, b) =
        error_jacobians(q, [0.01, -0.02, 0.03], &torque_model(0), &torque_inputs()).unwrap();
    assert_eq!(b.len(), 18);
    for (j, axis) in MTQ_AXES.iter().enumerate() {
        let c = cross(*axis, field_b);
        let expected: [f64; 3] = std::array::from_fn(|i| c[i] / J_DIAG[i]);
        for i in 0..3 {
            assert_eq!(b[i * 3 + j], 0.0);
        }
        assert_vec_close(std::array::from_fn(|i| b[(i + 3) * 3 + j]), expected);
    }
}

#[test]
fn attitude_dependent_torque_block_of_the_transition_matches_the_rk4_step() {
    // The rate-from-attitude block of Phi for magnetorquer, residual dipole
    // and gravity gradient. The commanded moment plus the residual dipole is
    // 1.5 A m^2 along the body field, so the step-start torque is only the
    // 1e-7 N m gravity gradient and the start-of-step Jacobian holds over the
    // step, while d(m x R B)/dtheta is still |m| |B| / J ~ 5e-4 s^-2. With
    // dt = 2 s the block is ~1e-3: a wrong sign would be off by ~2e-3. Phi
    // is the RK4 step's own derivative (issue #882, part 4); exp(F dt)
    // differed from it by 8.9e-6, the linearization over the step.
    let q = torque_q();
    let m = torque_model(RESIDUAL_DIPOLE | GRAVITY_GRADIENT);
    let mut u = torque_inputs();
    u.end = u.start;
    let field_b = apply(body_from_inertial(q), FIELD0);
    let target: [f64; 3] =
        std::array::from_fn(|i| 1.5 * field_b[i] / norm(field_b) - DIPOLE[i]);
    // The torquer axes are orthonormal rows, so the command is A (m - d).
    u.commands = MTQ_AXES
        .iter()
        .map(|axis| (0..3).map(|i| axis[i] * target[i]).sum())
        .collect();
    let w = [0.002, -0.0015, 0.0025];
    let dt = 2.0;
    let phi = error_transition(q, w, &m, &u, dt, None, 0).unwrap().phi;
    let expected = numerical_transition(q, w, &m, &u, dt);
    let block = expected[3..6]
        .iter()
        .flat_map(|row| row[0..3].iter())
        .fold(0.0_f64, |a, x| a.max(x.abs()));
    assert!(block > 8e-4, "rate-from-attitude block {block}");
    assert_mat6_close(&phi, &expected, 1e-10);
}
