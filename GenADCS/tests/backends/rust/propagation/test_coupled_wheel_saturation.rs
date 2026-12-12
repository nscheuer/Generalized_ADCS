//! Reaction-wheel momentum limit in the coupled dynamics.
//!
//! Expected values come from the rigid-body (gyrostat) equations in closed
//! form, not from the code under test. Conventions: J is the total inertia
//! including the rotors, h is each wheel's momentum along its unit axis a, the
//! body angular momentum is H_b = J w + sum a h, and the inertial angular
//! momentum is H_i = C(q)^T H_b with C(q) the inertial-to-body DCM of the
//! scalar-first quaternion. With no external torque, H_i is constant and
//! J dw/dt + sum a dh/dt + w x H_b = 0.
use crate::{
    derivative_vec, integrate_dop853_native, integrate_rk4_native, project_wheel_momentum, Runtime,
};

const JD: f64 = 2_451_545.0;
const ROTOR: f64 = 1e-3; // wheel rotor inertia, kg m^2
const LIMIT: f64 = 0.02; // wheel momentum limit, N m s
const INERTIA: [f64; 3] = [0.13, 0.10, 0.12]; // principal total inertia, kg m^2
const X: [f64; 3] = [1.0, 0.0, 0.0];
const Y: [f64; 3] = [0.0, 1.0, 0.0];
const Z: [f64; 3] = [0.0, 0.0, 1.0];

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn norm(a: [f64; 3]) -> f64 {
    dot(a, a).sqrt()
}

fn distance(a: [f64; 3], b: [f64; 3]) -> f64 {
    norm([a[0] - b[0], a[1] - b[1], a[2] - b[2]])
}

fn diagonal(values: [f64; 3]) -> [[f64; 3]; 3] {
    [
        [values[0], 0.0, 0.0],
        [0.0, values[1], 0.0],
        [0.0, 0.0, values[2]],
    ]
}

fn mat_vec(a: [[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [dot(a[0], v), dot(a[1], v), dot(a[2], v)]
}

/// Inverse of a nonsingular 3x3 matrix: adjugate over determinant.
fn inverse(a: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let columns = [cross(a[1], a[2]), cross(a[2], a[0]), cross(a[0], a[1])];
    let det = dot(a[0], columns[0]);
    [0, 1, 2].map(|i| [0, 1, 2].map(|j| columns[j][i] / det))
}

/// J - J_w sum a a^T over the given wheels.
fn without_rotors(inertia: [[f64; 3]; 3], axes: &[[f64; 3]]) -> [[f64; 3]; 3] {
    let mut result = inertia;
    for axis in axes {
        for i in 0..3 {
            for j in 0..3 {
                result[i][j] -= ROTOR * axis[i] * axis[j];
            }
        }
    }
    result
}

/// Runtime with axis-aligned wheels, so every inertia stays diagonal.
fn make_runtime(axes: &[[f64; 3]], commands: &[f64]) -> Runtime {
    make_runtime_with(diagonal(INERTIA), axes, commands)
}

fn make_runtime_with(inertia: [[f64; 3]; 3], axes: &[[f64; 3]], commands: &[f64]) -> Runtime {
    Runtime {
        mu: 3.986_004_418e14,
        radius: 6_378_137.0,
        mass: 10.0,
        inertia,
        inverse_inertia: inverse(inertia),
        zonals: Vec::new(),
        normals: Vec::new(),
        arms: Vec::new(),
        areas: Vec::new(),
        drag_coefficients: Vec::new(),
        optical_coefficients: Vec::new(),
        dipole: [0.0; 3],
        drag_force: false,
        drag_torque: false,
        sentman: None,
        srp_force: false,
        srp_torque: false,
        gravity_gradient: false,
        third_body: false,
        atmosphere: atmosphere_native::NativeAtmosphere::Nrlmsise,
        space_weather: Default::default(),
        ephemeris: None,
        magnetic: None,
        wheel_axes: axes.to_vec(),
        wheel_inertias: vec![ROTOR; axes.len()],
        inverse_bus_inertia: inverse(without_rotors(inertia, axes)),
        wheel_commands: commands.to_vec(),
        wheel_max_momentum: vec![LIMIT; axes.len()],
        mtq_axes: Vec::new(),
        mtq_max_dipole: Vec::new(),
        dipole_commands: Vec::new(),
        thruster_axes: Vec::new(),
        thruster_arms: Vec::new(),
        thruster_thrust: Vec::new(),
        thruster_enabled: Vec::new(),
        body_disturbances: crate::BodyDisturbances::default(),
    }
}

fn make_state(rate: [f64; 3], momentum: &[f64]) -> Vec<f64> {
    let mut y = vec![
        1.0, 0.0, 0.0, 0.0, rate[0], rate[1], rate[2], 7.0e6, 0.0, 0.0, 0.0, 7500.0, 0.0,
    ];
    y.extend_from_slice(momentum);
    y
}

fn body_momentum(y: &[f64], runtime: &Runtime) -> [f64; 3] {
    let mut h = mat_vec(runtime.inertia, [y[4], y[5], y[6]]);
    for (wheel, axis) in runtime.wheel_axes.iter().enumerate() {
        for i in 0..3 {
            h[i] += axis[i] * y[13 + wheel];
        }
    }
    h
}

/// Inertial angular momentum C(q)^T H_b, with C the inertial-to-body DCM of a
/// scalar-first quaternion q_body<-inertial.
fn inertial_momentum(y: &[f64], runtime: &Runtime) -> [f64; 3] {
    let n = (y[0] * y[0] + y[1] * y[1] + y[2] * y[2] + y[3] * y[3]).sqrt();
    let (w, v) = (y[0] / n, [y[1] / n, y[2] / n, y[3] / n]);
    let vv = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
    let skew = [[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]];
    let mut dcm = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            let identity = if i == j { 1.0 } else { 0.0 };
            dcm[i][j] = (w * w - vv) * identity + 2.0 * v[i] * v[j] + 2.0 * w * skew[i][j];
        }
    }
    let hb = body_momentum(y, runtime);
    [0, 1, 2].map(|j| dcm[0][j] * hb[0] + dcm[1][j] * hb[1] + dcm[2][j] * hb[2])
}

/// Euler's equation residual J dw/dt + sum a dh/dt + w x H_b (zero torque).
fn euler_residual(y: &[f64], dy: &[f64], runtime: &Runtime) -> [f64; 3] {
    let gyroscopic = cross([y[4], y[5], y[6]], body_momentum(y, runtime));
    let acceleration = mat_vec(runtime.inertia, [dy[4], dy[5], dy[6]]);
    let mut residual = [0, 1, 2].map(|i| acceleration[i] + gyroscopic[i]);
    for (wheel, axis) in runtime.wheel_axes.iter().enumerate() {
        for i in 0..3 {
            residual[i] += axis[i] * dy[13 + wheel];
        }
    }
    residual
}

/// A held wheel stores no momentum, so the body turns as a rigid body with the
/// total inertia: J dw/dt = -w x H_b.
fn held_rate(y: &[f64], runtime: &Runtime) -> [f64; 3] {
    let gyroscopic = cross([y[4], y[5], y[6]], body_momentum(y, runtime));
    [0, 1, 2].map(|i| -gyroscopic[i] / INERTIA[i])
}

#[test]
fn outward_command_at_limit_is_not_applied() {
    let rate = [0.3, -0.4, 0.5];
    for sign in [1.0, -1.0] {
        let command = -sign * 1e-3;
        let runtime = make_runtime(&[Z], &[command]);
        let y = make_state(rate, &[sign * LIMIT]);
        // Free solution of the wheel: it would be driven past the limit.
        let gyroscopic = cross(rate, body_momentum(&y, &runtime));
        let free_rate = -command - ROTOR * (command - gyroscopic[2]) / (INERTIA[2] - ROTOR);
        assert!(sign * free_rate > 0.0);

        let dy = derivative_vec(&y, JD, &runtime).unwrap();
        assert_eq!(dy[13], 0.0);
        let expected = held_rate(&y, &runtime);
        assert!(distance([dy[4], dy[5], dy[6]], expected) <= 1e-13 * norm(expected));
        assert!(
            norm(euler_residual(&y, &dy, &runtime)) <= 1e-12 * (command.abs() + norm(gyroscopic))
        );
    }
}

#[test]
fn idle_wheel_at_limit_is_held() {
    // With w_x w_y (J_yy - J_xx) > 0 the body pushes an idle z wheel outward:
    // free dh/dt = J_w w_x w_y (J_yy - J_xx) / (J_zz - J_w) > 0.
    let rate = [0.3, -0.4, 0.5];
    let runtime = make_runtime(&[Z], &[0.0]);
    let y = make_state(rate, &[LIMIT]);
    let free_rate = ROTOR * rate[0] * rate[1] * (INERTIA[1] - INERTIA[0]) / (INERTIA[2] - ROTOR);
    assert!(free_rate > 0.0);

    let dy = derivative_vec(&y, JD, &runtime).unwrap();
    assert_eq!(dy[13], 0.0);
    let expected = held_rate(&y, &runtime);
    assert!(distance([dy[4], dy[5], dy[6]], expected) <= 1e-13 * norm(expected));
    let gyroscopic = cross(rate, body_momentum(&y, &runtime));
    assert!(norm(euler_residual(&y, &dy, &runtime)) <= 1e-12 * norm(gyroscopic));
}

#[test]
fn held_wheel_among_free_wheels() {
    // Wheels on x, y, z; only z is at its limit and driven outward. Holding it
    // merges its rotor into the body: (J - J_w (x x^T + y y^T)) dw/dt =
    // x u_x + y u_y - w x H_b, free wheels dh/dt = -u - J_w a . dw/dt.
    let rate = [0.3, -0.4, 0.5];
    let commands = [2e-4, -3e-4, -1e-3];
    let runtime = make_runtime(&[X, Y, Z], &commands);
    let y = make_state(rate, &[0.0, 0.01, LIMIT]);
    let gyroscopic = cross(rate, body_momentum(&y, &runtime));
    let free_z = (commands[2] - gyroscopic[2]) / (INERTIA[2] - ROTOR);
    assert!(-commands[2] - ROTOR * free_z > 0.0);

    let expected = [
        (commands[0] - gyroscopic[0]) / (INERTIA[0] - ROTOR),
        (commands[1] - gyroscopic[1]) / (INERTIA[1] - ROTOR),
        -gyroscopic[2] / INERTIA[2],
    ];
    let dy = derivative_vec(&y, JD, &runtime).unwrap();
    assert!(distance([dy[4], dy[5], dy[6]], expected) <= 1e-13 * norm(expected));
    assert!((dy[13] + commands[0] + ROTOR * expected[0]).abs() <= 1e-12 * commands[0].abs());
    assert!((dy[14] + commands[1] + ROTOR * expected[1]).abs() <= 1e-12 * commands[1].abs());
    assert_eq!(dy[15], 0.0);
    assert!(norm(euler_residual(&y, &dy, &runtime)) <= 1e-12 * (1e-3 + norm(gyroscopic)));
}

#[test]
fn held_wheel_among_tilted_wheels() {
    // Non-diagonal J and tilted axes, so holding a wheel changes every free
    // wheel's rate. Wheel 0 is at its limit and driven outward. Holding it
    // merges its rotor into the body: (J - J_w sum_free a a^T) dw/dt =
    // sum_free a u - w x H_b, and free wheels dh/dt = -u - J_w a . dw/dt.
    let inertia = [
        [0.13, 0.01, -0.005],
        [0.01, 0.10, 0.003],
        [-0.005, 0.003, 0.12],
    ];
    let axes = [[0.6, 0.0, 0.8], Y, [0.8, 0.0, -0.6]];
    let commands = [-1e-3, -3e-4, 2e-4];
    let rate = [0.3, -0.4, 0.5];
    let runtime = make_runtime_with(inertia, &axes, &commands);
    let y = make_state(rate, &[LIMIT, 0.01, 0.0]);
    let gyroscopic = cross(rate, body_momentum(&y, &runtime));
    let torque = |wheels: std::ops::Range<usize>| {
        let mut torque = gyroscopic.map(|value| -value);
        for wheel in wheels {
            for i in 0..3 {
                torque[i] += axes[wheel][i] * commands[wheel];
            }
        }
        torque
    };
    // Free solution: wheel 0 would be driven past its limit.
    let free = mat_vec(inverse(without_rotors(inertia, &axes)), torque(0..3));
    assert!(-commands[0] - ROTOR * dot(axes[0], free) > 0.0);

    let expected = mat_vec(inverse(without_rotors(inertia, &axes[1..])), torque(1..3));
    let dy = derivative_vec(&y, JD, &runtime).unwrap();
    assert!(distance([dy[4], dy[5], dy[6]], expected) <= 1e-13 * norm(expected));
    assert_eq!(dy[13], 0.0);
    for wheel in 1..3 {
        let free_rate = -commands[wheel] - ROTOR * dot(axes[wheel], expected);
        assert!((dy[13 + wheel] - free_rate).abs() <= 1e-12 * commands[wheel].abs());
    }
    assert!(norm(euler_residual(&y, &dy, &runtime)) <= 1e-12 * (1e-3 + norm(gyroscopic)));
}

#[test]
fn projection_returns_clipped_momentum_to_body() {
    // Non-diagonal J and tilted axes. Wheels 0 and 2 start past opposite
    // limits, wheel 1 inside its limit. The body gains J^-1 sum a dh for the dh
    // removed from each wheel, so H_b is unchanged.
    let inertia = [
        [0.13, 0.01, -0.005],
        [0.01, 0.10, 0.003],
        [-0.005, 0.003, 0.12],
    ];
    let axes = [[0.6, 0.0, 0.8], Y, [0.8, 0.0, -0.6]];
    let rate = [0.3, -0.4, 0.5];
    for sign in [1.0, -1.0] {
        let runtime = make_runtime_with(inertia, &axes, &[0.0; 3]);
        let momentum = [sign * (LIMIT + 0.005), 0.01, -sign * (LIMIT + 0.002)];
        let mut y = make_state(rate, &momentum);
        let before = body_momentum(&y, &runtime);
        project_wheel_momentum(&mut y, &runtime).unwrap();
        assert_eq!(y[13..], [sign * LIMIT, 0.01, -sign * LIMIT]);
        let removed = [0, 1, 2].map(|i| sign * (0.005 * axes[0][i] - 0.002 * axes[2][i]));
        let gained = mat_vec(inverse(inertia), removed);
        let expected = [0, 1, 2].map(|i| rate[i] + gained[i]);
        assert!(distance([y[4], y[5], y[6]], expected) <= 1e-14 * norm(expected));
        assert!(distance(body_momentum(&y, &runtime), before) <= 1e-14 * norm(before));
    }
}

fn largest_momentum_change(states: &[Vec<f64>], runtime: &Runtime) -> f64 {
    let initial = inertial_momentum(&states[0], runtime);
    states
        .iter()
        .map(|state| distance(inertial_momentum(state, runtime), initial) / norm(initial))
        .fold(0.0, f64::max)
}

#[test]
fn integration_with_outward_command_conserves_momentum() {
    // Wheel held at +limit for the whole run while the controller keeps
    // commanding outward torque; a leak would change |H_i| by |u| t.
    let runtime = make_runtime(&[Z], &[-1e-3]);
    let y = make_state([0.3, -0.4, 0.5], &[LIMIT]);
    let (_, rk4) = integrate_rk4_native(y.clone(), JD, 0.05, 20.0, &runtime, false, 500, 1, || {
        Ok::<(), ()>(())
    })
    .unwrap();
    assert!(largest_momentum_change(&rk4, &runtime) <= 2e-8);
    assert!(rk4.iter().all(|state| state[13] == LIMIT));
    let (_, dop853) = integrate_dop853_native(
        y,
        JD,
        1.0,
        20.0,
        &runtime,
        1e-9,
        vec![1e-12; 14],
        f64::INFINITY,
        1e-6,
        false,
        500,
        1,
        || Ok::<(), ()>(()),
    )
    .unwrap();
    assert!(largest_momentum_change(&dop853, &runtime) <= 2e-8);
}

#[test]
fn integration_with_idle_wheel_conserves_momentum() {
    // The idle wheel leaves its limit and comes back to it during the run, so
    // both the held derivative and the end-of-step projection are exercised.
    let runtime = make_runtime(&[Z], &[0.0]);
    let y = make_state([0.6, 0.7, -0.2], &[LIMIT]);
    let (_, rk4) = integrate_rk4_native(y.clone(), JD, 0.05, 60.0, &runtime, false, 500, 1, || {
        Ok::<(), ()>(())
    })
    .unwrap();
    assert!(largest_momentum_change(&rk4, &runtime) <= 1e-7);
    let left = rk4.iter().position(|state| state[13] < LIMIT).unwrap();
    assert!(rk4[left..].iter().any(|state| state[13] == LIMIT));
    let (_, dop853) = integrate_dop853_native(
        y,
        JD,
        1.0,
        60.0,
        &runtime,
        1e-9,
        vec![1e-12; 14],
        f64::INFINITY,
        1e-6,
        false,
        500,
        1,
        || Ok::<(), ()>(()),
    )
    .unwrap();
    assert!(largest_momentum_change(&dop853, &runtime) <= 1e-7);
}
