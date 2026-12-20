//! CoupledDOP853 treats reaction-wheel saturation as an event.
//!
//! A wheel at its momentum limit that is pushed further out is held, which
//! makes the right-hand side discontinuous. Expected values do not come from
//! GenADCS: closed-form solutions when the total angular momentum is zero (then
//! w x H = 0 and the motion is piecewise linear in time) and conservation of
//! inertial angular momentum. Conventions: J is the total inertia including the
//! rotors, h is each wheel's momentum along its unit axis a, a command u puts
//! +a u on the body and -u on the rotor, and H_b = J w + sum a h.

// Tests index several arrays at once, like the reference formulas.
#![allow(clippy::needless_range_loop)]

use crate::{integrate_dop853_native, Runtime};

type M3 = [[f64; 3]; 3];

const SKEWED_INERTIA: M3 = [
    [0.13, 0.01, -0.005],
    [0.01, 0.10, 0.003],
    [-0.005, 0.003, 0.12],
];

fn inverse3(a: M3) -> M3 {
    let det = a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1])
        - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
        + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0]);
    let mut inverse = [[0.0; 3]; 3];
    for r in 0..3 {
        for c in 0..3 {
            let (r1, r2) = ((c + 1) % 3, (c + 2) % 3);
            let (c1, c2) = ((r + 1) % 3, (r + 2) % 3);
            inverse[r][c] = (a[r1][c1] * a[r2][c2] - a[r1][c2] * a[r2][c1]) / det;
        }
    }
    inverse
}

fn wheel_runtime(
    inertia: M3,
    axes: &[[f64; 3]],
    rotor: f64,
    commands: &[f64],
    limits: &[f64],
) -> Runtime {
    let mut bus = inertia;
    for axis in axes {
        for r in 0..3 {
            for c in 0..3 {
                bus[r][c] -= rotor * axis[r] * axis[c];
            }
        }
    }
    Runtime {
        mu: 3.986_004_418e14,
        radius: 6_378_137.0,
        mass: 12.0,
        inertia,
        inverse_inertia: inverse3(inertia),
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
        space_weather: Default::default(),
        atmosphere: atmosphere_native::NativeAtmosphere::Nrlmsise,
        ephemeris: None,
        magnetic: None,
        wheel_axes: axes.to_vec(),
        wheel_inertias: vec![rotor; axes.len()],
        inverse_bus_inertia: inverse3(bus),
        wheel_commands: commands.to_vec(),
        wheel_max_momentum: limits.to_vec(),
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

fn run(
    runtime: &Runtime,
    rate: [f64; 3],
    dt: f64,
    tf: f64,
    max_step: f64,
) -> (Vec<f64>, Vec<Vec<f64>>) {
    let n = runtime.wheel_axes.len();
    let norm = (0.81_f64 + 0.01 + 0.09 + 0.04).sqrt();
    let mut y = vec![0.9 / norm, 0.1 / norm, -0.3 / norm, 0.2 / norm];
    y.extend_from_slice(&rate);
    y.extend_from_slice(&[7.0e6, 0.0, 0.0, 0.0, 7500.0, 0.0]);
    y.extend(vec![0.0; n]);
    let atol = vec![1e-12; 13 + n];
    integrate_dop853_native(
        y,
        2_461_000.5,
        dt,
        tf,
        runtime,
        1e-9,
        atol,
        max_step,
        1e-6,
        false,
        500,
        1,
        || Ok::<(), ()>(()),
    )
    .unwrap()
}

/// Solve a small dense system with partial pivoting.
fn solve(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Vec<f64> {
    let n = b.len();
    for col in 0..n {
        let pivot = (col..n)
            .max_by(|&i, &j| a[i][col].abs().total_cmp(&a[j][col].abs()))
            .unwrap();
        a.swap(col, pivot);
        b.swap(col, pivot);
        for row in col + 1..n {
            let factor = a[row][col] / a[col][col];
            for k in col..n {
                a[row][k] -= factor * a[col][k];
            }
            b[row] -= factor * b[col];
        }
    }
    let mut x = vec![0.0; n];
    for row in (0..n).rev() {
        let tail: f64 = (row + 1..n).map(|k| a[row][k] * x[k]).sum();
        x[row] = (b[row] - tail) / a[row][row];
    }
    x
}

/// Zero-momentum gyrostat rates: [J, A^T; Jw A, I] [wdot; hdot] = [0; -u] for
/// free wheels, hdot = 0 for held ones.
fn zero_momentum_rates(
    inertia: M3,
    axes: &[[f64; 3]],
    rotor: f64,
    commands: &[f64],
    held: &[bool],
) -> ([f64; 3], Vec<f64>) {
    let free: Vec<usize> = (0..axes.len()).filter(|&k| !held[k]).collect();
    let size = 3 + free.len();
    let mut a = vec![vec![0.0; size]; size];
    let mut b = vec![0.0; size];
    for r in 0..3 {
        a[r][..3].copy_from_slice(&inertia[r]);
    }
    for (row, &k) in free.iter().enumerate() {
        for r in 0..3 {
            a[r][3 + row] = axes[k][r];
            a[3 + row][r] = rotor * axes[k][r];
        }
        a[3 + row][3 + row] = 1.0;
        b[3 + row] = -commands[k];
    }
    let x = solve(a, b);
    let mut hdot = vec![0.0; axes.len()];
    for (row, &k) in free.iter().enumerate() {
        hdot[k] = x[3 + row];
    }
    ([x[0], x[1], x[2]], hdot)
}

struct Phase {
    start: f64,
    w: [f64; 3],
    wdot: [f64; 3],
    h: Vec<f64>,
    hdot: Vec<f64>,
}

/// Piecewise-linear solution from rest with h = 0: each phase ends when the
/// next free wheel reaches its limit, which is then held.
fn zero_momentum_phases(
    inertia: M3,
    axes: &[[f64; 3]],
    rotor: f64,
    commands: &[f64],
    limits: &[f64],
    tf: f64,
) -> Vec<Phase> {
    let n = axes.len();
    let mut held = vec![false; n];
    let (mut start, mut w, mut h) = (0.0, [0.0; 3], vec![0.0; n]);
    let mut phases = Vec::new();
    loop {
        let (wdot, hdot) = zero_momentum_rates(inertia, axes, rotor, commands, &held);
        for k in (0..n).filter(|&k| held[k]) {
            // The reference assumes no wheel is released again.
            let mut trial = held.clone();
            trial[k] = false;
            let free_rate = zero_momentum_rates(inertia, axes, rotor, commands, &trial).1[k];
            assert!(free_rate * h[k] > 0.0, "reference wheel released");
        }
        let next = (0..n)
            .filter(|&k| !held[k] && hdot[k] != 0.0)
            .map(|k| ((limits[k].copysign(hdot[k]) - h[k]) / hdot[k], k))
            .min_by(|a, b| a.0.total_cmp(&b.0));
        phases.push(Phase {
            start,
            w,
            wdot,
            h: h.clone(),
            hdot: hdot.clone(),
        });
        match next {
            Some((duration, k)) if start + duration < tf => {
                start += duration;
                for r in 0..3 {
                    w[r] += wdot[r] * duration;
                }
                for j in 0..n {
                    h[j] += hdot[j] * duration;
                }
                h[k] = limits[k].copysign(hdot[k]);
                held[k] = true;
            }
            _ => return phases,
        }
    }
}

/// Body at rest, one wheel on the z principal axis, constant command: w_z =
/// u t / (J_zz - Jw) and h = -u t J_zz / (J_zz - Jw) until h reaches -limit at
/// the crossing time, on a sample time (5.0) or between two (5.25); then the
/// wheel is held and w_z = limit / J_zz.
#[test]
fn dop853_single_axis_saturation_on_and_between_samples() {
    let inertia = [[0.0333, 0.0, 0.0], [0.0, 0.0333, 0.0], [0.0, 0.0, 0.00667]];
    let (rotor, command) = (5e-6, 2e-4);
    let bus = inertia[2][2] - rotor;
    for crossing in [5.0, 5.25] {
        let limit = command * crossing * inertia[2][2] / bus;
        let runtime = wheel_runtime(inertia, &[[0.0, 0.0, 1.0]], rotor, &[command], &[limit]);
        for dt in [0.5, 1.0] {
            // Leave steps uncapped so one accepted interval can span many output rows.
            let (times, states) = run(&runtime, [0.0; 3], dt, 20.0, f64::INFINITY);
            assert_eq!(times.len(), (20.0 / dt) as usize + 1);
            assert!((times.last().unwrap() - 20.0).abs() < 1e-12);
            for (t, y) in times.iter().zip(&states) {
                assert!(y[4] == 0.0 && y[5] == 0.0);
                // Integrate the linear spin-up and subsequent coast analytically.
                let spin = t.min(crossing);
                let angle = command / bus * spin * (t - 0.5 * spin);
                let cosine: f64 = y[..4].iter().zip(&states[0]).map(|(a, b)| a * b).sum();
                assert!(
                    (cosine - (0.5 * angle).cos()).abs() < 1e-7,
                    "attitude at {t}"
                );
                if *t < crossing {
                    let rate = command * t / bus;
                    assert!((y[6] - rate).abs() <= 1e-12 * rate, "rate at {t}");
                    let momentum = -command * t * inertia[2][2] / bus;
                    assert!((y[13] - momentum).abs() <= 1e-12 * limit, "momentum at {t}");
                } else {
                    let rate = limit / inertia[2][2];
                    assert!((y[6] - rate).abs() <= 1e-12 * rate, "held rate at {t}");
                    assert_eq!(y[13], -limit, "wheel not held at {t}");
                }
            }
        }
    }
}

#[test]
fn dop853_skewed_wheels_from_rest_match_piecewise_linear_solution() {
    let axes = [[1.0, 0.0, 0.0], [0.0, 0.6, 0.8], [0.0, 0.0, 1.0]];
    let (commands, limits, tf) = ([-4e-4, 3e-4, 2e-4], [0.006, 0.004, 0.01], 60.0);
    let phases = zero_momentum_phases(SKEWED_INERTIA, &axes, 1e-3, &commands, &limits, tf);
    assert_eq!(phases.len(), 4, "every wheel saturates once");
    let runtime = wheel_runtime(SKEWED_INERTIA, &axes, 1e-3, &commands, &limits);
    for dt in [0.5, 1.0] {
        let (times, states) = run(&runtime, [0.0; 3], dt, tf, f64::INFINITY);
        assert!((times.last().unwrap() - tf).abs() < 1e-12);
        for (t, y) in times.iter().zip(&states) {
            let phase = phases.iter().rev().find(|p| p.start <= *t).unwrap();
            let since = t - phase.start;
            for r in 0..3 {
                let expected = phase.w[r] + phase.wdot[r] * since;
                assert!((y[4 + r] - expected).abs() <= 1e-12, "rate at {t}");
            }
            for k in 0..3 {
                let expected = phase.h[k] + phase.hdot[k] * since;
                assert!((y[13 + k] - expected).abs() <= 1e-12, "momentum at {t}");
                assert!(y[13 + k].abs() <= limits[k]);
            }
        }
        for k in 0..3 {
            assert_eq!(states.last().unwrap()[13 + k].abs(), limits[k]);
        }
    }
}

/// Inertial-to-body DCM of a scalar-first quaternion q_body<-inertial.
fn dcm(q: &[f64]) -> M3 {
    let n = q[..4].iter().map(|x| x * x).sum::<f64>().sqrt();
    let (s, v) = (q[0] / n, [q[1] / n, q[2] / n, q[3] / n]);
    let vv = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
    let skew = [[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]];
    let mut c = [[0.0; 3]; 3];
    for r in 0..3 {
        for k in 0..3 {
            let eye = if r == k { 1.0 } else { 0.0 };
            c[r][k] = (s * s - vv) * eye + 2.0 * v[r] * v[k] + 2.0 * s * skew[r][k];
        }
    }
    c
}

/// A tumbling body with a tilted wheel driven into its limit: no external
/// torque acts, so the inertial angular momentum C(q)^T H_b stays constant.
#[test]
fn dop853_tumbling_body_conserves_momentum_through_saturation() {
    let axis = [0.6, 0.0, 0.8];
    let runtime = wheel_runtime(SKEWED_INERTIA, &[axis], 1e-3, &[-1e-3], &[0.01]);
    let momentum = |y: &[f64]| {
        let c = dcm(y);
        let body: Vec<f64> = (0..3)
            .map(|r| (0..3).map(|k| SKEWED_INERTIA[r][k] * y[4 + k]).sum::<f64>() + axis[r] * y[13])
            .collect();
        [0, 1, 2].map(|r| (0..3).map(|k| c[k][r] * body[k]).sum::<f64>())
    };
    for dt in [0.5, 1.0] {
        // Preserve the original accuracy budget. Output rows no longer cap step size.
        let (times, states) = run(&runtime, [0.3, -0.4, 0.5], dt, 40.0, dt);
        assert!((times.last().unwrap() - 40.0).abs() < 1e-12);
        let initial = momentum(&states[0]);
        let size = initial.iter().map(|x| x * x).sum::<f64>().sqrt();
        for y in &states {
            let now = momentum(y);
            let drift = (0..3)
                .map(|r| (now[r] - initial[r]).powi(2))
                .sum::<f64>()
                .sqrt();
            assert!(drift <= 1e-10 * size, "momentum drift {drift:e}");
            assert!(y[13].abs() <= 0.01);
        }
        assert_eq!(states.last().unwrap()[13].abs(), 0.01);
    }
}
