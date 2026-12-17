// Tests index several arrays at once, like the reference formulas.
#![allow(clippy::needless_range_loop)]

// Constant torques and leak forces in the native coupled loops, against
// closed forms: with an isotropic inertia (w x J w = 0) each plant step's
// momentum change is J dw = T_n dt, where T_n = T0 + L z_n is held over the
// step; a force through the center of mass adds F / m to the acceleration.
use crate::{derivative_vec, integrate_dop853_native, integrate_rk4_native, BodyDisturbances, Runtime};

const SEED: u64 = 11;
const STREAM: u32 = 0x6000_0000;

fn isotropic(j: f64) -> Runtime {
    let inertia = [[j, 0., 0.], [0., j, 0.], [0., 0., j]];
    let inverse = [[1. / j, 0., 0.], [0., 1. / j, 0.], [0., 0., 1. / j]];
    Runtime {
        mu: 3.986_004_418e14,
        radius: 6_378_137.0,
        mass: 10.0,
        inertia,
        inverse_inertia: inverse,
        zonals: Vec::new(),
        normals: Vec::new(),
        arms: Vec::new(),
        areas: Vec::new(),
        drag_coefficients: Vec::new(),
        optical_coefficients: Vec::new(),
        dipole: [0.; 3],
        sentman: None,
        drag_force: false,
        drag_torque: false,
        atmosphere: atmosphere_native::NativeAtmosphere::default(),
        space_weather: Default::default(),
        srp_force: false,
        srp_torque: false,
        gravity_gradient: false,
        third_body: false,
        ephemeris: None,
        magnetic: None,
        wheel_axes: Vec::new(),
        wheel_inertias: Vec::new(),
        inverse_bus_inertia: inverse,
        wheel_commands: Vec::new(),
        wheel_max_momentum: Vec::new(),
        mtq_axes: Vec::new(),
        mtq_max_dipole: Vec::new(),
        dipole_commands: Vec::new(),
        thruster_axes: Vec::new(),
        thruster_arms: Vec::new(),
        thruster_thrust: Vec::new(),
        thruster_enabled: Vec::new(),
        body_disturbances: BodyDisturbances::default(),
    }
}

fn initial() -> Vec<f64> {
    let speed = (3.986_004_418e14_f64 / 6_878_137.0).sqrt();
    vec![1., 0., 0., 0., 0., 0., 0., 6_878_137.0, 0., 0., 0., speed, 0.]
}

const NOMINAL: [f64; 3] = [1e-6, -2e-6, 5e-7];
const SIGMA: f64 = 1e-6;

fn noisy_runtime(j: f64) -> Runtime {
    let mut r = isotropic(j);
    r.body_disturbances.torque_nominal = NOMINAL;
    r.body_disturbances.factors = vec![[[SIGMA, 0., 0.], [0., SIGMA, 0.], [0., 0., SIGMA]]];
    r.body_disturbances.arms = vec![[0.; 3]];
    r.body_disturbances.is_force = vec![false];
    r.body_disturbances.streams = vec![STREAM];
    r.body_disturbances.seed = SEED;
    r
}

fn held(tick: u64) -> [f64; 3] {
    let z = philox_native::philox::standard_normals(SEED, tick, STREAM, 3);
    [NOMINAL[0] + SIGMA * z[0], NOMINAL[1] + SIGMA * z[1], NOMINAL[2] + SIGMA * z[2]]
}

#[test]
fn rk4_and_dop853_hold_each_plant_step_draw() {
    let (j, dt) = (0.2, 0.5);
    let runtime = noisy_runtime(j);
    let (_, rk4) =
        integrate_rk4_native::<(), _>(initial(), 2_461_000.5, dt, 40. * dt, &runtime, false, 500, 1, || Ok(()))
            .unwrap();
    for k in 0..rk4.len() - 1 {
        let h = held(k as u64);
        for a in 0..3 {
            assert!((j * (rk4[k + 1][4 + a] - rk4[k][4 + a]) - dt * h[a]).abs() < 1e-15);
        }
    }
    let (_, dop) = integrate_dop853_native::<(), _>(
        initial(), 2_461_000.5, dt, 40. * dt, &runtime, 1e-12, vec![1e-14], 10., 1e-6, false, 500, 4,
        || Ok(()),
    )
    .unwrap();
    assert_eq!(dop.len(), 11);
    for k in 0..dop.len() - 1 {
        let mut sum = [0.; 3];
        for s in 4 * k..4 * k + 4 {
            let h = held(s as u64);
            for a in 0..3 {
                sum[a] += h[a];
            }
        }
        for a in 0..3 {
            assert!((j * (dop[k + 1][4 + a] - dop[k][4 + a]) - dt * sum[a]).abs() < 1e-15);
        }
    }
}

#[test]
fn constant_torque_gives_linear_momentum_and_leak_gives_f_over_m() {
    let j = 0.2;
    let mut quiet = isotropic(j);
    quiet.body_disturbances.torque_nominal = NOMINAL;
    quiet.body_disturbances.torque_b.set(NOMINAL);
    let (_, steady) =
        integrate_rk4_native::<(), _>(initial(), 2_461_000.5, 0.5, 10., &quiet, false, 500, 20, || Ok(()))
            .unwrap();
    for a in 0..3 {
        assert!((j * steady.last().unwrap()[4 + a] - 10. * NOMINAL[a]).abs() < 1e-18);
    }
    let force = [1e-3, -2e-3, 3e-3];
    let mut leak = isotropic(j);
    leak.body_disturbances.body_fixed_force = true;
    leak.body_disturbances.force_nominal = force;
    leak.body_disturbances.force_b.set(force);
    let with = derivative_vec(&initial(), 2_461_000.5, &leak).unwrap();
    let without = derivative_vec(&initial(), 2_461_000.5, &isotropic(j)).unwrap();
    for a in 0..3 {
        // Gravity is ~8.4 m/s^2, so the difference carries its rounding (~2e-15).
        assert!(((with[10 + a] - without[10 + a]) - force[a] / 10.).abs() < 1e-14);
        assert_eq!(with[4 + a], without[4 + a]);
    }
    // A force row adds arm x draw to the torque.
    leak.body_disturbances.factors = vec![[[1e-4, 0., 0.], [0., 1e-4, 0.], [0., 0., 1e-4]]];
    leak.body_disturbances.arms = vec![[0., 0.1, 0.]];
    leak.body_disturbances.is_force = vec![true];
    leak.body_disturbances.streams = vec![STREAM];
    leak.body_disturbances.refresh(3);
    let z = philox_native::philox::standard_normals(0, 3, STREAM, 3);
    let draw = [1e-4 * z[0], 1e-4 * z[1], 1e-4 * z[2]];
    let f = leak.body_disturbances.force_b.get();
    let t = leak.body_disturbances.torque_b.get();
    for a in 0..3 {
        assert!((f[a] - force[a] - draw[a]).abs() < 1e-18);
    }
    let expected = [0.1 * draw[2], 0., -0.1 * draw[0]];
    for a in 0..3 {
        assert!((t[a] - expected[a]).abs() < 1e-20);
    }
    // Equal bounds suppress only the noise and its moment.
    leak.body_disturbances.profiles = vec![[[0.; 3]; 3]];
    leak.body_disturbances.refresh(4);
    assert_eq!(leak.body_disturbances.force_b.get(), force);
    assert_eq!(leak.body_disturbances.torque_b.get(), [0.; 3]);
}
