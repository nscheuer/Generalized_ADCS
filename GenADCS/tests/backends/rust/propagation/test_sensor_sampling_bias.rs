//! The simulation sampler advances each sensor's truth bias once per tick.

// Tests index several arrays at once, like the reference formulas.
#![allow(clippy::needless_range_loop)]

use crate::simulation_sampling::{SensorSpec, SimulationSampler};
use crate::Runtime;

const WALKS: usize = 400; // random-walk gyroscopes, three axes each
const TICKS: usize = 50;
const INTERVAL: f64 = 0.5;
const SIGMA: f64 = 1e-5;
const RATE: f64 = 2e-6;
const START: f64 = 1e-3;
const GAIN: f64 = 0.01;
const BODY_RATE: [f64; 3] = [0.01, -0.02, 0.03];

fn runtime() -> Runtime {
    let eye = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    Runtime {
        mu: 3.986_004_418e14,
        radius: 6_378_137.0,
        mass: 10.0,
        inertia: eye,
        inverse_inertia: eye,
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
        wheel_axes: Vec::new(),
        wheel_inertias: Vec::new(),
        inverse_bus_inertia: eye,
        wheel_commands: Vec::new(),
        wheel_max_momentum: Vec::new(),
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

/// A gyroscope (kind 0) or GNSS (kind 6) with 1e-12 (1 sigma) noise, far
/// below every checked tolerance.
fn spec(kind: usize, offset: usize) -> SensorSpec {
    let mut chol = [[0.0; 6]; 6];
    for (i, row) in chol.iter_mut().enumerate() {
        row[i] = 1e-12;
    }
    SensorSpec {
        kind,
        offset,
        enabled: true,
        ori: [1., 0., 0., 0.],
        mis: [1., 0., 0., 0.],
        bias: [0.; 6],
        bias_drift: [0.; 6],
        bias_std: [0.; 6],
        bias_lower: [f64::NEG_INFINITY; 6],
        bias_upper: [f64::INFINITY; 6],
        bias_scale: [0.; 6],
        chol,
        normal: [0.; 3],
        fov: [0.; 2],
        saturation: 100.0,
        sensitivity: 0.,
        std: 0.,
        albedo: 0.,
        earth_radius: 6_378_137.0,
    }
}

/// Error rows (reading minus clean) of every gyroscope axis at every tick.
fn run(seed: u64, with_gnss: bool, disable_drifting: bool) -> Vec<Vec<f64>> {
    let mut specs = Vec::new();
    let mut drifting = spec(0, 0);
    drifting.bias[..3].fill(START);
    drifting.bias_drift[..3].fill(RATE);
    specs.push(drifting);
    let mut scaled = spec(0, 3);
    scaled.bias_scale[..3].fill(GAIN);
    specs.push(scaled);
    for i in 0..WALKS {
        let mut walking = spec(0, 6 + 3 * i);
        walking.bias_std[..3].fill(SIGMA);
        specs.push(walking);
    }
    let mut counts = [0; 8];
    counts[0] = 3 * (WALKS + 2);
    if with_gnss {
        let mut gnss = spec(6, 0);
        gnss.bias_std.fill(1.0);
        specs.push(gnss);
        counts[6] = 6;
    }
    let mut sampler = SimulationSampler::new(specs, counts, None, 2_461_000.5, seed, false);
    if disable_drifting {
        sampler.set_sensor_enabled(0, false);
    }
    let runtime = runtime();
    let mut state = vec![0.0; 13];
    state[0] = 1.0;
    state[4..7].copy_from_slice(&BODY_RATE);
    state[7] = 7.0e6;
    state[11] = 7500.0;
    for tick in 0..=TICKS {
        if disable_drifting && tick == TICKS {
            sampler.set_sensor_enabled(0, true);
        }
        sampler
            .sample(&state, tick as f64 * INTERVAL, tick as u64, &runtime)
            .unwrap();
        sampler.record(true);
    }
    let width = counts[0];
    (0..=TICKS)
        .map(|tick| {
            (0..width)
                .map(|k| {
                    sampler.recorded_reading[0][tick * width + k]
                        - sampler.recorded_clean[0][tick * width + k]
                })
                .collect()
        })
        .collect()
}

#[test]
fn drift_scale_factor_and_random_walk_follow_their_closed_forms() {
    let errors = run(7, false, false);
    // Linear drift: initial value at the first sample, then rate * time.
    for (tick, row) in errors.iter().enumerate() {
        for axis in 0..3 {
            assert!((row[axis] - (START + RATE * tick as f64 * INTERVAL)).abs() < 1e-10);
        }
    }
    // Scale factor: reading - clean = f * rate on a rotating spacecraft.
    for axis in 0..3 {
        assert!((errors[TICKS][3 + axis] - GAIN * BODY_RATE[axis]).abs() < 1e-10);
    }
    // Random walk: the first sample is the initial bias, per-tick increments
    // have variance sigma^2 * interval and the end value sigma^2 * T.
    let count = 3 * WALKS;
    let (mut increments, mut end) = (0.0, 0.0);
    for k in 0..count {
        assert!(errors[0][6 + k].abs() < 1e-10);
        end += errors[TICKS][6 + k].powi(2);
        for tick in 1..=TICKS {
            increments += (errors[tick][6 + k] - errors[tick - 1][6 + k]).powi(2);
        }
    }
    let step_variance = increments / (count * TICKS) as f64;
    let end_variance = end / count as f64;
    assert!(
        (step_variance / (SIGMA * SIGMA * INTERVAL) - 1.0).abs()
            < 5.0 * (2.0 / (count * TICKS) as f64).sqrt()
    );
    assert!(
        (end_variance / (SIGMA * SIGMA * INTERVAL * TICKS as f64) - 1.0).abs()
            < 5.0 * (2.0 / count as f64).sqrt()
    );
}

#[test]
fn walks_repeat_with_the_seed_and_do_not_depend_on_other_sensors() {
    let errors = run(7, false, false);
    assert_eq!(run(7, false, false)[TICKS], errors[TICKS]);
    assert_eq!(run(7, true, false)[TICKS], errors[TICKS]);
    assert!((run(8, false, false)[TICKS][6] - errors[TICKS][6]).abs() > 1e-9);
}

#[test]
fn a_disabled_sensor_keeps_drifting() {
    let errors = run(7, false, false);
    let disabled = run(7, false, true);
    assert!(disabled[TICKS - 1][0].is_nan());
    assert!((disabled[TICKS][0] - errors[TICKS][0]).abs() < 1e-10);
}
