//! The simulation sampler counts consecutive ticks on which a fine Earth
//! sensor gives no reading although the estimate expected one. Every case is
//! built so that the answer follows from the geometry alone.

// Tests index several arrays at once, like the reference formulas.
#![allow(clippy::needless_range_loop)]

use crate::simulation_sampling::{EstimateState, SensorSpec, SimulationSampler};
use crate::Runtime;

const TICKS: usize = 20;
const SIGMA: f64 = 0.01; // attitude 1-sigma per axis, rad (0.57 deg)

fn runtime() -> Runtime {
    let eye = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    Runtime {
        mu: 3.986_004_418e14,
        radius: 6_378_137.0,
        mass: 4.0,
        inertia: eye,
        inverse_inertia: eye,
        zonals: Vec::new(),
        normals: Vec::new(),
        arms: Vec::new(),
        areas: Vec::new(),
        drag_coefficients: Vec::new(),
        optical_coefficients: Vec::new(),
        dipole: [0.0; 3],
        body_disturbances: crate::BodyDisturbances::default(),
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
    }
}

/// A gyroscope (kind 0) or a fine Earth sensor (kind 5) with a 30 deg
/// half-angle whose z axis is along body +x.
fn spec(kind: usize) -> SensorSpec {
    let mut chol = [[0.0; 6]; 6];
    for (i, row) in chol.iter_mut().enumerate() {
        row[i] = if kind == 0 { 1e-6 } else { 1e-4 };
    }
    let half = std::f64::consts::FRAC_PI_4;
    SensorSpec {
        kind,
        offset: 0,
        enabled: true,
        ori: if kind == 0 {
            [1., 0., 0., 0.]
        } else {
            [half.cos(), 0., -half.sin(), 0.]
        },
        mis: [1., 0., 0., 0.],
        bias: [0.; 6],
        bias_drift: [0.; 6],
        bias_std: [0.; 6],
        bias_lower: [f64::NEG_INFINITY; 6],
        bias_upper: [f64::INFINITY; 6],
        bias_scale: [0.; 6],
        chol,
        normal: [0.; 3],
        fov: [30f64.to_radians(); 2],
        saturation: 10.0,
        sensitivity: 0.,
        std: 0.,
        albedo: 0.,
        earth_radius: 6_378_137.0,
    }
}

fn mul(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
    [
        a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
        a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
        a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
        a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
    ]
}

/// Attitude that puts nadir (inertial -x) `off_deg` from the boresight
/// (body +x), turned about body y.
fn pointing(off_deg: f64) -> [f64; 4] {
    let half = off_deg.to_radians() / 2.;
    mul([half.cos(), 0., half.sin(), 0.], [0., 0., 0., 1.])
}

fn estimate(q: [f64; 4], ekf: bool) -> EstimateState {
    let psd = [[1e-12, 0., 0.], [0., 1e-12, 0.], [0., 0., 1e-12]];
    if !ekf {
        let mut p = [[0.0; 6]; 6];
        for (i, row) in p.iter_mut().enumerate() {
            row[i] = if i < 3 { SIGMA * SIGMA } else { 1e-8 };
        }
        return EstimateState::Mekf(
            crate::base::AttitudeEstimator::new(q, [0.; 3], p, psd, Vec::new()).unwrap(),
        );
    }
    // The EKF carries the covariance of the quaternion itself. For
    // q' = Exp(e) q the lift dq/de has rows -v/2 and (w I - [v x])/2.
    let (w, v) = (q[0], [q[1], q[2], q[3]]);
    let lift = [
        [-v[0] / 2., -v[1] / 2., -v[2] / 2.],
        [w / 2., v[2] / 2., -v[1] / 2.],
        [-v[2] / 2., w / 2., v[0] / 2.],
        [v[1] / 2., -v[0] / 2., w / 2.],
    ];
    let mut p = [[0.0; 7]; 7];
    for a in 0..4 {
        for b in 0..4 {
            p[a][b] = SIGMA * SIGMA * (0..3).map(|k| lift[a][k] * lift[b][k]).sum::<f64>();
        }
    }
    for i in 4..7 {
        p[i][i] = 1e-8;
    }
    EstimateState::Ekf(
        crate::attitude_ekf::AttitudeEKF::new(q, [0.; 3], p, psd, Vec::new()).unwrap(),
    )
}

/// Counts over TICKS + 1 ticks. Truth and estimate have nadir `truth_deg` and
/// `estimate_deg` off boresight; from tick `jump` on the truth is at
/// `later_deg`, and the fine sensor is switched off from tick `off_from` on.
fn run(
    truth_deg: f64,
    estimate_deg: f64,
    ekf: bool,
    jump: Option<(usize, f64)>,
    off_from: Option<usize>,
) -> Vec<f64> {
    let mut counts = [0; 8];
    counts[0] = 3;
    counts[5] = 2;
    let mut sampler = SimulationSampler::new(
        vec![spec(0), spec(5)],
        counts,
        Some(estimate(pointing(estimate_deg), ekf)),
        2_461_000.5,
        3,
        false,
    );
    assert_eq!(sampler.expected_width, 1);
    let runtime = runtime();
    for tick in 0..=TICKS {
        if off_from == Some(tick) {
            sampler.set_sensor_enabled(1, false);
        }
        let off = match jump {
            Some((at, later)) if tick >= at => later,
            _ => truth_deg,
        };
        let mut state = vec![0.0; 13];
        state[..4].copy_from_slice(&pointing(off));
        state[7] = 6_878_137.0;
        state[11] = 7_612.6;
        sampler
            .sample(&state, 0.1 * tick as f64, tick as u64, &runtime)
            .unwrap();
        sampler.record(true);
    }
    sampler.recorded_expected_missing.clone()
}

#[test]
fn count_grows_while_an_expected_reading_never_comes() {
    for ekf in [false, true] {
        // Estimate on boresight, truth 50 deg off: never a reading.
        let counts = run(50., 0., ekf, None, None);
        assert_eq!(counts.len(), TICKS + 1);
        for (tick, count) in counts.iter().enumerate() {
            assert_eq!(*count, tick as f64 + 1.0);
        }
        // 25 + 3 * 0.57 = 26.7 deg is inside the 30 deg edge.
        assert_eq!(run(50., 25., ekf, None, None)[TICKS], TICKS as f64 + 1.0);
    }
}

#[test]
fn count_stays_zero_when_no_reading_is_expected_or_one_arrives() {
    for ekf in [false, true] {
        // 29 + 3 * 0.57 = 30.7 deg is past the 30 deg edge: nothing expected.
        assert!(run(50., 29., ekf, None, None).iter().all(|c| *c == 0.0));
        // Tracking, and a target the estimate also has out of view.
        assert!(run(10., 10., ekf, None, None).iter().all(|c| *c == 0.0));
        assert!(run(50., 50., ekf, None, None).iter().all(|c| *c == 0.0));
    }
}

#[test]
fn count_restarts_when_a_reading_arrives_or_the_sensor_is_switched_off() {
    for ekf in [false, true] {
        let counts = run(50., 0., ekf, Some((8, 0.)), None);
        assert_eq!(counts[7], 8.0);
        assert!(counts[8..].iter().all(|c| *c == 0.0));
        let counts = run(50., 0., ekf, None, Some(5));
        assert_eq!(counts[4], 5.0);
        assert!(counts[5..].iter().all(|c| *c == 0.0));
    }
}

#[test]
fn skipped_rows_and_runs_without_an_estimator_record_nothing() {
    let mut counts = [0; 8];
    counts[5] = 2;
    let mut sampler = SimulationSampler::new(vec![spec(5)], counts, None, 2_461_000.5, 3, false);
    assert_eq!(sampler.expected_width, 0);
    sampler.record(false);
    assert!(sampler.recorded_expected_missing.is_empty());
    let mut sampler = SimulationSampler::new(
        vec![spec(5)],
        counts,
        Some(estimate(pointing(0.), false)),
        2_461_000.5,
        3,
        false,
    );
    sampler.record(false);
    assert!(sampler.recorded_expected_missing[0].is_nan());
}
