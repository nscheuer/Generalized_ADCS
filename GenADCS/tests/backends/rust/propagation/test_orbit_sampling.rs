//! The simulation sampler runs the orbit estimator on the GNSS readings and,
//! when selected, hands its estimate to the attitude references and the goal.
use crate::simulation_sampling::{SensorSpec, SimulationSampler};
use crate::{BodyDisturbances, Runtime};
use adcs_subsystem::estimator::orbit_estimator::orbit_ekf::orbit_ekf;
use adcs_subsystem::estimator::orbit_estimator::orbit_gnss::orbit_gnss;
use numpy::PyArrayMethods;
use pyo3::types::PyDictMethods;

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
        body_disturbances: BodyDisturbances::default(),
    }
}

fn spec(kind: usize, sigma: f64) -> SensorSpec {
    let mut chol = [[0.0; 6]; 6];
    for (i, row) in chol.iter_mut().enumerate() {
        row[i] = sigma;
    }
    SensorSpec {
        kind,
        offset: 0,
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
        fov: [1.5, 1.5],
        saturation: f64::INFINITY,
        sensitivity: 0.,
        std: 0.,
        albedo: 0.,
        earth_radius: 6378137.0,
    }
}

/// A fine Earth sensor (kind 5) and a GNSS with 1 km noise.
fn sampler() -> SimulationSampler {
    let mut counts = [0; 8];
    counts[5] = 2;
    counts[6] = 6;
    SimulationSampler::new(
        vec![spec(5, 1e-6), spec(6, 1.0e3)],
        counts,
        None,
        2_461_000.5,
        3,
        false,
    )
}

fn state() -> Vec<f64> {
    let mut y = vec![0.0; 13];
    y[0] = 1.0;
    y[7] = 7.0e6;
    y[11] = 7.5e3;
    y
}

#[test]
fn pass_through_estimate_drives_the_references_and_the_goal() {
    let mut s = sampler();
    s.set_orbit_estimator(orbit_gnss("sensor", Vec::new()).unwrap(), true)
        .unwrap();
    let y = state();
    s.sample(&y, 0.0, 0, &runtime()).unwrap();
    s.record(true);
    let reading = s.readings_flat()[2..8].to_vec();
    let orbit = s.orbit.as_ref().unwrap();
    assert_eq!(orbit.recorded[..6], reading[..]);
    assert!((orbit.recorded[6] - 1.0e6).abs() < 1e-6);
    assert!((reading[0] - y[7]).abs() > 1.0);
    // The Earth-sensor reference is minus the estimated position.
    for i in 0..3 {
        assert_eq!(s.estimator_config.reference[0][i], -reading[i]);
    }
    let mut goal = Vec::new();
    s.goal_state_into(&y, &mut goal);
    assert_eq!(goal[7..13], reading[..]);
    assert_eq!(goal[..7], y[..7]);
}

#[test]
fn sensor_only_field_follows_the_selected_orbit_for_attitude_references() {
    let y = state();
    let mut counts = [0; 8];
    counts[1] = 3;
    counts[6] = 6;
    let mut s = SimulationSampler::new(
        vec![spec(1, 0.0), spec(6, 1.0e3)],
        counts,
        None,
        2_461_000.5,
        3,
        false,
    );
    s.sampling_magnetic = Some(magnetic_native::NativeMagneticField::wmm().unwrap());
    s.set_orbit_estimator(orbit_gnss("sensor", Vec::new()).unwrap(), true)
        .unwrap();
    s.sample(&y, 0.0, 0, &runtime()).unwrap();
    // Identity attitude and mounting. The magnetometer sees truth, but
    // noisy GNSS moves the reference position by hundreds of metres.
    let measured = &s.readings_flat()[..3];
    let reference = s.estimator_config.reference[0];
    assert!(measured.iter().all(|x| x.is_finite()));
    assert!(reference.iter().all(|x| x.is_finite()));
    assert!(measured
        .iter()
        .zip(reference)
        .any(|(a, b)| (a - b).abs() > 1e-12));
    // Check which position is passed to WMM, whose field values are
    // tested independently against the published NOAA samples.
    let model = s.sampling_magnetic.as_ref().unwrap();
    let estimated = s.orbit.as_ref().unwrap().estimate.position;
    assert_eq!(
        reference,
        model.field_inertial_tesla(estimated, 2_461_000.5).unwrap()
    );
}

#[test]
fn truth_option_keeps_the_true_orbit_and_still_records() {
    let mut s = sampler();
    s.set_orbit_estimator(orbit_gnss("sensor", Vec::new()).unwrap(), false)
        .unwrap();
    let y = state();
    s.sample(&y, 0.0, 0, &runtime()).unwrap();
    s.record(true);
    assert!(s.orbit.as_ref().unwrap().recorded[0].is_finite());
    for i in 0..3 {
        assert_eq!(s.estimator_config.reference[0][i], -y[7 + i]);
    }
    let mut goal = Vec::new();
    s.goal_state_into(&y, &mut goal);
    assert_eq!(goal, y);
}

#[test]
fn ekf_predicts_over_the_time_between_samples_and_records_nan_rows() {
    let mut s = sampler();
    let p = std::array::from_fn(|i| std::array::from_fn(|j| if i == j { 1.0e6 } else { 0.0 }));
    let ekf = orbit_ekf(
        [7.0e6, 0.0, 0.0],
        [0.0, 7.5e3, 0.0],
        p,
        [[0.0; 6]; 6],
        0,
        "sensor",
        Vec::new(),
    )
    .unwrap();
    s.set_orbit_estimator(ekf, true).unwrap();
    let y = state();
    s.sample(&y, 0.0, 0, &runtime()).unwrap();
    s.record(true);
    s.record(false);
    assert!(s.orbit.as_ref().unwrap().estimate.predicted);
    assert!(s.orbit.as_ref().unwrap().recorded[42..84]
        .iter()
        .all(|v| v.is_nan()));
    s.sample(&y, 10.0, 1, &runtime()).unwrap();
    s.record(true);
    assert_eq!(s.orbit.as_ref().unwrap().recorded.len(), 3 * 42);
    assert!(s.orbit.as_ref().unwrap().recorded[84].is_finite());
}

#[test]
fn an_orbit_estimator_needs_a_gnss_sensor() {
    let mut counts = [0; 8];
    counts[5] = 2;
    let mut s = SimulationSampler::new(vec![spec(5, 1e-6)], counts, None, 2_461_000.5, 0, false);
    assert!(s
        .set_orbit_estimator(orbit_gnss("sensor", Vec::new()).unwrap(), true)
        .is_err());
}

#[test]
fn gnss_switch_refreshes_readings_and_preserves_each_sensors_noise() {
    let mut counts = [0; 8];
    counts[6] = 12;
    let mut second = spec(6, 3.0);
    second.offset = 6;
    second.chol[1][0] = 0.5;
    let mut s = SimulationSampler::new(
        vec![spec(6, 2.0), second],
        counts,
        None,
        2_461_000.5,
        3,
        false,
    );
    s.set_orbit_estimator(orbit_gnss("sensor", Vec::new()).unwrap(), true)
        .unwrap();
    let mut y = state();
    y.extend_from_slice(&[0.3, -0.1]);
    let mut goal = Vec::with_capacity(y.len());
    let buffer = goal.as_ptr();
    for tick in 0..3 {
        let first = tick != 1;
        s.set_sensor_enabled(0, first);
        s.sample(&y, tick as f64, tick, &runtime()).unwrap();
        s.goal_state_into(&y, &mut goal);
        let offset = if first { 0 } else { 6 };
        assert_eq!(goal.as_ptr(), buffer);
        assert_eq!(goal[7..13], s.readings_flat()[offset..offset + 6]);
        assert_eq!(goal[13..], y[13..]);
        let covariance = &s.orbit.as_ref().unwrap().estimate.covariance;
        assert_eq!(covariance[0][0], if first { 4.0 } else { 9.0 });
        assert_eq!(covariance[0][1], if first { 0.0 } else { 1.5 });
    }
}

#[test]
fn completed_sensor_histories_transfer_their_buffers_to_numpy() {
    let mut s = sampler();
    s.sample(&state(), 0.0, 0, &runtime()).unwrap();
    s.record(true);
    s.record(false);
    let clean = s.recorded_clean[6].as_ptr();
    let reading = s.recorded_reading[6].as_ptr();
    let fix = s.recorded_reading[6][0];

    pyo3::Python::initialize();
    pyo3::Python::attach(|py| {
        let output = crate::sensor_sampling_py::sampler_to_pydict(py, s).unwrap();
        for (name, ptr) in [("gnss_clean", clean), ("gnss_reading", reading)] {
            let field = output
                .bind(py)
                .cast::<pyo3::types::PyDict>()
                .unwrap()
                .get_item(name)
                .unwrap()
                .unwrap();
            let array = field.cast::<numpy::PyArray2<f64>>().unwrap();
            assert_eq!(array.data().cast_const(), ptr);
            let rows = array.readonly();
            let view = rows.as_array();
            assert_eq!(view.shape(), [2, 6]);
            assert!(view.row(1).iter().all(|value| value.is_nan()));
            if name == "gnss_reading" {
                assert_eq!(view[[0, 0]], fix);
            }
        }
    });
}
