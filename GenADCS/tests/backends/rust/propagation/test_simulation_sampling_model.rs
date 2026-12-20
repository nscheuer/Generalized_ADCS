//! Each estimator measures through its own model satellite's sensors, not the
//! plant's.
//!
//! A star tracker mounted without misalignment reads the true attitude. A
//! filter that believes it is misaligned by M solves C(M) C(q_est) = C(q), so
//! one confident update leaves C(q_est) = C(M)^T C(q). C(q) is the
//! inertial-to-body DCM of a scalar-first quaternion, coded here by hand.
use crate::base::AttitudeEstimator;
use crate::simulation_sampling::{EstimateState, ModelSatellite, SensorSpec, SimulationSampler};
use crate::Runtime;

type M3 = [[f64; 3]; 3];

fn dcm(q: [f64; 4]) -> M3 {
    let n = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    let (w, x, y, z) = (q[0] / n, q[1] / n, q[2] / n, q[3] / n);
    let vv = x * x + y * y + z * z;
    let v = [x, y, z];
    let skew = [[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]];
    let mut c = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            c[i][j] = 2.0 * v[i] * v[j] + 2.0 * w * skew[i][j];
        }
        c[i][i] += w * w - vv;
    }
    c
}

fn mul_t(a: &M3, b: &M3) -> M3 {
    // a * b^T
    let mut c = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            c[i][j] = (0..3).map(|k| a[i][k] * b[j][k]).sum();
        }
    }
    c
}

fn t_mul(a: &M3, b: &M3) -> M3 {
    // a^T * b
    let mut c = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            c[i][j] = (0..3).map(|k| a[k][i] * b[k][j]).sum();
        }
    }
    c
}

fn angle(c: &M3) -> f64 {
    (0.5 * (c[0][0] + c[1][1] + c[2][2] - 1.0)).clamp(-1.0, 1.0).acos()
}

/// The star tracker's Sun exclusion needs the DE421 ephemeris.
fn ephemeris() -> ephemeris_native::NativeEphemeris {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../../kernels/environment/ephemeris/de421/de421.bsp");
    ephemeris_native::NativeEphemeris::from_path(&path).unwrap()
}

fn runtime() -> Runtime {
    let inertia = [[0.03, 0.0, 0.0], [0.0, 0.04, 0.0], [0.0, 0.0, 0.05]];
    let inverse = [[1.0 / 0.03, 0.0, 0.0], [0.0, 1.0 / 0.04, 0.0], [0.0, 0.0, 1.0 / 0.05]];
    Runtime {
        mu: 3.986_004_418e14,
        radius: 6_378_137.0,
        mass: 4.0,
        inertia,
        inverse_inertia: inverse,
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
        wheel_axes: vec![[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        wheel_inertias: vec![1e-5; 3],
        inverse_bus_inertia: inverse,
        wheel_commands: vec![0.0; 3],
        wheel_max_momentum: vec![0.05; 3],
        mtq_axes: Vec::new(),
        mtq_max_dipole: Vec::new(),
        dipole_commands: Vec::new(),
        thruster_axes: Vec::new(),
        thruster_arms: Vec::new(),
        thruster_thrust: Vec::new(),
        thruster_enabled: Vec::new(),
    }
}

/// A star tracker (kind 2) with 1e-7 rad (1 sigma) noise.
fn tracker(mis: [f64; 4]) -> SensorSpec {
    let mut chol = [[0.0; 6]; 6];
    for (i, row) in chol.iter_mut().enumerate().take(3) {
        row[i] = 1e-7;
    }
    SensorSpec {
        kind: 2,
        offset: 0,
        enabled: true,
        ori: [1., 0., 0., 0.],
        mis,
        bias: [0.; 6],
        bias_drift: [0.; 6],
        bias_std: [0.; 6],
        bias_lower: [f64::NEG_INFINITY; 6],
        bias_upper: [f64::INFINITY; 6],
        bias_scale: [0.; 6],
        chol,
        normal: [0.; 3],
        fov: [0.1, 0.], // 0.1 rad Sun and Earth exclusion cone
        saturation: 10.0,
        sensitivity: 0.,
        std: 0.,
        albedo: 0.,
        earth_radius: 6_378_137.0,
    }
}

fn model(specs: Vec<SensorSpec>, wheels: usize) -> ModelSatellite {
    ModelSatellite {
        specs,
        inertia: runtime().inertia,
        wheel_axes: vec![[1.0, 0.0, 0.0]; wheels],
        wheel_inertias: vec![1e-5; wheels],
        wheel_max_torque: vec![5e-3; wheels],
        wheel_max_momentum: vec![0.1; wheels],
        mtq_axes: Vec::new(),
        mtq_max_dipole: Vec::new(),
        disturbances: Default::default(),
    }
}

fn estimate_after_one_update(model: Option<ModelSatellite>, q_true: [f64; 4]) -> [f64; 4] {
    let mut r = runtime();
    r.ephemeris = Some(ephemeris());
    let mut p = [[0.0; 6]; 6];
    for (i, row) in p.iter_mut().enumerate() {
        row[i] = if i < 3 { 1e-2 } else { 1e-4 };
    }
    let psd = [[1e-8, 0.0, 0.0], [0.0, 1e-8, 0.0], [0.0, 0.0, 1e-8]];
    let mekf = AttitudeEstimator::new(q_true, [0.0; 3], p, psd, Vec::new()).unwrap();
    let mut counts = [0; 8];
    counts[2] = 4;
    let mut sampler = SimulationSampler::new(
        vec![tracker([1.0, 0.0, 0.0, 0.0])],
        counts,
        Some(EstimateState::Mekf(mekf)),
        2_461_000.5,
        7,
        false,
    );
    if let Some(m) = model {
        sampler = sampler.with_model(m, &r).unwrap();
    }
    let mut y = vec![0.0; 16];
    y[..4].copy_from_slice(&q_true);
    y[7] = 7e6;
    y[11] = 7.5e3;
    sampler.sample(&y, 0.0, 0, &r).unwrap();
    let e = sampler.estimate_slice();
    [e[0], e[1], e[2], e[3]]
}

#[test]
fn estimator_uses_model_misalignment() {
    let tilt: f64 = 1e-3;
    let mis = [(tilt / 2.0).cos(), 0.0, 0.0, (tilt / 2.0).sin()];
    let n = (0.81_f64 + 0.01 + 0.09 + 0.04).sqrt();
    let q_true = [0.9 / n, 0.1 / n, -0.3 / n, 0.2 / n];

    let own = estimate_after_one_update(None, q_true);
    assert!(angle(&mul_t(&dcm(own), &dcm(q_true))) < 1e-6);

    let believed = estimate_after_one_update(Some(model(vec![tracker(mis)], 3)), q_true);
    let expected = t_mul(&dcm(mis), &dcm(q_true));
    assert!(angle(&mul_t(&dcm(believed), &expected)) < 1e-6);
    assert!((angle(&mul_t(&dcm(believed), &dcm(q_true))) - tilt).abs() < 1e-6);
}

#[test]
fn model_must_list_the_same_devices() {
    let r = runtime();
    let sampler = || {
        let mut counts = [0; 8];
        counts[2] = 4;
        SimulationSampler::new(vec![tracker([1.0, 0.0, 0.0, 0.0])], counts, None, 2_461_000.5, 7, false)
    };
    assert!(sampler().with_model(model(Vec::new(), 3), &r).is_err());
    assert!(sampler()
        .with_model(model(vec![tracker([1.0, 0.0, 0.0, 0.0])], 2), &r)
        .is_err());
    let ok = sampler()
        .with_model(model(vec![tracker([1.0, 0.0, 0.0, 0.0])], 3), &r)
        .unwrap();
    assert!(ok.estimator_model.is_some() && ok.controller_model.is_some());
}

/// Two estimators of one run, each with its own model: a switch changes the
/// measurement model with the estimator. After a reset and one confident
/// update, estimator k reports C(M_k)^T C(q); one without a model reports
/// C(q).
#[test]
fn each_estimator_keeps_its_own_model() {
    let (tilt_a, tilt_b): (f64, f64) = (1e-3, 3e-3);
    let mis_a = [(tilt_a / 2.0).cos(), 0.0, 0.0, (tilt_a / 2.0).sin()];
    let mis_b = [(tilt_b / 2.0).cos(), (tilt_b / 2.0).sin(), 0.0, 0.0];
    let n = (0.81_f64 + 0.01 + 0.09 + 0.04).sqrt();
    let q_true = [0.9 / n, 0.1 / n, -0.3 / n, 0.2 / n];
    let mut r = runtime();
    r.ephemeris = Some(ephemeris());
    let mut p = [[0.0; 6]; 6];
    for (i, row) in p.iter_mut().enumerate() {
        row[i] = if i < 3 { 1e-2 } else { 1e-4 };
    }
    let psd = [[1e-8, 0.0, 0.0], [0.0, 1e-8, 0.0], [0.0, 0.0, 1e-8]];
    let prior =
        || EstimateState::Mekf(AttitudeEstimator::new(q_true, [0.0; 3], p, psd, Vec::new()).unwrap());
    let mut counts = [0; 8];
    counts[2] = 4;
    let mut sampler = SimulationSampler::new(
        vec![tracker([1.0, 0.0, 0.0, 0.0])],
        counts,
        Some(prior()),
        2_461_000.5,
        7,
        false,
    );
    let mut y = vec![0.0; 16];
    y[..4].copy_from_slice(&q_true);
    y[7] = 7e6;
    y[11] = 7.5e3;
    let cases = [
        (Some(mis_a), mis_a),
        (Some(mis_b), mis_b),
        (None, [1.0, 0.0, 0.0, 0.0]),
        (Some(mis_a), mis_a),
    ];
    for (tick, (believed, mis)) in cases.into_iter().enumerate() {
        // What the control loop does on a switch: the slot's model, then the
        // slot's estimator at its prior.
        sampler.set_estimator_model(believed.map(|m| model(vec![tracker(m)], 3)));
        sampler.switch_estimator(Some(prior()), None, true).unwrap();
        sampler.sample(&y, tick as f64, tick as u64, &r).unwrap();
        let e = sampler.estimate_slice();
        let expected = t_mul(&dcm(mis), &dcm(q_true));
        assert!(angle(&mul_t(&dcm([e[0], e[1], e[2], e[3]]), &expected)) < 1e-6);
    }
}

/// A hardware mask switches the plant's sensor; the model follows it.
#[test]
fn model_keeps_the_plant_enable_flags() {
    let r = runtime();
    let mut counts = [0; 8];
    counts[2] = 4;
    let mut sampler = SimulationSampler::new(
        vec![tracker([1.0, 0.0, 0.0, 0.0])],
        counts,
        None,
        2_461_000.5,
        7,
        false,
    );
    sampler.set_sensor_enabled(0, false);
    sampler = sampler
        .with_model(model(vec![tracker([1.0, 0.0, 0.0, 0.0])], 3), &r)
        .unwrap();
    assert!(!sampler.estimator_config.enabled[0]);
    sampler.set_estimator_model(None);
    assert!(!sampler.estimator_config.enabled[0]);
}

#[test]
fn bus_inertia_removes_rotor_spin_inertia() {
    let m = ModelSatellite {
        specs: Vec::new(),
        inertia: [[0.03, 0.001, 0.0], [0.001, 0.04, 0.0], [0.0, 0.0, 0.05]],
        wheel_axes: vec![[0.6, 0.0, 0.8], [0.0, 1.0, 0.0]],
        wheel_inertias: vec![2e-4, 1e-4],
        wheel_max_torque: vec![1e-3, 1e-3],
        wheel_max_momentum: vec![0.1, 0.1],
        mtq_axes: Vec::new(),
        mtq_max_dipole: Vec::new(),
        disturbances: Default::default(),
    };
    // J - 2e-4 [0.36 0 0.48; 0 0 0; 0.48 0 0.64] - 1e-4 e_y e_y^T.
    let expected = [
        [0.03 - 0.72e-4, 0.001, -0.96e-4],
        [0.001, 0.04 - 1e-4, 0.0],
        [-0.96e-4, 0.0, 0.05 - 1.28e-4],
    ];
    let bus = m.bus_inertia();
    for i in 0..3 {
        for j in 0..3 {
            assert!((bus[i][j] - expected[i][j]).abs() < 1e-18);
        }
    }
}

#[test]
fn augmented_filters_integrate_impulses_once_across_a_thruster_switch() {
    use crate::augmented_attitude_mekf::{AugmentedMeta, AugmentedRuntimeState};
    use crate::augmented_attitude_srukf::AugmentedSrukfRuntimeState;
    use crate::augmented_attitude_ukf::AugmentedUkfRuntimeState;
    use crate::process_model::{ProcessModel, THRUSTER};

    let mut r = runtime();
    r.wheel_commands[0] = 0.003; // Requested for 1 s, saturated before 0.25 s.
    r.wheel_max_momentum[0] = 0.002;
    r.thruster_arms = vec![[1., 0., 0.]];
    r.thruster_axes = vec![[0., 1., 0.]];
    r.thruster_thrust = vec![3e-4];
    r.thruster_enabled = vec![true];
    let mut axes = r.wheel_axes.clone();
    axes.swap(0, 2); // The estimated wheel 0 axis is z, the plant's is x.
    let model = ProcessModel::new(
        THRUSTER,
        r.inertia,
        axes,
        vec![0.; 3],
        vec![],
        &[0.; 3],
        vec![],
        vec![],
        vec![],
        vec![],
        vec![],
        [0.; 3],
        r.mu,
    )
    .unwrap();
    let mut base = AugmentedRuntimeState {
        quaternion: [1., 0., 0., 0.],
        rate: [0.; 3],
        nominal_inertia: r.inertia,
        n_total: 9,
        covariance: vec![0.; 81],
        aug_state: vec![0., 0., 2e-4],
        aug_psd: vec![0.; 3],
        acceleration_psd: [[0.; 3]; 3],
        aug_meta: AugmentedMeta {
            n_bias: 0,
            n_aug: 3,
            estimate_inertia: false,
            idx_inertia: 0,
            estimate_residual_dipole: false,
            idx_dipole: 0,
            estimate_external_torque: true,
            idx_torque: 0,
        },
        sensor_bias_map: vec![],
    };
    base.covariance[80] = 4e-10; // Only the unknown z torque has uncertainty.
    for estimator in [
        EstimateState::AugmentedMekf(base.clone()),
        EstimateState::AugmentedUkf(AugmentedUkfRuntimeState {
            base: base.clone(),
            alpha: 1.,
            beta: 2.,
            kappa: -6.,
            fine_sensor_underweighting: true,
        }),
        EstimateState::AugmentedSrukf(AugmentedSrukfRuntimeState {
            base,
            alpha: 1.,
            beta: 2.,
            kappa: -6.,
            fine_sensor_underweighting: true,
        }),
    ] {
        let mut sampler = SimulationSampler::with_process(
            vec![],
            [0; 8],
            Some(estimator),
            Some(model.clone()),
            2461000.5,
            1,
            false,
        );
        let mut y = vec![0.; 16];
        y[0] = 1.;
        y[7] = 7e6;
        y[13] = -0.00195;
        r.thruster_enabled[0] = true;
        sampler.sample(&y, 0., 0, &r).unwrap();
        y[13] = -0.002;
        sampler.end_command_interval(0.25, &y, &r, false, None);
        r.thruster_enabled[0] = false;
        sampler.sample(&y, 1., 1, &r).unwrap();
        let out = sampler.estimate_slice();
        // Delta omega = (unknown torque * 1 s + thruster * 0.25 s - delta h) / Jz.
        assert!(out[4].abs() < 1e-12 && out[5].abs() < 1e-12);
        let rate = (2e-4 + 0.25 * 3e-4 + 5e-5) / 0.05;
        assert!((out[6] - rate).abs() < 1e-12, "rate = {}", out[6]);
        // Two spans share the same unknown torque, so uncertainty scales
        // with the square of the whole elapsed time.
        let variance = 4e-10 / 0.05_f64.powi(2);
        assert!((out[95] - variance).abs() < 1e-14, "variance = {}", out[95]);
    }
}

#[test]
fn covariance_trace_reads_the_live_diagonal_including_the_last_state() {
    use crate::attitude_ekf::AttitudeEKF;
    use crate::augmented_attitude_mekf::{AugmentedAttitudeMEKF, PsdSpec};

    fn covariance<const N: usize>() -> [[f64; N]; N] {
        let mut p = [[0.125; N]; N];
        for (i, row) in p.iter_mut().enumerate() {
            row[i] = (i + 1) as f64;
        }
        p
    }

    let q = [1.0, 0.0, 0.0, 0.0];
    let w = [0.0; 3];
    let psd = [[0.0; 3]; 3];
    let sampler = |estimate| SimulationSampler::new(vec![], [0; 8], estimate, 2_461_000.5, 7, false);
    assert!(sampler(None).covariance_trace().is_nan());

    let plain = AttitudeEstimator::new(q, w, covariance(), psd, vec![]).unwrap();
    let mut live = sampler(Some(EstimateState::Mekf(plain)));
    assert_eq!(live.covariance_trace(), 21.0);
    // The seeded row still holds the original matrix. Only the live state changed.
    for last in [12.0, f64::INFINITY, f64::NAN] {
        let Some(EstimateState::Mekf(b)) = &mut live.estimate else {
            unreachable!()
        };
        b.covariance[5][5] = last;
        if last.is_nan() {
            assert!(live.covariance_trace().is_nan());
        } else {
            assert_eq!(live.covariance_trace(), 15.0 + last);
        }
    }

    let ekf = AttitudeEKF::new(q, w, covariance(), psd, vec![]).unwrap();
    assert_eq!(sampler(Some(EstimateState::Ekf(ekf))).covariance_trace(), 28.0);

    let augmented = AugmentedAttitudeMEKF::new(
        q, w, covariance::<9>().map(|row| row.to_vec()).to_vec(), psd,
        PsdSpec::Scalar(0.0), None,
        false, None, PsdSpec::Scalar(0.0),
        false, None, PsdSpec::Scalar(0.0),
        true, None, PsdSpec::Scalar(0.0),
        Some(runtime().inertia), vec![],
    )
    .unwrap()
    .into_runtime_state(&[], None)
    .unwrap();
    let live = sampler(Some(EstimateState::AugmentedMekf(augmented)));
    assert_eq!(live.covariance_trace(), 45.0);
}

#[test]
fn augmented_wheel_ramp_preserves_inertial_momentum() {
    use crate::augmented_attitude_mekf::{AugmentedAttitudeMEKF, PsdSpec};
    use crate::process_model::ProcessModel;

    let mut r = runtime();
    r.inertia = [[0.04, 0., 0.], [0., 0.04, 0.], [0., 0., 0.04]];
    r.wheel_commands[2] = 0.004;
    r.wheel_max_momentum[2] = 0.002;
    let model = ProcessModel::new(
        0,
        r.inertia,
        r.wheel_axes.clone(),
        vec![0.; 3],
        vec![],
        &[0.; 3],
        vec![],
        vec![],
        vec![],
        vec![],
        vec![],
        [0.; 3],
        r.mu,
    )
    .unwrap();
    let base = AugmentedAttitudeMEKF::new(
        [1., 0., 0., 0.],
        [0.15, 0., 0.],
        vec![vec![0.; 12]; 12],
        [[0.; 3]; 3],
        PsdSpec::Scalar(0.),
        None,
        true,
        Some([0.04, 0.04, 0.04, 0., 0., 0.]),
        PsdSpec::Scalar(0.),
        false,
        None,
        PsdSpec::Scalar(0.),
        false,
        None,
        PsdSpec::Scalar(0.),
        Some(r.inertia),
        vec![],
    )
    .unwrap()
    .into_runtime_state(&[], None)
    .unwrap();

    for process in [Some(model), None] {
        let dynamics = process.is_some();
        let mut sampler = SimulationSampler::with_process(
            vec![],
            [0; 8],
            Some(EstimateState::AugmentedMekf(base.clone())),
            process,
            2461000.5,
            1,
            false,
        );
        let mut y = vec![0.; 16];
        y[0] = 1.;
        y[7] = 7e6;
        y[15] = 0.002;
        sampler.sample(&y, 0., 0, &r).unwrap();
        y[15] = -0.002;
        sampler.sample(&y, 1., 1, &r).unwrap();
        // For a spherical body, wx + i wy rotates by integral(hz / J) = 0.
        // The wheel delivers 0.004 N m s to the body across the full ramp.
        let out = sampler.estimate_slice();
        assert!(out[5].abs() < 1e-7, "wy = {}", out[5]);
        assert!((out[6] - 0.1).abs() < 1e-12);
        if dynamics {
            // C(t) = Rz(integral(hz / J)) exp(-[H_inertial / J]x t).
            // The rotation axis ends in the xz plane. Holding h at zero
            // throughout the interval would instead leave a y component.
            assert!(out[2].abs() < 1e-7, "qy = {}", out[2]);
        }
        // The same request now does nothing at the stop. Precession
        // continues at hz / J = -0.05 rad/s without another axial impulse.
        sampler.sample(&y, 2., 2, &r).unwrap();
        let out = sampler.estimate_slice();
        assert!((out[5] + 0.15 * 0.05_f64.sin()).abs() < 1e-7);
        assert!((out[6] - 0.1).abs() < 1e-12);
    }
}
