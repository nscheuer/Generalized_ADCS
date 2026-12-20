//! Failure classification, latching and recovery of the attitude estimate.
use crate::base::AttitudeEstimator;
use crate::estimator_health::Health;
use crate::simulation_sampling::{EstimateState, SimulationSampler};
use obc_subsystem::EstimatorFailure;

fn prior() -> AttitudeEstimator {
    AttitudeEstimator::new(
        [1.0, 0.0, 0.0, 0.0],
        [0.0; 3],
        [[0.0; 6]; 6],
        [[0.0; 3]; 3],
        Vec::new(),
    )
    .unwrap()
}

#[test]
fn missing_geometry_is_retried_and_is_a_loss_only_after_acquisition() {
    let mut state = prior();
    state.covariance = [[f64::NAN; 6]; 6];
    let mut health = Health::Acquiring;
    let step = |h: Health, e: &AttitudeEstimator| {
        h.after_step(
            &EstimateState::Triad(e.clone()),
            Ok(()),
            EstimatorFailure::Raise,
            0.0,
            0,
        )
    };
    assert_eq!(step(health, &state).unwrap(), Health::Acquiring);
    state.covariance[0][0] = 1.0;
    assert!(step(health, &state).is_err());
    for row in &mut state.covariance[..3] {
        row[..3].fill(0.0);
    }
    health = step(health, &state).unwrap();
    assert_eq!(health, Health::Valid);
    let good = state.clone();
    state.covariance = [[f64::NAN; 6]; 6];
    health = step(health, &state).unwrap();
    assert_eq!(health, Health::Lost);
    assert_eq!(step(health, &good).unwrap(), Health::Valid);
}

#[test]
fn numerical_faults_stop_or_block_and_configuration_errors_always_stop() {
    let mut state = prior();
    state.covariance[4][4] = -1e-12;
    let check = |e: &AttitudeEstimator, policy| {
        Health::Valid.after_step(&EstimateState::Mekf(e.clone()), Ok(()), policy, 1.5, 3)
    };
    assert_eq!(
        check(&state, EstimatorFailure::Raise).unwrap(),
        Health::Valid
    );
    state.covariance[4][4] = -1e-9;
    let message = check(&state, EstimatorFailure::Raise).unwrap_err();
    assert!(
        message.contains("AttitudeMEKF") && message.contains("1.5") && message.contains("tick 3")
    );
    for policy in [EstimatorFailure::Zero, EstimatorFailure::Hold(2)] {
        for e in [
            state.clone(),
            AttitudeEstimator {
                quaternion: [0.0; 4],
                ..prior()
            },
            AttitudeEstimator {
                rate: [f64::INFINITY; 3],
                ..prior()
            },
        ] {
            assert_eq!(check(&e, policy).unwrap(), Health::Blocked);
        }
        let failed = |msg: &str| {
            Health::Valid.after_step(
                &EstimateState::Mekf(prior()),
                Err(msg.to_owned()),
                policy,
                0.0,
                0,
            )
        };
        assert_eq!(
            failed("covariance matrix is not positive definite").unwrap(),
            Health::Blocked
        );
        assert_eq!(
            failed("invalid sensor offset").unwrap_err(),
            "invalid sensor offset"
        );
    }
}

#[test]
fn blocked_filter_cannot_pass_its_mean_through_a_disabled_mode() {
    let mut broken = prior();
    broken.rate = [f64::NAN; 3];
    let mut sampler = SimulationSampler::new(
        vec![],
        [0; 8],
        Some(EstimateState::Mekf(broken)),
        2461000.5,
        0,
        false,
    );
    sampler.health = Health::Blocked;
    sampler.switch_estimator(None, None, false).unwrap();
    assert!(sampler.health.failed());
    sampler
        .switch_estimator(Some(EstimateState::Mekf(prior())), None, false)
        .unwrap();
    let est = sampler.estimate.as_ref().unwrap();
    assert_eq!(est.rate(), [0.0; 3]);
    assert!(sampler.health.failed());
    assert_eq!(
        sampler
            .health
            .after_step(est, Ok(()), EstimatorFailure::Zero, 1.0, 1)
            .unwrap(),
        Health::Valid
    );
}

#[test]
fn sequential_ukf_rejects_unrecoverable_covariance() {
    use crate::attitude_sequential_ukf::sigma_points;
    let e = prior();
    // A corrupt cross term overflows even after scaling to correlations.
    // This must not yield plausible sigma points from just the diagonal.
    let mut p = [[0.0; 6]; 6];
    p[0][0] = 1e-200;
    p[1][1] = 1e-200;
    p[0][1] = 1e200;
    p[1][0] = 1e200;
    let failure = sigma_points(e.quaternion, e.rate, p, 1.0, 2.0, 0.0).unwrap_err();
    assert_eq!(failure, "covariance matrix is not positive definite");
}

#[test]
fn acquiring_determination_carries_attitude_and_only_a_valid_gyro_rate() {
    for gyro_valid in [false, true] {
        let mut pending = prior();
        pending.quaternion = [0.8, 0.0, 0.6, 0.0];
        pending.rate = [0.02, -0.03, 0.01];
        pending.covariance = [[f64::NAN; 6]; 6];
        let mut sampler = SimulationSampler::new(
            vec![],
            [0; 8],
            Some(EstimateState::Triad(pending.clone())),
            2461000.5,
            0,
            false,
        );
        assert_eq!(sampler.health, Health::Acquiring);
        // A gyro can report a valid rate before TRIAD acquires two directions.
        sampler.gyro_valid = gyro_valid;
        let mut filter = prior();
        filter.rate = [-0.1, 0.0, 0.0];
        filter.covariance[4][4] = 0.125;
        let expected_rate = if gyro_valid {
            pending.rate
        } else {
            filter.rate
        };
        sampler
            .switch_estimator(Some(EstimateState::Mekf(filter)), None, false)
            .unwrap();
        let est = sampler.estimate.as_ref().unwrap();
        assert_eq!(est.quaternion(), pending.quaternion);
        assert_eq!(est.rate(), expected_rate);
        assert_eq!(est.covariance_trace(), 0.125);
        assert_eq!(sampler.health, Health::Valid);
    }
}

#[test]
fn augmented_ukf_factor_failure_reaches_the_fault_policy() {
    use crate::attitude_mekf::SensorConfig;
    use crate::augmented_attitude_mekf::{AugmentedMeta, AugmentedRuntimeState};
    use crate::augmented_attitude_ukf::{step_diagnostics, AugmentedUkfRuntimeState};

    // Force a broken internal covariance just before a valid gyro reading.
    // The entries are finite, but normalizing the cross term overflows.
    let mut p = vec![0.0; 81];
    p[0] = 1e-200;
    p[10] = 1e-200;
    p[1] = 1e200;
    p[9] = 1e200;
    let meta = AugmentedMeta {
        n_bias: 3,
        n_aug: 3,
        estimate_inertia: false,
        idx_inertia: 0,
        estimate_residual_dipole: false,
        idx_dipole: 0,
        estimate_external_torque: false,
        idx_torque: 0,
    };
    let q = [1.0, 0.0, 0.0, 0.0];
    let mut noise = [[0.0; 6]; 6];
    for (i, row) in noise.iter_mut().enumerate().take(3) {
        row[i] = 1e-4;
    }
    let gyro = SensorConfig {
        code: vec![0],
        enabled: vec![true],
        offsets: vec![0],
        orientation: vec![q],
        misalignment: vec![q],
        bias: vec![[0.0; 6]],
        noise_cholesky: vec![noise],
        ..Default::default()
    };
    let zero = [0.0; 3];
    let inertia = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let mut ukf = AugmentedUkfRuntimeState {
        base: AugmentedRuntimeState {
            quaternion: q,
            rate: zero,
            aug_state: zero.to_vec(),
            covariance: p,
            n_total: 9,
            acceleration_psd: [zero; 3],
            aug_psd: zero.to_vec(),
            aug_meta: meta,
            sensor_bias_map: vec![[0, 3]],
            nominal_inertia: inertia,
        },
        alpha: 1.0,
        beta: 2.0,
        kappa: -6.0,
        fine_sensor_underweighting: true,
    };
    let update = step_diagnostics(&mut ukf, 0.0, &[0.1, 0.0, 0.0], &gyro, zero, zero, zero)
        .map(|_| ())
        .map_err(str::to_owned);
    let state = EstimateState::AugmentedUkf(ukf);
    let check = |policy| Health::Valid.after_step(&state, update.clone(), policy, 1.0, 1);
    let message = check(EstimatorFailure::Raise).unwrap_err();
    assert!(message.contains("AugmentedAttitudeUKF") && message.contains("tick 1"));
    for policy in [EstimatorFailure::Zero, EstimatorFailure::Hold(2)] {
        assert_eq!(check(policy).unwrap(), Health::Blocked);
    }
}

#[test]
fn square_root_correction_only_skips_a_singular_innovation() {
    use crate::augmented_attitude_srukf::cholupdate_dyn;
    use crate::innovation::srukf_correction;

    // A singular innovation is local to the reading. The state is unchanged.
    let singular = cholupdate_dyn(&[0.0], &[0.0], 1, -1.0, true);
    assert_eq!(srukf_correction(singular), Ok(None));
    let good = cholupdate_dyn(&[5.0], &[3.0], 1, -1.0, false);
    assert_eq!(srukf_correction(good), Ok(Some(vec![4.0])));

    // A state downdate that overflows during repair must reach Health.
    let failed = cholupdate_dyn(&[0.0], &[1e200], 1, -1.0, false);
    let reason = srukf_correction(failed).unwrap_err();
    assert_eq!(reason, "UKF covariance must be finite");
}
