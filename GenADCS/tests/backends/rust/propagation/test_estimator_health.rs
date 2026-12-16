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
fn acquiring_determination_carries_its_held_mean_without_its_covariance() {
    let mut pending = prior();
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
    sampler
        .switch_estimator(Some(EstimateState::Mekf(prior())), None, false)
        .unwrap();
    let est = sampler.estimate.as_ref().unwrap();
    assert_eq!(est.rate(), pending.rate);
    assert_eq!(est.covariance_trace(), 0.0);
    assert_eq!(sampler.health, Health::Valid);
}
