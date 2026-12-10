use super::augmented_attitude_mekf::{AugmentedAttitudeMEKF, PsdSpec};

fn estimator(dim: usize) -> AugmentedAttitudeMEKF {
    let covariance = (0..dim)
        .map(|i| (0..dim).map(|j| if i == j { 0.1 } else { 0.0 }).collect())
        .collect();
    let psd = [[1e-5, 0.0, 0.0], [0.0, 1e-5, 0.0], [0.0, 0.0, 1e-5]];
    AugmentedAttitudeMEKF::new(
        [1.0, 0.0, 0.0, 0.0],
        [0.0; 3],
        covariance,
        psd,
        PsdSpec::Scalar(0.0),
        None,
        false,
        None,
        PsdSpec::Scalar(0.0),
        false,
        None,
        PsdSpec::Scalar(0.0),
        false,
        None,
        PsdSpec::Scalar(0.0),
        None,
        Vec::new(),
    )
    .unwrap()
}

#[test]
fn star_tracker_bias_request_is_rejected_not_ignored() {
    // A star tracker has no bias states; asking for one is an error.
    let err = estimator(6)
        .build_augmented_config(&[("AutonomousStarTracker", true)], None)
        .unwrap_err();
    assert!(
        err.contains("AutonomousStarTracker has no bias states"),
        "{err}"
    );

    // Without the request the tracker is accepted and adds no states.
    let (_, _, _, map, _) = estimator(6)
        .build_augmented_config(&[("AutonomousStarTracker", false)], None)
        .unwrap();
    assert_eq!(map, vec![[-1, -1]]);

    // A gyroscope bias still takes three states.
    let (_, _, _, map, _) = estimator(9)
        .build_augmented_config(&[("Gyroscope", true)], None)
        .unwrap();
    assert_eq!(map, vec![[0, 3]]);
}
