use crate::control_loop::controller_attitude;

// True state: 30 deg about +y, rate 0.01 rad/s about +z, then the orbit.
fn truth() -> Vec<f64> {
    let half = 15.0_f64.to_radians();
    vec![
        half.cos(),
        0.0,
        half.sin(),
        0.0,
        0.0,
        0.0,
        0.01,
        7.0e6,
        0.0,
        0.0,
        0.0,
        7500.0,
        0.0,
    ]
}

#[test]
fn controller_uses_truth_only_without_an_estimator() {
    let y = truth();
    let (q, w) = controller_attitude(&y, None);
    assert_eq!(q, [y[0], y[1], y[2], y[3]]);
    assert_eq!(w, [y[4], y[5], y[6]]);
}

#[test]
fn controller_uses_a_finite_estimate_as_given() {
    let y = truth();
    let mut est = vec![f64::NAN; 43];
    est[..7].copy_from_slice(&[1.0, 0.0, 0.0, 0.0, 0.001, -0.002, 0.003]);
    let (q, w) = controller_attitude(&y, Some(&est));
    assert_eq!(q, [1.0, 0.0, 0.0, 0.0]);
    assert_eq!(w, [0.001, -0.002, 0.003]);
}

#[test]
fn non_finite_estimate_is_never_replaced_by_truth() {
    let y = truth();

    // A diverged estimator: every component is NaN.
    let est = vec![f64::NAN; 43];
    let (q, w) = controller_attitude(&y, Some(&est));
    assert!(q.iter().all(|v| v.is_nan()), "quaternion {q:?}");
    assert!(w.iter().all(|v| v.is_nan()), "rate {w:?}");

    // Only the rate diverged: the finite quaternion is kept, the rate stays
    // non-finite instead of becoming the true rate.
    let mut est = vec![f64::NAN; 43];
    est[..4].copy_from_slice(&[1.0, 0.0, 0.0, 0.0]);
    est[5] = f64::INFINITY;
    let (q, w) = controller_attitude(&y, Some(&est));
    assert_eq!(q, [1.0, 0.0, 0.0, 0.0]);
    assert!(
        w[0].is_nan() && w[1] == f64::INFINITY && w[2].is_nan(),
        "rate {w:?}"
    );
}
