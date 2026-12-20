// Tests index several arrays at once, like the reference formulas.
#![allow(clippy::needless_range_loop)]

use super::attitude_ekf::{
    correct_gyro, correct_star_tracker, predict, step, step_diagnostics, AttitudeEKF, Mat7,
};
use super::attitude_mekf::SensorConfig;

fn eye7(scale: f64) -> Mat7 {
    std::array::from_fn(|i| std::array::from_fn(|j| if i == j { scale } else { 0.0 }))
}

fn tangent_eye7(q: [f64; 4], scale: f64) -> Mat7 {
    let mut p = eye7(scale);
    for i in 0..4 {
        for j in 0..4 {
            p[i][j] -= scale * q[i] * q[j];
        }
    }
    p
}

#[test]
fn ekf_constructor_validates_and_normalizes_state() {
    let psd = [[1e-5, 0.0, 0.0], [0.0, 1e-5, 0.0], [0.0, 0.0, 1e-5]];
    let ekf = AttitudeEKF::new([2.0, 0.0, 0.0, 0.0], [0.1, -0.2, 0.3], eye7(0.1), psd, vec![])
        .unwrap();
    assert_eq!(ekf.quaternion, [1.0, 0.0, 0.0, 0.0]);
    let (q, w, p, a) = ekf.prepare();
    assert_eq!(q, ekf.quaternion);
    assert_eq!(w, ekf.rate);
    assert_eq!(p, ekf.covariance);
    assert_eq!(a, ekf.acceleration_psd);

    let mut bad_p = eye7(0.1);
    bad_p[0][0] = -1.0;
    assert!(AttitudeEKF::new([1.0, 0.0, 0.0, 0.0], [0.0; 3], bad_p, psd, vec![]).is_err());
    assert!(AttitudeEKF::new([0.0; 4], [0.0; 3], eye7(0.1), psd, vec![]).is_err());
    assert!(
        AttitudeEKF::new([1.0, 0.0, 0.0, 0.0], [0.0; 3], eye7(0.1), psd, vec!["bad".into()])
            .is_err()
    );
}

#[test]
fn ekf_prediction_propagates_quaternion_and_projects_tangent_covariance() {
    let q = [1.0, 0.0, 0.0, 0.0];
    let w = [0.2, -0.1, 0.05];
    let p = tangent_eye7(q, 0.01);
    let psd = [[2e-5, 0.0, 0.0], [0.0, 2e-5, 0.0], [0.0, 0.0, 2e-5]];
    let (q1, w1, p1) = predict(q, w, p, psd, 1.0).unwrap();
    assert_eq!(w1, w);
    let qnorm = q1.iter().map(|x| x * x).sum::<f64>().sqrt();
    assert!((qnorm - 1.0).abs() < 1e-14);
    // Tangent projection: P * q == 0 in quaternion block
    for i in 0..4 {
        let pq: f64 = (0..4).map(|j| p1[i][j] * q1[j]).sum();
        assert!(pq.abs() < 1e-12);
    }
    for i in 0..7 {
        for j in 0..7 {
            assert!((p1[i][j] - p1[j][i]).abs() < 1e-14);
        }
    }
    assert!(predict(q, w, p, psd, -0.1).is_err());
}

#[test]
fn ekf_gyro_and_star_tracker_corrections_reduce_error() {
    let q = [0.9984379, 0.04997396, -0.02498698, 0.00999479];
    let p = tangent_eye7(q, 0.1);
    let r = [[1e-5, 0.0, 0.0], [0.0, 1e-5, 0.0], [0.0, 0.0, 1e-5]];
    let eye3 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

    let (_, w_corr, p_gyro) = correct_gyro(q, [0.5, -0.4, 0.3], p, [0.0, 0.0, 0.0], eye3, r).unwrap();
    assert!(w_corr.iter().all(|x| x.abs() < 1e-3));
    assert!(p_gyro[4][4] < p[4][4]);

    let (q_corr, _, p_st) = correct_star_tracker(
        q,
        [0.0; 3],
        p,
        [1.0, 0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
        r,
    )
    .unwrap();
    let initial_err = q[1..].iter().map(|x| x * x).sum::<f64>().sqrt();
    let updated_err = q_corr[1..].iter().map(|x| x * x).sum::<f64>().sqrt();
    assert!(updated_err < initial_err / 50.0);
    assert!(p_st[1][1] < p[1][1]);
}

#[test]
fn ekf_step_and_diagnostics_fuse_gyro_and_tracker_and_skip_nan() {
    let mut chol = [[0.0; 6]; 6];
    for i in 0..3 {
        chol[i][i] = 1e-3;
    }
    let config = SensorConfig {
        code: vec![0, 2],
        orientation: vec![[1.0, 0.0, 0.0, 0.0]; 2],
        misalignment: vec![[1.0, 0.0, 0.0, 0.0]; 2],
        bias: vec![[0.0; 6]; 2],
        noise_cholesky: vec![chol; 2],
        enabled: vec![true, true],
        offsets: vec![0, 3],
        ..Default::default()
    };
    let psd = [[1e-8, 0.0, 0.0], [0.0, 1e-8, 0.0], [0.0, 0.0, 1e-8]];
    let readings = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0];
    let (q, w, p) = step(
        [0.9984379, 0.04997396, -0.02498698, 0.00999479],
        [0.5, -0.3, 0.2],
        eye7(0.1),
        psd,
        0.1,
        &readings,
        &config,
    )
    .unwrap();
    assert!(w.iter().all(|x| x.abs() < 0.01));
    assert!(q[1..].iter().all(|x| x.abs() < 0.01));
    assert!(p.iter().flatten().all(|x| x.is_finite()));

    let mut ekf = AttitudeEKF::new(
        [0.9984379, 0.04997396, -0.02498698, 0.00999479],
        [0.5, -0.3, 0.2],
        eye7(0.1),
        psd,
        vec![],
    )
    .unwrap();
    let truth = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    let diag = step_diagnostics(&mut ekf, 0.1, &readings, &config, &truth, true).unwrap();
    assert!(diag[68].is_finite() && diag[68] >= 0.0); // NIS
    assert!(diag[69].is_finite() && diag[69] >= 0.0); // NEES
    assert!(diag[91..109].iter().all(|x| x.is_finite()));

    let nan_readings = [f64::NAN; 7];
    let (q2, w2, _) = step(q, w, p, [[0.0; 3]; 3], 0.1, &nan_readings, &config).unwrap();
    assert_eq!(w2, w);
    assert!(q2.iter().all(|x| x.is_finite()));
}

// One tick with sensors listed gyro, star tracker, magnetometer and a prior
// 0.1 rad off. Expected values come from an independent numpy MEKF/EKF built
// from the textbook equations (analytic Jacobians, one Joseph update per
// sensor in list order). Applying the magnetometer first instead moves the
// estimate by 1.28e-3 rad, so the tolerances below separate the two orders.
// Readings are packed by sensor kind: gyro [0:3], magnetometer [3:6],
// tracker [6:10].
fn list_order_config() -> SensorConfig {
    fn diag6(d: [f64; 3]) -> [[f64; 6]; 6] {
        let mut m = [[0.0; 6]; 6];
        for i in 0..3 {
            m[i][i] = d[i];
        }
        m
    }
    SensorConfig {
        code: vec![0, 2, 1],
        orientation: vec![
            [0.05f64.cos(), 0.05f64.sin(), 0.0, 0.0],
            [0.1f64.cos(), 0.0, 0.1f64.sin(), 0.0],
            [0.15f64.cos(), 0.0, 0.0, 0.15f64.sin()],
        ],
        misalignment: vec![[1.0, 0.0, 0.0, 0.0]; 3],
        bias: vec![[0.001, -0.002, 0.0005, 0.0, 0.0, 0.0], [0.0; 6], [0.0; 6]],
        noise_cholesky: vec![
            diag6([1e-3, 1.5e-3, 2e-3]),
            diag6([2e-3, 2e-3, 3e-3]),
            diag6([1e-3, 1e-3, 1e-3]),
        ],
        scalars: vec![[10.0, 0.0, 0.0]; 3],
        enabled: vec![true; 3],
        offsets: vec![0, 6, 3],
        reference: vec![[0.0; 3], [0.0; 3], [0.6, -0.3, 0.74]],
        ..Default::default()
    }
}

const LIST_ORDER_READINGS: [f64; 10] = [
    0.021,
    -0.03684179579068218,
    0.04725520576449645,
    0.6238788249633964,
    -0.04992839233550095,
    0.7783844598918224,
    0.9587113820413231,
    0.17038712646171833,
    -0.00141304951309995,
    0.2276811726331547,
];
const LIST_ORDER_Q0: [f64; 4] = [
    0.9376994914431197,
    0.1815042670839172,
    -0.12176030238400204,
    0.2700931201289684,
];
const LIST_ORDER_W0: [f64; 3] = [0.022, -0.028, 0.052];
const LIST_ORDER_PSD: [[f64; 3]; 3] = [[1e-6, 0.0, 0.0], [0.0, 1e-6, 0.0], [0.0, 0.0, 1e-6]];

#[test]
fn step_applies_sensors_in_list_order() {
    let mut p0 = [[0.0; 7]; 7];
    for i in 0..7 {
        p0[i][i] = if i < 4 { 2.5e-3 } else { 1e-4 };
    }
    let (q, w, p) = step(
        LIST_ORDER_Q0,
        LIST_ORDER_W0,
        p0,
        LIST_ORDER_PSD,
        0.1,
        &LIST_ORDER_READINGS,
        &list_order_config(),
    )
    .unwrap();
    let q_ref = [
        0.9537605285971003,
        0.14684497734966417,
        -0.0971361540507271,
        0.2436020818744986,
    ];
    let w_ref = [
        0.020020532280159934,
        -0.029953195586628335,
        0.050081751541525846,
    ];
    let p_ref = [
        1.1921933243277586e-07,
        5.198099847818516e-07,
        2.542252598022861e-07,
        8.543871006678435e-07,
        9.90107824033846e-07,
        2.2169352925355387e-06,
        3.829884101647457e-06,
    ];
    for i in 0..4 {
        assert!((q[i] - q_ref[i]).abs() < 1e-8, "q[{i}] = {}", q[i]);
    }
    for i in 0..3 {
        assert!((w[i] - w_ref[i]).abs() < 1e-10, "w[{i}] = {}", w[i]);
    }
    for i in 0..7 {
        assert!(
            (p[i][i] / p_ref[i] - 1.0).abs() < 1e-6,
            "p[{i}][{i}] = {}",
            p[i][i]
        );
    }
}

#[test]
fn correlated_gyro_gain_and_nis_match_the_three_axis_solution() {
    use super::attitude_mekf;
    use super::base::AttitudeEstimator;

    let q = [1.0, 0.0, 0.0, 0.0];
    let mut chol = [[0.0; 6]; 6];
    chol[0][0] = 1.0;
    chol[1][0] = 1.0;
    chol[1][1] = 1.0;
    chol[2][2] = 2.0;
    let config = SensorConfig {
        code: vec![0],
        orientation: vec![q],
        misalignment: vec![q],
        bias: vec![[0.0; 6]],
        noise_cholesky: vec![chol],
        enabled: vec![true],
        offsets: vec![0],
        ..Default::default()
    };
    let p = std::array::from_fn(|i| std::array::from_fn(|j| if i == j { 1.0 } else { 0.0 }));
    let psd = [[0.0; 3]; 3];
    let mut mekf = AttitudeEstimator::new(q, [0.0; 3], p, psd, vec![]).unwrap();
    let mut ekf = AttitudeEKF::new(q, [0.0; 3], tangent_eye7(q, 1.0), psd, vec![]).unwrap();
    let z = [1.0, -2.0, 3.0];
    let m = attitude_mekf::step_diagnostics(&mut mekf, 0.0, &z, &config, &[], false).unwrap();
    let e = step_diagnostics(&mut ekf, 0.0, &z, &config, &[], false).unwrap();

    // With P_rate = I, S = [[2,1,0],[1,3,0],[0,0,5]]. The rate gain is S^-1.
    let gain = [0.6, -0.2, 0.0, -0.2, 0.4, 0.0, 0.0, 0.0, 0.2];
    for (out, nis, rate_gain) in [(&m[..], 55, 69), (&e[..], 68, 82)] {
        for (actual, expected) in out[rate_gain..rate_gain + 9].iter().zip(gain) {
            assert!((actual - expected).abs() < 2e-14);
        }
        for (actual, expected) in out[4..7].iter().zip([1.0, -1.0, 0.6]) {
            assert!((actual - expected).abs() < 2e-14);
        }
        assert!((out[nis] - 4.8).abs() < 2e-14); // z^T S^-1 z
    }
}
