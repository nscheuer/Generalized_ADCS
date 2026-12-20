// Tests index several arrays at once, like the reference formulas.
#![allow(clippy::needless_range_loop)]

use super::attitude_batched_ukf::{
    predict, step, step_diagnostics, AttitudeBatchedUKF, COVARIANCE_SIZE,
};
use super::attitude_mekf::SensorConfig;
use super::base::AttitudeEstimator;
use super::test_attitude_sequential_ukf::{
    posterior_errors, rotated_posterior, rotated_prior, star_trackers, ILL_CONDITIONED_D,
};

fn eye6(scale: f64) -> [[f64; 6]; 6] {
    std::array::from_fn(|i| std::array::from_fn(|j| if i == j { scale } else { 0.0 }))
}

fn make_base() -> AttitudeEstimator {
    AttitudeEstimator::new(
        [1.0, 0.0, 0.0, 0.0],
        [0.1, -0.05, 0.02],
        eye6(0.1),
        [[1e-6, 0.0, 0.0], [0.0, 1e-6, 0.0], [0.0, 0.0, 1e-6]],
        vec![],
    )
    .unwrap()
}

#[test]
fn batched_ukf_validates_hyperparameters_and_exposes_params() {
    let base = make_base();
    assert_eq!(AttitudeBatchedUKF::COVARIANCE_SIZE, 6);
    assert_eq!(COVARIANCE_SIZE, 6);

    let ukf = AttitudeBatchedUKF::new(base.clone(), 0.5, 2.0, 1.0).unwrap();
    assert_eq!(ukf.ukf_params(), [0.5, 2.0, 1.0]);

    assert!(AttitudeBatchedUKF::new(base.clone(), 0.0, 2.0, 0.0).is_err());
    assert!(AttitudeBatchedUKF::new(base.clone(), -0.5, 2.0, 0.0).is_err());
    assert!(AttitudeBatchedUKF::new(base.clone(), f64::NAN, 2.0, 0.0).is_err());
    assert!(AttitudeBatchedUKF::new(base.clone(), 1.0, f64::INFINITY, 0.0).is_err());
    assert!(AttitudeBatchedUKF::new(base.clone(), 1.0, 2.0, f64::NAN).is_err());
    assert!(AttitudeBatchedUKF::new(base, 1.0, 2.0, -6.0).is_err());
}

#[test]
fn batched_ukf_predict_propagates_state_and_process_noise() {
    let q = [1.0, 0.0, 0.0, 0.0];
    let w = [0.0; 3];
    let p = [[0.0; 6]; 6];
    let psd = [[2e-5, 0.0, 0.0], [0.0, 2e-5, 0.0], [0.0, 0.0, 2e-5]];
    let (q1, w1, p1) = predict(q, w, p, psd, 2.0, 1.0, 2.0, 0.0).unwrap();
    assert!((q1[0] - 1.0).abs() < 1e-14);
    assert!(w1.iter().all(|x| x.abs() < 1e-14));
    assert!((p1[0][0] - 2e-5 * 8.0 / 3.0).abs() < 1e-12);
    assert!((p1[3][3] - 2e-5 * 2.0).abs() < 1e-12);
    assert!((p1[0][3] + 2e-5 * 2.0).abs() < 1e-12);
    assert!(predict(q, w, p, psd, -0.1, 1.0, 2.0, 0.0).is_err());
}

/// Attitude sigma above the 58.6 deg sigma-spread limit at alpha = 1,
/// correlated 0.5 with the x rate.
fn wide_prior(variance: f64) -> [[f64; 6]; 6] {
    let mut p = eye6(1e-2);
    for i in 0..3 {
        p[i][i] = variance;
    }
    p[0][3] = 0.05 * variance.sqrt();
    p[3][0] = p[0][3];
    p
}

fn star_tracker_config(sigma: f64) -> SensorConfig {
    SensorConfig {
        code: vec![2],
        orientation: vec![[1.0, 0.0, 0.0, 0.0]],
        misalignment: vec![[1.0, 0.0, 0.0, 0.0]],
        bias: vec![[0.0; 6]],
        noise_cholesky: vec![eye6(sigma)],
        normal: vec![[0.0, 0.0, 1.0]],
        fov: vec![[0.0; 2]],
        scalars: vec![[0.0; 3]],
        enabled: vec![true],
        offsets: vec![0],
        reference: vec![[0.0; 3]],
        ..SensorConfig::default()
    }
}

#[test]
fn batched_ukf_wide_attitude_prior_keeps_covariance_and_gets_the_linear_star_tracker_update() {
    let identity = [1.0, 0.0, 0.0, 0.0];
    let no_noise = [[0.0; 3]; 3];
    // With dt = 0 and no process noise the exact prediction is the prior itself.
    for variance in [2.0, 4.0, 9.0] {
        let p0 = wide_prior(variance);
        for alpha in [1.0, 0.5] {
            let (q1, w1, p1) = predict(identity, [0.0; 3], p0, no_noise, 0.0, alpha, 2.0, 0.0).unwrap();
            assert!((0..4).all(|i| (q1[i] - identity[i]).abs() < 1e-12));
            assert!(w1.iter().all(|x| x.abs() < 1e-12));
            for i in 0..6 {
                for j in 0..6 {
                    assert!(
                        (p1[i][j] - p0[i][j]).abs() < 1e-10 * variance,
                        "variance {variance} alpha {alpha} P[{i}][{j}] = {} expected {}",
                        p1[i][j],
                        p0[i][j]
                    );
                }
            }
        }
    }
    // A star tracker reads the rotation-vector error directly, so a reading equal
    // to the estimate gives the linear Kalman update with H = [I 0] and no reset.
    // Here H P H^T = 4 I, so (H P H^T + R)^-1 = I / (4 + sigma^2).
    let sigma = 1e-2;
    let p0 = wide_prior(4.0);
    let config = star_tracker_config(sigma);
    let (q1, _, p1) = step(identity, [0.0; 3], p0, no_noise, 0.0, &identity, &config, 1.0, 2.0, 0.0).unwrap();
    assert!((0..4).all(|i| (q1[i] - identity[i]).abs() < 1e-12));
    let gain_scale = 1.0 / (4.0 + sigma * sigma);
    for i in 0..6 {
        for j in 0..6 {
            let expected = p0[i][j] - gain_scale * (0..3).map(|k| p0[i][k] * p0[k][j]).sum::<f64>();
            assert!(
                (p1[i][j] - expected).abs() < 1e-12,
                "P[{i}][{j}] = {} expected {expected}",
                p1[i][j]
            );
        }
    }
}

#[test]
fn batched_ukf_step_is_order_invariant() {
    let config_a = SensorConfig {
        code: vec![0, 1, 2, 3, 4, 5],
        orientation: vec![[1.0, 0.0, 0.0, 0.0]; 6],
        misalignment: vec![[1.0, 0.0, 0.0, 0.0]; 6],
        bias: vec![[0.0; 6]; 6],
        noise_cholesky: vec![eye6(1e-3); 6],
        normal: vec![[0.0, 0.0, 1.0]; 6],
        fov: vec![
            [0.0; 2],
            [0.0; 2],
            [0.0; 2],
            [0.0; 2],
            [1.0, 1.0],
            [1.0, 1.0],
        ],
        scalars: vec![
            [0.0; 3],
            [10.0, 0.0, 0.0],
            [0.0; 3],
            [10.0, 1.0, 1e-3],
            [0.0; 3],
            [0.0; 3],
        ],
        enabled: vec![true; 6],
        offsets: vec![0, 3, 6, 10, 11, 13],
        reference: vec![
            [0.0; 3],
            [1.0, 0.0, 0.0],
            [0.0; 3],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0],
        ],
        ..SensorConfig::default()
    };
    // The stacked sensors (codes 0 to 3) are reversed. The fine Sun sensor stays ahead of the
    // fine Earth sensor: those two are applied one at a time, in sensor order, after the stack.
    let config_b = SensorConfig {
        code: vec![4, 5, 3, 2, 1, 0],
        orientation: vec![[1.0, 0.0, 0.0, 0.0]; 6],
        misalignment: vec![[1.0, 0.0, 0.0, 0.0]; 6],
        bias: vec![[0.0; 6]; 6],
        noise_cholesky: vec![eye6(1e-3); 6],
        normal: vec![[0.0, 0.0, 1.0]; 6],
        fov: vec![
            [1.0, 1.0],
            [1.0, 1.0],
            [0.0; 2],
            [0.0; 2],
            [0.0; 2],
            [0.0; 2],
        ],
        scalars: vec![
            [0.0; 3],
            [0.0; 3],
            [10.0, 1.0, 1e-3],
            [0.0; 3],
            [10.0, 0.0, 0.0],
            [0.0; 3],
        ],
        enabled: vec![true; 6],
        offsets: vec![0, 2, 4, 5, 9, 12],
        reference: vec![
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0],
            [0.0; 3],
            [1.0, 0.0, 0.0],
            [0.0; 3],
        ],
        ..SensorConfig::default()
    };
    let q_init = [0.05_f64.cos(), 0.05_f64.sin(), 0.0, 0.0];
    let w_init = [0.1, -0.1, 0.05];
    let readings_a = [
        0.01, -0.02, 0.03, // gyro
        1.0, 0.02, -0.01, // magnetometer
        1.0, 0.0, 0.0, 0.0, // star tracker
        0.99, // coarse sun
        0.01, -0.01, // fine sun
        -0.01, 0.02, // fine earth
    ];
    let readings_b = [
        0.01, -0.01, // fine sun
        -0.01, 0.02, // fine earth
        0.99, // coarse sun
        1.0, 0.0, 0.0, 0.0, // star tracker
        1.0, 0.02, -0.01, // magnetometer
        0.01, -0.02, 0.03, // gyro
    ];
    let psd = [[1e-8, 0.0, 0.0], [0.0, 1e-8, 0.0], [0.0, 0.0, 1e-8]];
    let (qa, wa, pa) = step(
        q_init, w_init, eye6(0.1), psd, 0.1, &readings_a, &config_a, 1.0, 2.0, 0.0,
    )
    .unwrap();
    let (qb, wb, pb) = step(
        q_init, w_init, eye6(0.1), psd, 0.1, &readings_b, &config_b, 1.0, 2.0, 0.0,
    )
    .unwrap();
    for i in 0..4 {
        assert!((qa[i] - qb[i]).abs() < 1e-10, "q[{i}] mismatch: {} vs {}", qa[i], qb[i]);
    }
    for i in 0..3 {
        assert!((wa[i] - wb[i]).abs() < 1e-10, "w[{i}] mismatch: {} vs {}", wa[i], wb[i]);
    }
    for i in 0..6 {
        for j in 0..6 {
            assert!((pa[i][j] - pb[i][j]).abs() < 1e-10, "p[{i}][{j}] mismatch: {} vs {}", pa[i][j], pb[i][j]);
        }
    }
}

#[test]
fn batched_ukf_step_consumes_all_six_sensor_types_skips_nan_and_fuses_at_the_fov_edge() {
    let config = SensorConfig {
        code: vec![0, 1, 2, 3, 4, 5],
        orientation: vec![[1.0, 0.0, 0.0, 0.0]; 6],
        misalignment: vec![[1.0, 0.0, 0.0, 0.0]; 6],
        bias: vec![[0.0; 6]; 6],
        noise_cholesky: vec![eye6(1e-3); 6],
        normal: vec![[0.0, 0.0, 1.0]; 6],
        fov: vec![
            [0.0; 2],
            [0.0; 2],
            [0.0; 2],
            [0.0; 2],
            [1.0, 1.0],
            [1.0, 1.0],
        ],
        scalars: vec![
            [0.0; 3],
            [10.0, 0.0, 0.0],
            [0.0; 3],
            [10.0, 1.0, 1e-3],
            [0.0; 3],
            [0.0; 3],
        ],
        enabled: vec![true; 6],
        offsets: vec![0, 3, 6, 10, 11, 13],
        reference: vec![
            [0.0; 3],
            [1.0, 0.0, 0.0],
            [0.0; 3],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0],
        ],
        ..SensorConfig::default()
    };
    let q_init = [0.05_f64.cos(), 0.05_f64.sin(), 0.0, 0.0];
    let w_init = [0.1, -0.1, 0.05];
    let readings = [
        0.0, 0.0, 0.0, // gyro
        1.0, 0.0, 0.0, // magnetometer
        1.0, 0.0, 0.0, 0.0, // star tracker
        1.0, // coarse sun
        0.0, 0.0, // fine sun
        0.0, 0.0, // fine earth
    ];
    let (q1, w1, p1) = step(
        q_init,
        w_init,
        eye6(0.1),
        [[1e-8, 0.0, 0.0], [0.0, 1e-8, 0.0], [0.0, 0.0, 1e-8]],
        0.1,
        &readings,
        &config,
        1.0,
        2.0,
        0.0,
    )
    .unwrap();
    let init_err = q_init[1..].iter().map(|x| x * x).sum::<f64>().sqrt();
    let final_err = q1[1..].iter().map(|x| x * x).sum::<f64>().sqrt();
    assert!(final_err < init_err);
    assert!(w1.iter().map(|x| x * x).sum::<f64>().sqrt() < 0.01);
    for i in 0..6 {
        for j in 0..6 {
            assert!((p1[i][j] - p1[j][i]).abs() < 1e-14);
        }
    }

    // NaN readings should be skipped cleanly without corrupting state.
    let nan_readings = [f64::NAN; 15];
    let (q_nan, w_nan, _) = step(
        q1,
        w1,
        p1,
        [[0.0; 3]; 3],
        0.1,
        &nan_readings,
        &config,
        1.0,
        2.0,
        0.0,
    )
    .unwrap();
    assert!(q_nan.iter().all(|x| x.is_finite()));
    for j in 0..3 {
        assert!((w_nan[j] - w1[j]).abs() < 1e-14);
    }

    // A valid fine Sun reading is used although every sigma point that turns the Sun (0.49 rad
    // away) is outside the 0.05 rad field of view: the reading is the gate, not the sigma points.
    let tight_fov_config = SensorConfig {
        code: vec![4],
        orientation: vec![[1.0, 0.0, 0.0, 0.0]],
        misalignment: vec![[1.0, 0.0, 0.0, 0.0]],
        bias: vec![[0.0; 6]],
        noise_cholesky: vec![eye6(1e-3)],
        normal: vec![[0.0, 0.0, 1.0]],
        fov: vec![[0.05, 0.05]],
        scalars: vec![[0.0; 3]],
        enabled: vec![true],
        offsets: vec![0],
        reference: vec![[0.0, 0.0, 1.0]],
        ..SensorConfig::default()
    };
    let (q_fov, w_fov, p_fov) = step(
        [1.0, 0.0, 0.0, 0.0],
        [0.0; 3],
        eye6(0.04),
        [[0.0; 3]; 3],
        0.0,
        &[0.02, 0.02],
        &tight_fov_config,
        1.0,
        2.0,
        0.0,
    )
    .unwrap();
    // Geometry: the Sun reference is the inertial z axis, so the estimate must turn until the
    // Sun direction in the body frame (third column of the attitude matrix) has the two
    // measured angles. The prior predicts (0, 0) and the reading is (0.02, 0.02).
    let [s, x, y, z] = q_fov;
    let sun = [2.0 * (x * z + s * y), 2.0 * (y * z - s * x), 1.0 - 2.0 * (x * x + y * y)];
    assert!((sun[0].atan2(sun[2]) - 0.02).abs() < 1e-4, "angle x {}", sun[0].atan2(sun[2]));
    assert!((sun[1].atan2(sun[2]) - 0.02).abs() < 1e-4, "angle y {}", sun[1].atan2(sun[2]));
    assert_eq!(w_fov, [0.0; 3]);
    // The two observed axes are now known to the sensor noise (1e-3 rad), far below the 0.04
    // rad^2 prior; the rotation about the Sun line is not observed.
    assert!(p_fov[0][0] < 1e-5 && p_fov[1][1] < 1e-5);
    assert!((p_fov[2][2] - 0.04).abs() < 1e-4);
}

#[test]
fn batched_ukf_step_diagnostics_populates_96_element_layout_and_nees() {
    let config = SensorConfig {
        code: vec![0, 4],
        orientation: vec![[1.0, 0.0, 0.0, 0.0]; 2],
        misalignment: vec![[1.0, 0.0, 0.0, 0.0]; 2],
        bias: vec![[0.0; 6]; 2],
        noise_cholesky: vec![eye6(1e-3); 2],
        normal: vec![[0.0, 0.0, 1.0]; 2],
        fov: vec![[0.0; 2], [1.0, 1.0]],
        scalars: vec![[0.0; 3]; 2],
        enabled: vec![true; 2],
        offsets: vec![0, 3],
        reference: vec![[0.0; 3], [0.0, 0.0, 1.0]],
        ..SensorConfig::default()
    };
    let mut ukf = AttitudeBatchedUKF::new(make_base(), 0.5, 2.0, 0.0).unwrap();
    let truth = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    let diag = step_diagnostics(
        &mut ukf,
        0.05,
        &[0.0, 0.0, 0.0, 0.0, 0.0],
        &config,
        &truth,
        true,
    )
    .unwrap();
    assert!(diag[..4].iter().all(|x| x.is_finite()));
    assert!(diag[4..7].iter().all(|x| x.is_finite()));
    assert!(diag[7..43].iter().all(|x| x.is_finite()));
    // The last update of the tick is the fine Sun sensor, applied on its own after the
    // stacked gyroscope update: the measurement diagnostics are two wide, padded with NaN.
    assert!(diag[43..45].iter().all(|x| x.is_finite()) && diag[45].is_nan()); // innovation
    for a in 0..3 {
        for b in 0..3 {
            assert_eq!(diag[46 + a * 3 + b].is_finite(), a < 2 && b < 2); // p_zz 2x2
        }
    }
    assert!(diag[55].is_finite()); // NIS
    assert!(diag[56].is_finite()); // NEES
    assert!(diag[57..59].iter().all(|x| x.is_finite()) && diag[59].is_nan()); // post_res
    for a in 0..6 {
        for b in 0..3 {
            assert_eq!(diag[60 + a * 3 + b].is_finite(), b < 2); // gain 6x2
        }
    }
    assert!(diag[78..96].iter().all(|x| x.is_finite()));
}

#[test]
fn batched_ukf_two_star_trackers_match_information_form() {
    // Stacked P_zz = [[P+R, P], [P, P+R]] has cond 2p/r (5e7 and 1.25e9 here).
    let p = 0.05_f64 * 0.05;
    let mut errors = Vec::new();
    for sigma in [1e-5, 2e-6] {
        let r = sigma * sigma;
        let prior = rotated_prior([p; 3]);
        let (_, _, post) = step(
            [1.0, 0.0, 0.0, 0.0],
            [0.0; 3],
            prior,
            [[0.0; 3]; 3],
            0.0,
            &[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            &star_trackers(&[sigma, sigma]),
            1.0,
            2.0,
            0.0,
        )
        .unwrap();
        // (P^-1 + 2 I/r)^-1 per axis.
        let v = p * r / (r + 2.0 * p);
        let exact = std::array::from_fn(|i| std::array::from_fn(|j| if i == j { v } else { 0.0 }));
        let (att, rest) = posterior_errors(&post, &exact);
        errors.push((sigma, att, rest));
    }
    for &(sigma, att, rest) in &errors {
        assert!(
            att < 1e-4,
            "attitude posterior relative errors (sigma, error, _) {errors:?}"
        );
        assert!(
            rest < 1e-12,
            "sigma {sigma:e}: rate/cross block error {rest:e}"
        );
    }
}

#[test]
fn batched_ukf_star_tracker_update_on_ill_conditioned_prior_matches_information_form() {
    let r = 1e-12_f64;
    let (_, _, post) = step(
        [1.0, 0.0, 0.0, 0.0],
        [0.0; 3],
        rotated_prior(ILL_CONDITIONED_D),
        [[0.0; 3]; 3],
        0.0,
        &[1.0, 0.0, 0.0, 0.0],
        &star_trackers(&[r.sqrt()]),
        1.0,
        2.0,
        0.0,
    )
    .unwrap();
    let (att, rest) = posterior_errors(&post, &rotated_posterior(ILL_CONDITIONED_D, r));
    assert!(att < 1e-4, "attitude posterior relative error {att:e}");
    assert!(rest < 1e-12, "rate/cross block error {rest:e}");
}

fn gyro_array(count: usize, sigma: f64) -> SensorConfig {
    SensorConfig {
        code: vec![0; count],
        orientation: vec![[1.0, 0.0, 0.0, 0.0]; count],
        misalignment: vec![[1.0, 0.0, 0.0, 0.0]; count],
        bias: vec![[0.0; 6]; count],
        noise_cholesky: vec![eye6(sigma); count],
        enabled: vec![true; count],
        offsets: (0..count).map(|i| 3 * i).collect(),
        ..SensorConfig::default()
    }
}

#[test]
fn batched_ukf_large_stack_matches_gaussian_update_and_joint_nis() {
    // 255 and 258 active components bracket the former 256-component limit.
    // A distinct last reading exercises the final three rows of the solve.
    for count in [3, 85, 86] {
        let mut filter = AttitudeBatchedUKF::new(make_base(), 1.0, 2.0, 0.0).unwrap();
        filter.base.rate = [0.0; 3];
        let prior = 0.1;
        let sigma = 0.5;
        let noise = sigma * sigma;
        let config = gyro_array(count, sigma);
        let mut observed = vec![0.0; 3 * count];
        let last = [0.25, -0.5, 1.0];
        observed[3 * (count - 1)..].copy_from_slice(&last);
        let output =
            step_diagnostics(&mut filter, 0.0, &observed, &config, &[0.0; 7], false).unwrap();
        let variance = 1.0 / (1.0 / prior + count as f64 / noise);
        let gain = variance / noise;
        for axis in 0..3 {
            assert!((output[4 + axis] - gain * last[axis]).abs() < 1e-12);
            assert!((output[87 + 4 * axis] - variance).abs() < 1e-12);
            assert!((output[46 + 4 * axis] - (prior + noise)).abs() < 1e-12);
            assert!((output[60 + (3 + axis) * 3 + axis] - gain).abs() < 1e-12);
        }
        // Per axis the innovation covariance is noise I + prior 11^T.
        let nis = last.iter().map(|v| v * v).sum::<f64>() * (1.0 - gain) / noise;
        assert!((output[55] - nis).abs() < 1e-11);
    }
}

#[test]
fn batched_ukf_compacts_singular_stack_and_keeps_late_readings() {
    let mut config = gyro_array(5, 0.5);
    config.noise_cholesky[0] = eye6(0.0);
    config.noise_cholesky[2] = eye6(0.0);
    config.enabled[1] = false;
    let mut observed = vec![1.0; 15];
    observed[..3].fill(0.0);
    observed[9] = f64::NAN;
    // The first gyro pins the rate exactly. The later exact duplicate is
    // singular and must be dropped. Only the final noisy gyro contributes NIS.
    let mut filter = AttitudeBatchedUKF::new(make_base(), 1.0, 2.0, 0.0).unwrap();
    filter.base.rate = [0.0; 3];
    let output = step_diagnostics(&mut filter, 0.0, &observed, &config, &[0.0; 7], false).unwrap();
    for axis in 0..3 {
        assert!(output[4 + axis].abs() < 1e-12);
        assert!(output[87 + 4 * axis].abs() < 1e-12);
        assert_eq!(output[43 + axis], 0.0);
    }
    assert!((output[55] - 12.0).abs() < 1e-11);
}


#[test]
fn batched_workspace_survives_dropouts_and_singular_stacks() {
    use super::attitude_batched_ukf::{step_diagnostics_with_workspace, BatchedWorkspace};
    let mut workspace = BatchedWorkspace::default();
    let truth = [1., 0., 0., 0., 0., 0., 0.];
    for count in [6, 0, 3, 5, 1, 6] {
        let mut config = gyro_array(count, 0.5);
        let mut readings = vec![0.25; 3 * count];
        if count == 3 {
            config.noise_cholesky[0] = eye6(0.0);
            config.noise_cholesky[1] = eye6(0.0);
        }
        if count == 5 {
            config.enabled[1] = false;
            readings[9] = f64::NAN;
        }
        let mut fresh = AttitudeBatchedUKF::new(make_base(), 1.0, 2.0, 0.0).unwrap();
        let mut reused = fresh.clone();
        let expected = step_diagnostics(&mut fresh, 0.0, &readings, &config, &truth, true).unwrap();
        let actual = step_diagnostics_with_workspace(
            &mut reused, 0.0, &readings, &config, &truth, true, None, &mut workspace,
        ).unwrap();
        assert_eq!(actual.map(f64::to_bits), expected.map(f64::to_bits));
        assert_eq!(fresh, reused);
    }
}
