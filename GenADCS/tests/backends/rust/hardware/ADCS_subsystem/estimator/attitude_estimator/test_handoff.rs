// Tests index several arrays at once, like the reference formulas.
#![allow(clippy::needless_range_loop)]

use super::attitude_batched_ukf::{self, AttitudeBatchedUKF};
use super::attitude_ekf::{self, AttitudeEKF, Mat7};
use super::attitude_mekf::{self, AttitudeMEKF, SensorConfig};
use super::attitude_sequential_srukf::{self, AttitudeSequentialSRUKF};
use super::attitude_sequential_ukf::{self, AttitudeSequentialUKF};
use super::augmented_attitude_mekf::{AugmentedAttitudeMEKF, PsdSpec};
use super::augmented_attitude_srukf::AugmentedAttitudeSRUKF;
use super::augmented_attitude_ukf::{step_augmented_ukf, AugmentedAttitudeUKF};
use super::base::{AttitudeEstimator, Mat6};
use super::handoff::{
    carry_estimate, AttitudeEstimate, AugmentedEstimateHandoff, BlockKind, CarryState,
    EstimateBlock, EstimateHandoff,
};

const PSD: [[f64; 3]; 3] = [[1e-6, 0.0, 0.0], [0.0, 1e-6, 0.0], [0.0, 0.0, 1e-6]];
const IDENTITY: [f64; 4] = [1.0, 0.0, 0.0, 0.0];

/// Seeded xorshift64* with Box-Muller normals.
struct Normal(u64);
impl Normal {
    fn uniform(&mut self) -> f64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        ((self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }
    fn sample(&mut self) -> f64 {
        let (u, v) = (self.uniform(), self.uniform());
        (-2.0 * u.ln()).sqrt() * (2.0 * std::f64::consts::PI * v).cos()
    }
}

fn multiply(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
    [
        a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
        a[0] * b[1] + b[0] * a[1] + a[2] * b[3] - a[3] * b[2],
        a[0] * b[2] + b[0] * a[2] + a[3] * b[1] - a[1] * b[3],
        a[0] * b[3] + b[0] * a[3] + a[1] * b[2] - a[2] * b[1],
    ]
}

fn exp_map(v: [f64; 3]) -> [f64; 4] {
    let angle = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if angle == 0.0 {
        return IDENTITY;
    }
    let s = (0.5 * angle).sin() / angle;
    [(0.5 * angle).cos(), s * v[0], s * v[1], s * v[2]]
}

fn log_map(q: [f64; 4]) -> [f64; 3] {
    let n = q.iter().map(|x| x * x).sum::<f64>().sqrt();
    let mut q = q.map(|x| x / n);
    if q[0] < 0.0 {
        q = q.map(|x| -x);
    }
    let s = (q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    if s == 0.0 {
        return [0.0; 3];
    }
    let k = 2.0 * s.atan2(q[0]) / s;
    [k * q[1], k * q[2], k * q[3]]
}

/// Lower Cholesky factor of a PSD matrix; non-positive pivots give zero columns.
fn cholesky_psd(a: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let n = a.len();
    let mut l = vec![vec![0.0; n]; n];
    for j in 0..n {
        let d = a[j][j] - (0..j).map(|k| l[j][k] * l[j][k]).sum::<f64>();
        if d <= 1e-14 * a[j][j].abs().max(1e-300) {
            continue;
        }
        l[j][j] = d.sqrt();
        for i in j + 1..n {
            l[i][j] = (a[i][j] - (0..j).map(|k| l[i][k] * l[j][k]).sum::<f64>()) / l[j][j];
        }
    }
    l
}

fn random_spd(n: usize, seed: u64, scale: f64) -> Vec<Vec<f64>> {
    let mut g = Normal(seed);
    let a: Vec<Vec<f64>> = (0..n)
        .map(|_| (0..n).map(|_| g.sample()).collect())
        .collect();
    (0..n)
        .map(|i| {
            (0..n)
                .map(|j| {
                    let dot: f64 = (0..n).map(|k| a[i][k] * a[j][k]).sum();
                    scale * (dot / n as f64 + if i == j { 0.1 } else { 0.0 })
                })
                .collect()
        })
        .collect()
}

fn mat6(p: &[Vec<f64>]) -> Mat6 {
    std::array::from_fn(|i| std::array::from_fn(|j| p[i][j]))
}

fn flat(p: &[Vec<f64>]) -> Vec<f64> {
    p.iter().flatten().copied().collect()
}

fn max_diff(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f64::max)
}

fn plain_estimate(q: [f64; 4], w: [f64; 3], p: &[Vec<f64>]) -> AttitudeEstimate {
    AttitudeEstimate::new(
        q,
        vec![
            EstimateBlock::from_name("attitude", 3).unwrap(),
            EstimateBlock::from_name("rate", 3).unwrap(),
        ],
        vec![0.0, 0.0, 0.0, w[0], w[1], w[2]],
        flat(p),
    )
    .unwrap()
}

/// Gaussian sample covariance entries within 6 standard errors.
fn check_sample_covariance(sum: &[Vec<f64>], expected: &[f64], n: f64) {
    let dim = sum.len();
    for i in 0..dim {
        for j in 0..dim {
            let e = expected[i * dim + j];
            let se = ((expected[i * dim + i] * expected[j * dim + j] + e * e) / n).sqrt();
            assert!(
                (sum[i][j] / n - e).abs() <= 6.0 * se + 1e-15,
                "entry ({i}, {j})"
            );
        }
    }
}

fn q_hat() -> [f64; 4] {
    exp_map([0.3, -0.7, 1.1])
}

fn names(v: &[&str]) -> Vec<String> {
    v.iter().map(|s| s.to_string()).collect()
}

#[test]
fn block_names_and_validation() {
    assert_eq!(
        EstimateBlock::from_name("sensor_bias:4", 2).unwrap().name(),
        "sensor_bias:4"
    );
    assert_eq!(
        EstimateBlock::from_name("inertia", 6).unwrap().kind,
        BlockKind::Inertia
    );
    assert!(EstimateBlock::from_name("inertia", 3).is_err());
    assert!(EstimateBlock::from_name("sensor_bias:x", 3).is_err());
    assert!(EstimateBlock::from_name("wheel_momentum", 3).is_err());

    let p = random_spd(6, 7, 1e-4);
    let base = plain_estimate(IDENTITY, [0.01, 0.02, 0.03], &p);
    let mut dup = base.clone();
    dup.blocks[1] = EstimateBlock::from_name("attitude", 3).unwrap();
    assert!(dup.validate().is_err());
    let mut no_rate = base.clone();
    no_rate.blocks[1] = EstimateBlock::from_name("residual_dipole", 3).unwrap();
    assert!(no_rate.validate().is_err());
    let mut negative = base.clone();
    negative.covariance[0] = -1.0;
    assert!(negative.validate().is_err());
    let mut attitude_mean = base;
    attitude_mean.mean[0] = 1e-3;
    assert!(attitude_mean.validate().is_err());
}

#[test]
fn failed_covariance_import_leaves_the_prior_unchanged() {
    let mut invalid = vec![vec![0.0; 6]; 6];
    invalid[3][3] = -5e-13;
    let source = plain_estimate(q_hat(), [0.01, 0.02, 0.03], &invalid);

    let mut plain = AttitudeEstimator::new(IDENTITY, [0.0; 3], [[0.0; 6]; 6], PSD, vec![]).unwrap();
    let prior = plain.clone();
    assert!(plain.import_estimate(&source).is_err());
    assert_eq!(plain, prior);

    let mut ekf = AttitudeEKF::new(IDENTITY, [0.0; 3], [[0.0; 7]; 7], PSD, vec![]).unwrap();
    let prior = ekf.clone();
    assert!(ekf.import_estimate(&source).is_err());
    assert_eq!(ekf, prior);
}

#[test]
fn plain_round_trip_is_identity() {
    let p = random_spd(6, 7, 1e-4);
    let w = [0.01, -0.02, 0.03];
    let mekf = AttitudeEstimator::new(q_hat(), w, mat6(&p), PSD, vec![]).unwrap();
    let e = mekf.export_estimate();
    assert_eq!(e.names(), names(&["attitude", "rate"]));
    assert_eq!(e.covariance, flat(&p));
    let mut other = AttitudeEstimator::new(
        IDENTITY,
        [0.0; 3],
        mat6(&random_spd(6, 1, 1.0)),
        PSD,
        vec![],
    )
    .unwrap();
    let report = other.import_estimate(&e).unwrap();
    assert_eq!(report.copied, names(&["attitude", "rate"]));
    assert!(report.kept.is_empty() && report.dropped.is_empty());
    assert_eq!(other.covariance, mekf.covariance);
    assert_eq!(other.rate, w);
    assert!(max_diff(&other.quaternion, &q_hat()) < 1e-15);
}

#[test]
fn ekf_mapping_at_identity_is_analytic() {
    // G(identity) = 1/2[0; I]: quaternion block P/4, cross term P/2, scalar row 0.
    let mut p = vec![vec![0.0; 6]; 6];
    for (i, v) in [4e-4, 8e-4, 1.2e-3, 1e-6, 2e-6, 3e-6].iter().enumerate() {
        p[i][i] = *v;
    }
    p[0][3] = 2e-6;
    p[3][0] = 2e-6;
    let mut ekf = AttitudeEKF::new(IDENTITY, [0.0; 3], [[0.0; 7]; 7], PSD, vec![]).unwrap();
    ekf.import_estimate(&plain_estimate(IDENTITY, [0.0; 3], &p))
        .unwrap();
    let mut expected: Mat7 = [[0.0; 7]; 7];
    expected[1][1] = 1e-4;
    expected[2][2] = 2e-4;
    expected[3][3] = 3e-4;
    expected[4][4] = 1e-6;
    expected[5][5] = 2e-6;
    expected[6][6] = 3e-6;
    expected[1][4] = 1e-6;
    expected[4][1] = 1e-6;
    let got: Vec<f64> = ekf.covariance.iter().flatten().copied().collect();
    let want: Vec<f64> = expected.iter().flatten().copied().collect();
    assert!(max_diff(&got, &want) < 1e-20);
    assert!(max_diff(&ekf.export_estimate().covariance, &flat(&p)) < 1e-19);
}

#[test]
fn ekf_mapping_matches_monte_carlo() {
    let samples = 200_000usize;
    let p = random_spd(6, 11, 1e-6);
    let q0 = q_hat();
    let mut ekf = AttitudeEKF::new(IDENTITY, [0.0; 3], [[0.0; 7]; 7], PSD, vec![]).unwrap();
    ekf.import_estimate(&plain_estimate(q0, [0.01, 0.02, 0.03], &p))
        .unwrap();
    let p7: Vec<f64> = ekf.covariance.iter().flatten().copied().collect();

    // Import: dtheta ~ N(0, P), q = Exp(dtheta) q_hat, compare [q - q_hat, dw].
    let l6 = cholesky_psd(&p);
    let mut g = Normal(42);
    let mut sum = vec![vec![0.0; 7]; 7];
    for _ in 0..samples {
        let z: Vec<f64> = (0..6).map(|_| g.sample()).collect();
        let d: Vec<f64> = (0..6)
            .map(|i| (0..6).map(|k| l6[i][k] * z[k]).sum())
            .collect();
        let q = multiply(exp_map([d[0], d[1], d[2]]), q0);
        let x = [
            q[0] - q0[0],
            q[1] - q0[1],
            q[2] - q0[2],
            q[3] - q0[3],
            d[3],
            d[4],
            d[5],
        ];
        for i in 0..7 {
            for j in 0..7 {
                sum[i][j] += x[i] * x[j];
            }
        }
    }
    check_sample_covariance(&sum, &p7, samples as f64);

    // Export: sample [dq, dw] from the 7x7, normalize, take the rotation-vector error.
    let rows: Vec<Vec<f64>> = (0..7).map(|i| p7[i * 7..i * 7 + 7].to_vec()).collect();
    let l7 = cholesky_psd(&rows);
    let qc = [
        ekf.quaternion[0],
        -ekf.quaternion[1],
        -ekf.quaternion[2],
        -ekf.quaternion[3],
    ];
    let mut sum = vec![vec![0.0; 6]; 6];
    for _ in 0..samples {
        let z: Vec<f64> = (0..7).map(|_| g.sample()).collect();
        let d: Vec<f64> = (0..7)
            .map(|i| (0..7).map(|k| l7[i][k] * z[k]).sum())
            .collect();
        let q = [
            ekf.quaternion[0] + d[0],
            ekf.quaternion[1] + d[1],
            ekf.quaternion[2] + d[2],
            ekf.quaternion[3] + d[3],
        ];
        let e = log_map(multiply(q, qc));
        let x = [e[0], e[1], e[2], d[4], d[5], d[6]];
        for i in 0..6 {
            for j in 0..6 {
                sum[i][j] += x[i] * x[j];
            }
        }
    }
    let exported = ekf.export_estimate();
    check_sample_covariance(&sum, &exported.covariance, samples as f64);
    assert!(max_diff(&exported.covariance, &flat(&p)) < 1e-20);
}

#[test]
fn ekf_raw_prior_loses_its_radial_component() {
    let q0 = q_hat();
    let p: Mat7 = std::array::from_fn(|i| std::array::from_fn(|j| if i == j { 1e-3 } else { 0.0 }));
    let ekf = AttitudeEKF::new(q0, [0.0; 3], p, PSD, vec![]).unwrap();
    let mut back = AttitudeEKF::new(IDENTITY, [0.0; 3], [[0.0; 7]; 7], PSD, vec![]).unwrap();
    back.import_estimate(&ekf.export_estimate()).unwrap();
    // (I - q q^T) P (I - q q^T) on the quaternion block.
    for i in 0..7 {
        for j in 0..7 {
            let proj = |a: usize, b: usize| {
                (if a == b { 1.0 } else { 0.0 }) - if a < 4 && b < 4 { q0[a] * q0[b] } else { 0.0 }
            };
            let want: f64 = (0..7)
                .map(|k| {
                    (0..7)
                        .map(|m| proj(i, k) * p[k][m] * proj(m, j))
                        .sum::<f64>()
                })
                .sum();
            assert!((back.covariance[i][j] - want).abs() < 1e-18);
        }
    }
}

#[test]
fn hand_built_case_copies_keeps_and_drops() {
    // Source blocks [rate, attitude, inertia, residual_dipole]; the target
    // estimates dipole and torque.
    let blocks = ["rate", "attitude", "inertia", "residual_dipole"];
    let sizes = [3, 3, 6, 3];
    let mut cov = vec![0.0; 225];
    let diag = [
        4e-6, 4e-6, 4e-6, 1e-4, 1e-4, 1e-4, 1e-3, 1e-3, 1e-3, 1e-3, 1e-3, 1e-3, 1e-2, 1e-2, 1e-2,
    ];
    for (i, v) in diag.iter().enumerate() {
        cov[i * 15 + i] = *v;
    }
    for (i, j, v) in [(0, 3, 1e-6), (3, 12, 2e-4), (6, 12, 1e-4)] {
        cov[i * 15 + j] = v;
        cov[j * 15 + i] = v;
    }
    let mut mean = vec![0.0; 15];
    mean[..3].copy_from_slice(&[0.1, -0.2, 0.3]);
    mean[6..9].copy_from_slice(&[0.1, 0.2, 0.3]);
    mean[12..].copy_from_slice(&[0.01, 0.02, 0.03]);
    let source = AttitudeEstimate::new(
        q_hat(),
        blocks
            .iter()
            .zip(sizes)
            .map(|(n, s)| EstimateBlock::from_name(n, s).unwrap())
            .collect(),
        mean,
        cov,
    )
    .unwrap();
    let target = AugmentedAttitudeMEKF::new(
        IDENTITY,
        [0.0; 3],
        (0..12)
            .map(|i| (0..12).map(|j| if i == j { 0.5 } else { 0.0 }).collect())
            .collect(),
        PSD,
        PsdSpec::Scalar(0.0),
        None,
        false,
        None,
        PsdSpec::Scalar(0.0),
        true,
        Some([9.0, 9.0, 9.0]),
        PsdSpec::Scalar(0.0),
        true,
        Some([1e-5, 2e-5, 3e-5]),
        PsdSpec::Scalar(0.0),
        None,
        vec![],
    )
    .unwrap();
    let (result, report) = target.import_estimate(&source, &[]).unwrap();
    assert_eq!(
        report.copied,
        names(&["attitude", "rate", "residual_dipole"])
    );
    assert_eq!(report.kept, names(&["external_torque"]));
    assert_eq!(report.dropped, names(&["inertia"]));
    assert!(max_diff(&result.quaternion, &q_hat()) < 1e-15);
    assert_eq!(result.rate, [0.1, -0.2, 0.3]);
    assert_eq!(result.initial_residual_dipole, [0.01, 0.02, 0.03]);
    assert_eq!(result.initial_external_torque, [1e-5, 2e-5, 3e-5]);
    let mut expected = vec![vec![0.0; 12]; 12];
    for (i, v) in [
        1e-4, 1e-4, 1e-4, 4e-6, 4e-6, 4e-6, 1e-2, 1e-2, 1e-2, 0.5, 0.5, 0.5,
    ]
    .iter()
    .enumerate()
    {
        expected[i][i] = *v;
    }
    expected[0][3] = 1e-6;
    expected[3][0] = 1e-6;
    expected[0][6] = 2e-4;
    expected[6][0] = 2e-4;
    assert_eq!(result.covariance, expected);
}

fn augmented_ukf(q: [f64; 4], w: [f64; 3], p: Vec<Vec<f64>>) -> AugmentedAttitudeUKF {
    AugmentedAttitudeUKF::new(
        q,
        w,
        p,
        PSD,
        PsdSpec::Scalar(1e-9),
        Some(vec![1e-3, -2e-3, 3e-3, 4e-3, -5e-3]),
        true,
        Some([0.2, 0.3, 0.4, 0.01, 0.0, -0.01]),
        PsdSpec::Scalar(1e-8),
        true,
        Some([0.01, 0.02, 0.03]),
        PsdSpec::Scalar(1e-7),
        true,
        Some([1e-6, 2e-6, 3e-6]),
        PsdSpec::Scalar(1e-12),
        None,
        0.5,
        2.0,
        0.0,
        vec![],
    )
    .unwrap()
}

#[test]
fn augmented_round_trip_drop_keep_and_direct_construction() {
    let sensors = [
        ("Gyroscope", true),
        ("AutonomousStarTracker", false),
        ("FineSunSensor", true),
    ];
    let p_aug = random_spd(23, 3, 1e-3);
    let ukf = augmented_ukf(q_hat(), [0.01, -0.02, 0.03], p_aug.clone());
    let e = ukf.export_estimate(&sensors).unwrap();
    assert_eq!(
        e.names(),
        names(&[
            "attitude",
            "rate",
            "sensor_bias:0",
            "sensor_bias:2",
            "inertia",
            "residual_dipole",
            "external_torque"
        ])
    );
    assert_eq!(e.covariance, flat(&p_aug));

    // Round trip through a blank augmented SRUKF.
    let blank = AugmentedAttitudeSRUKF::new(
        IDENTITY,
        [0.0; 3],
        (0..23)
            .map(|i| (0..23).map(|j| if i == j { 1.0 } else { 0.0 }).collect())
            .collect(),
        PSD,
        PsdSpec::Scalar(0.0),
        None,
        true,
        Some([1.0; 6]),
        PsdSpec::Scalar(0.0),
        true,
        None,
        PsdSpec::Scalar(0.0),
        true,
        None,
        PsdSpec::Scalar(0.0),
        None,
        1.0,
        2.0,
        0.0,
        vec![],
    )
    .unwrap();
    let (srukf, report) = blank.import_estimate(&e, &sensors).unwrap();
    assert!(report.kept.is_empty() && report.dropped.is_empty());
    let back = srukf.export_estimate(&sensors).unwrap();
    assert_eq!(back.covariance, e.covariance);
    assert_eq!(back.mean, e.mean);

    // Augmented -> plain drops the augmented blocks.
    let mut mekf = AttitudeMEKF::new(
        AttitudeEstimator::new(IDENTITY, [0.0; 3], [[0.0; 6]; 6], PSD, vec![]).unwrap(),
    );
    let report = mekf.import_estimate(&e).unwrap();
    assert_eq!(
        report.dropped,
        names(&[
            "sensor_bias:0",
            "sensor_bias:2",
            "inertia",
            "residual_dipole",
            "external_torque"
        ])
    );
    let top: Vec<Vec<f64>> = p_aug[..6].iter().map(|r| r[..6].to_vec()).collect();
    assert_eq!(mekf.base.covariance, mat6(&top));

    // Plain -> augmented keeps the target prior with zero cross terms and
    // equals a filter constructed directly with those values.
    let (ukf2, report) = ukf
        .import_estimate(&mekf.export_estimate(), &sensors)
        .unwrap();
    assert_eq!(
        report.kept,
        names(&[
            "sensor_bias:0",
            "sensor_bias:2",
            "inertia",
            "residual_dipole",
            "external_torque"
        ])
    );
    let mut p_direct = p_aug.clone();
    for i in 0..6 {
        for j in 6..23 {
            p_direct[i][j] = 0.0;
            p_direct[j][i] = 0.0;
        }
    }
    assert!(max_diff(&ukf2.base.quaternion, &q_hat()) < 1e-15);
    let direct = augmented_ukf(ukf2.base.quaternion, [0.01, -0.02, 0.03], p_direct);
    assert_eq!(ukf2, direct);
    let (a, b) = (
        ukf2.build_augmented_config(&sensors, None).unwrap(),
        direct.build_augmented_config(&sensors, None).unwrap(),
    );
    assert_eq!(a.0, b.0);
    assert_eq!(a.1, b.1);

    // Five augmented UKF ticks (gyro, star tracker, a fine Sun sensor with no
    // reading) from the imported and the directly constructed filter.
    let config = sensor_config(&[0, 2, 4], &[0, 3, 7]);
    let mut runs =
        [ukf2.clone(), direct.clone()].map(|f| f.into_runtime_state(&sensors, None).unwrap());
    for k in 0..5 {
        let mut readings = tick_readings(k);
        readings.extend([f64::NAN, f64::NAN]);
        for r in runs.iter_mut() {
            let s = &r.base;
            let (q, w, aug, p) = step_augmented_ukf(
                s.quaternion,
                s.rate,
                &s.aug_state,
                &s.covariance,
                s.n_total,
                s.acceleration_psd,
                &s.aug_psd,
                &s.aug_meta,
                &s.sensor_bias_map,
                s.nominal_inertia,
                [0.0; 3],
                [0.0; 3],
                [0.0; 3],
                0.1,
                &readings,
                &config,
                0.5,
                2.0,
                0.0, // augmented_ukf's alpha, beta, kappa
            )
            .unwrap();
            r.base.quaternion = q;
            r.base.rate = w;
            r.base.aug_state = aug;
            r.base.covariance = p;
        }
        assert_eq!(runs[0].base.quaternion, runs[1].base.quaternion);
        assert_eq!(runs[0].base.rate, runs[1].base.rate);
        assert_eq!(runs[0].base.aug_state, runs[1].base.aug_state);
        assert_eq!(runs[0].base.covariance, runs[1].base.covariance);
    }
    assert!(runs[0].base.covariance[0] < direct.base.covariance[0][0]); // tracker updated

    // A bias block of another width for the same sensor is an error.
    let mut wrong = e.clone();
    wrong.blocks[2] = EstimateBlock::from_name("sensor_bias:0", 2).unwrap();
    wrong.blocks[3] = EstimateBlock::from_name("sensor_bias:2", 3).unwrap();
    assert!(wrong.validate().is_ok());
    assert!(ukf.import_estimate(&wrong, &sensors).is_err());
    // Sensors are needed to name bias blocks, and the error says so.
    let message = ukf.export_estimate(&[]).unwrap_err();
    assert!(message.contains("pass sensors="), "{message}");
    assert!(ukf
        .import_estimate(&e, &[])
        .unwrap_err()
        .contains("pass sensors="));
}

#[test]
fn chained_handoff_preserves_state() {
    let p = random_spd(6, 7, 1e-4);
    let w = [0.01, -0.02, 0.03];
    let base = |q, w, p| AttitudeEstimator::new(q, w, p, PSD, vec![]).unwrap();
    let mekf = AttitudeMEKF::new(base(q_hat(), w, mat6(&p)));
    let mut ukf =
        AttitudeSequentialUKF::new(base(IDENTITY, [0.0; 3], [[0.0; 6]; 6]), 0.3, 2.0, 1.0).unwrap();
    ukf.import_estimate(&mekf.export_estimate()).unwrap();
    assert_eq!((ukf.alpha, ukf.kappa), (0.3, 1.0));
    let mut srukf =
        AttitudeSequentialSRUKF::new(base(IDENTITY, [0.0; 3], [[0.0; 6]; 6]), 1.0, 2.0, 0.0)
            .unwrap();
    srukf.import_estimate(&ukf.export_estimate()).unwrap();
    let mut batched =
        AttitudeBatchedUKF::new(base(IDENTITY, [0.0; 3], [[0.0; 6]; 6]), 1.0, 2.0, 0.0).unwrap();
    batched.import_estimate(&srukf.export_estimate()).unwrap();
    assert_eq!(batched.base.covariance, mat6(&p));
    let mut ekf = AttitudeEKF::new(IDENTITY, [0.0; 3], [[0.0; 7]; 7], PSD, vec![]).unwrap();
    ekf.import_estimate(&batched.export_estimate()).unwrap();
    let mut back = AttitudeMEKF::new(base(IDENTITY, [0.0; 3], [[0.0; 6]; 6]));
    back.import_estimate(&ekf.export_estimate()).unwrap();
    assert!(max_diff(&back.base.quaternion, &q_hat()) < 1e-15);
    assert_eq!(back.base.rate, w);
    assert!(max_diff(&flat6(&back.base.covariance), &flat(&p)) < 1e-18);
}

fn flat6(p: &Mat6) -> Vec<f64> {
    p.iter().flatten().copied().collect()
}

fn eye6(sigma: f64) -> [[f64; 6]; 6] {
    std::array::from_fn(|i| std::array::from_fn(|j| if i == j { sigma } else { 0.0 }))
}

/// Sensors of the given codes at the given reading offsets, noise 1e-3.
fn sensor_config(codes: &[i64], offsets: &[usize]) -> SensorConfig {
    let n = codes.len();
    SensorConfig {
        code: codes.to_vec(),
        orientation: vec![IDENTITY; n],
        misalignment: vec![IDENTITY; n],
        bias: vec![[0.0; 6]; n],
        noise_cholesky: vec![eye6(1e-3); n],
        normal: vec![[0.0, 0.0, 1.0]; n],
        fov: vec![[0.0; 2]; n],
        scalars: vec![[0.0; 3]; n],
        enabled: vec![true; n],
        offsets: offsets.to_vec(),
        reference: vec![[0.0; 3]; n],
        ..SensorConfig::default()
    }
}

/// Gyro (3) and star tracker (4) readings at tick k.
fn tick_readings(k: usize) -> Vec<f64> {
    let a = 0.01 * k as f64;
    vec![
        0.01 + 1e-3 * k as f64,
        -0.02,
        0.03,
        a.cos(),
        a.sin(),
        0.0,
        0.0,
    ]
}

#[test]
fn plain_import_keeps_settings_and_runs_like_direct_construction() {
    let p = random_spd(6, 7, 1e-4);
    let w = [0.01, -0.02, 0.03];
    let psd2 = [[1e-7, 0.0, 0.0], [0.0, 2e-7, 0.0], [0.0, 0.0, 3e-7]];
    let record = vec!["kalman_gain".to_owned(), "measurement_residual".to_owned()];
    let base = |q, w, p| AttitudeEstimator::new(q, w, p, psd2, record.clone()).unwrap();
    let e = AttitudeMEKF::new(AttitudeEstimator::new(q_hat(), w, mat6(&p), PSD, vec![]).unwrap())
        .export_estimate();
    let config = sensor_config(&[0, 2], &[0, 3]);
    let blank = [[0.0; 6]; 6];

    let mut mekf = AttitudeMEKF::new(base(IDENTITY, [0.0; 3], blank));
    let source = mekf.clone();
    mekf.import_estimate(&e).unwrap();
    assert_eq!(mekf.base.acceleration_psd, source.base.acceleration_psd);
    assert_eq!(mekf.base.record, source.base.record);
    let direct = AttitudeMEKF::new(base(mekf.base.quaternion, w, mat6(&p)));
    assert_eq!(mekf, direct);
    let (mut a, mut b) = (mekf.base.clone(), direct.base.clone());
    for k in 0..5 {
        for s in [&mut a, &mut b] {
            let (q, w, p) = attitude_mekf::step(
                s.quaternion,
                s.rate,
                s.covariance,
                psd2,
                0.1,
                &tick_readings(k),
                &config,
            )
            .unwrap();
            (s.quaternion, s.rate, s.covariance) = (q, w, p);
        }
        assert_eq!(a, b);
    }

    // EKF: the lifted covariance is G P G^T with G written out entry by entry.
    let mut ekf =
        AttitudeEKF::new(IDENTITY, [0.0; 3], [[0.0; 7]; 7], psd2, record.clone()).unwrap();
    ekf.import_estimate(&e).unwrap();
    assert_eq!(ekf.acceleration_psd, psd2);
    assert_eq!(ekf.record, record);
    let [s0, s1, s2, s3] = q_hat();
    let mut g = [[0.0; 6]; 7];
    let rows = [[-s1, -s2, -s3], [s0, s3, -s2], [-s3, s0, s1], [s2, -s1, s0]];
    for i in 0..4 {
        for j in 0..3 {
            g[i][j] = 0.5 * rows[i][j];
        }
    }
    for i in 0..3 {
        g[4 + i][3 + i] = 1.0;
    }
    for i in 0..7 {
        for j in 0..7 {
            let mut x = 0.0;
            for k in 0..6 {
                for l in 0..6 {
                    x += g[i][k] * p[k][l] * g[j][l];
                }
            }
            assert!((ekf.covariance[i][j] - x).abs() < 1e-19);
        }
    }
    let direct = AttitudeEKF::new(ekf.quaternion, w, ekf.covariance, psd2, record.clone()).unwrap();
    assert_eq!(ekf, direct);
    let (mut a, mut b) = (ekf.clone(), direct);
    for k in 0..5 {
        for s in [&mut a, &mut b] {
            let (q, w, p) = attitude_ekf::step(
                s.quaternion,
                s.rate,
                s.covariance,
                psd2,
                0.1,
                &tick_readings(k),
                &config,
            )
            .unwrap();
            (s.quaternion, s.rate, s.covariance) = (q, w, p);
        }
        assert_eq!(a, b);
    }

    // The three UKF variants keep alpha, beta, kappa and run like a direct
    // construction.
    macro_rules! ukf_case {
        ($t:ident, $m:ident) => {{
            let mut f = $t::new(base(IDENTITY, [0.0; 3], blank), 0.3, 1.5, 0.5).unwrap();
            let source = f.clone();
            f.import_estimate(&e).unwrap();
            assert_eq!(
                (f.alpha, f.beta, f.kappa),
                (source.alpha, source.beta, source.kappa)
            );
            assert_eq!(f.base.record, source.base.record);
            let direct = $t::new(base(f.base.quaternion, w, mat6(&p)), 0.3, 1.5, 0.5).unwrap();
            assert_eq!(f, direct);
            let (mut a, mut b) = (f.base.clone(), direct.base.clone());
            for k in 0..5 {
                for s in [&mut a, &mut b] {
                    let (q, w, p) = $m::step(
                        s.quaternion,
                        s.rate,
                        s.covariance,
                        psd2,
                        0.1,
                        &tick_readings(k),
                        &config,
                        0.3,
                        1.5,
                        0.5,
                    )
                    .unwrap();
                    (s.quaternion, s.rate, s.covariance) = (q, w, p);
                }
                assert_eq!(a, b);
            }
        }};
    }
    ukf_case!(AttitudeSequentialUKF, attitude_sequential_ukf);
    ukf_case!(AttitudeBatchedUKF, attitude_batched_ukf);
    ukf_case!(AttitudeSequentialSRUKF, attitude_sequential_srukf);
}

#[test]
fn symmetry_check_is_relative() {
    // A small covariance with a relatively large asymmetry is rejected;
    // rounding-level asymmetry at a large scale is accepted.
    let mut small: Vec<Vec<f64>> = (0..6)
        .map(|i| (0..6).map(|j| if i == j { 1e-12 } else { 0.0 }).collect())
        .collect();
    small[0][1] = 5e-9;
    let blocks = || {
        vec![
            EstimateBlock::from_name("attitude", 3).unwrap(),
            EstimateBlock::from_name("rate", 3).unwrap(),
        ]
    };
    assert!(AttitudeEstimate::new(IDENTITY, blocks(), vec![0.0; 6], flat(&small)).is_err());
    let mut large: Vec<Vec<f64>> = (0..6)
        .map(|i| (0..6).map(|j| if i == j { 1e6 } else { 0.0 }).collect())
        .collect();
    large[0][1] = 1e-4;
    assert!(AttitudeEstimate::new(IDENTITY, blocks(), vec![0.0; 6], flat(&large)).is_ok());
}

/// d[q, w]/d[dtheta, w] of q = exp(dtheta) (x) q_hat, by central differences.
fn numeric_lift(q: [f64; 4]) -> Vec<Vec<f64>> {
    let mut lift = vec![vec![0.0; 6]; 7];
    let step = 1e-6;
    for k in 0..3 {
        let mut e = [0.0; 3];
        e[k] = step;
        let plus = multiply(exp_map(e), q);
        let minus = multiply(exp_map(e.map(|x| -x)), q);
        for r in 0..4 {
            lift[r][k] = (plus[r] - minus[r]) / (2.0 * step);
        }
    }
    for k in 0..3 {
        lift[4 + k][3 + k] = 1.0;
    }
    lift
}

/// a p a^T for row-major p.
fn congruence(a: &[Vec<f64>], p: &[Vec<f64>]) -> Vec<f64> {
    let (m, k) = (a.len(), p.len());
    let mut out = vec![0.0; m * m];
    for i in 0..m {
        for j in 0..m {
            out[i * m + j] = (0..k)
                .map(|r| (0..k).map(|c| a[i][r] * p[r][c] * a[j][c]).sum::<f64>())
                .sum();
        }
    }
    out
}

fn plain_carry(q: [f64; 4], w: [f64; 3], p: Vec<f64>, full: bool) -> CarryState {
    CarryState {
        quaternion: q,
        rate: w,
        aug_state: Vec::new(),
        covariance: p,
        full_quaternion: full,
        layout: None,
    }
}

fn identity_flat(n: usize) -> Vec<f64> {
    (0..n * n).map(|k| if k % (n + 1) == 0 { 1.0 } else { 0.0 }).collect()
}

#[test]
fn idle_to_ekf_keeps_the_tangent_prior_at_the_held_mean() {
    // The target prior is anisotropic, with nonzero attitude-rate cross terms.
    let prior_q = exp_map([-0.8, 0.4, 0.2]);
    let tangent = random_spd(6, 25, 1e-3);
    let prior = congruence(&numeric_lift(prior_q), &tangent);
    let mut ekf = plain_carry(prior_q, [0.0; 3], prior, true);
    let w = [0.01, -0.02, 0.03];
    ekf.set_held_mean(q_hat(), w).unwrap();
    assert!(max_diff(&ekf.quaternion, &q_hat()) < 1e-15);
    assert_eq!(ekf.rate, w);
    let expected = congruence(&numeric_lift(q_hat()), &tangent);
    let scale = expected.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
    assert!(ekf.covariance.iter().all(|x| x.is_finite()));
    assert!(max_diff(&ekf.covariance, &expected) < 1e-8 * scale);
}

#[test]
fn carry_mekf_to_ekf_is_the_jacobian_lift_and_back() {
    let w = [0.01, -0.02, 0.03];
    let p6 = random_spd(6, 21, 1e-3);
    let mut ekf = plain_carry(IDENTITY, [0.0; 3], identity_flat(7), true);
    carry_estimate(&plain_carry(q_hat(), w, flat(&p6), false), &mut ekf).unwrap();
    assert!(max_diff(&ekf.quaternion, &q_hat()) < 1e-15);
    assert!(max_diff(&ekf.rate, &w) < 1e-15);
    let expected = congruence(&numeric_lift(q_hat()), &p6);
    let scale = expected.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
    assert!(max_diff(&ekf.covariance, &expected) <= 1e-8 * scale);
    let mut back = plain_carry(IDENTITY, [0.0; 3], identity_flat(6), false);
    carry_estimate(&plain_carry(q_hat(), w, expected, true), &mut back).unwrap();
    assert!(max_diff(&back.covariance, &flat(&p6)) <= 1e-8 * 1e-3);
}

#[test]
fn carry_keeps_the_prior_of_a_nonfinite_block() {
    // A QUEST tick without a solution: NaN attitude block, finite rate block.
    let w = [0.01, -0.02, 0.03];
    let mut quest = vec![f64::NAN; 36];
    for i in 0..6 {
        for j in 0..6 {
            if (i < 3) != (j < 3) {
                quest[i * 6 + j] = 0.0;
            } else if i >= 3 {
                quest[i * 6 + j] = if i == j { 1e-8 * (i - 2) as f64 } else { 0.0 };
            }
        }
    }
    let prior = flat(&random_spd(6, 22, 1e-2));
    let mut target = plain_carry(IDENTITY, [0.0; 3], prior.clone(), false);
    carry_estimate(&plain_carry(q_hat(), w, quest.clone(), false), &mut target).unwrap();
    assert!(max_diff(&target.quaternion, &q_hat()) < 1e-15);
    assert_eq!(target.rate, w);
    for i in 0..6 {
        for j in 0..6 {
            let got = target.covariance[i * 6 + j];
            let want = match (i < 3, j < 3) {
                (true, true) => prior[i * 6 + j],
                (false, false) => quest[i * 6 + j],
                _ => 0.0,
            };
            assert_eq!(got, want, "entry ({i}, {j})");
        }
    }
}

#[test]
fn carry_into_augmented_keeps_the_bias_prior_and_back_drops_it() {
    let prior = random_spd(9, 23, 1e-3);
    let estimator = AugmentedAttitudeMEKF::new(
        IDENTITY,
        [0.0; 3],
        prior.clone(),
        PSD,
        PsdSpec::Scalar(1e-12),
        Some(vec![1e-4, -2e-4, 3e-4]),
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
        vec![],
    )
    .unwrap();
    let state = estimator
        .into_runtime_state(&[("Magnetometer", false), ("Gyroscope", true)], None)
        .unwrap();
    let mut target = CarryState {
        quaternion: IDENTITY,
        rate: [0.0; 3],
        aug_state: state.aug_state.clone(),
        covariance: state.covariance.clone(),
        full_quaternion: false,
        layout: Some((state.aug_meta, state.sensor_bias_map.clone())),
    };
    let p6 = flat(&random_spd(6, 24, 1e-4));
    carry_estimate(&plain_carry(q_hat(), [0.0; 3], p6.clone(), false), &mut target).unwrap();
    assert_eq!(target.aug_state, vec![1e-4, -2e-4, 3e-4]);
    for i in 0..9 {
        for j in 0..9 {
            let want = match (i < 6, j < 6) {
                (true, true) => p6[i * 6 + j],
                (false, false) => prior[i][j],
                _ => 0.0,
            };
            assert_eq!(target.covariance[i * 9 + j], want, "entry ({i}, {j})");
        }
    }
    let mut back = plain_carry(IDENTITY, [0.0; 3], identity_flat(6), false);
    carry_estimate(&target, &mut back).unwrap();
    assert_eq!(back.covariance, p6);
}
