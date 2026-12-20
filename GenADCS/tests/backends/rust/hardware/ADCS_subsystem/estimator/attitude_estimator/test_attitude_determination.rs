// Tests index several arrays at once, like the reference formulas.
#![allow(clippy::needless_range_loop)]

use super::attitude_determination::{
    quest, step_determination, step_request, triad, AttitudeQUEST, AttitudeREQUEST, AttitudeTRIAD,
    REQUEST_MEMORY_SIZE,
};
use super::attitude_mekf::SensorConfig;

fn quat_to_dcm(q: [f64; 4]) -> [[f64; 3]; 3] {
    let [w, x, y, z] = q;
    [
        [
            w * w + x * x - y * y - z * z,
            2.0 * (x * y - w * z),
            2.0 * (x * z + w * y),
        ],
        [
            2.0 * (x * y + w * z),
            w * w - x * x + y * y - z * z,
            2.0 * (y * z - w * x),
        ],
        [
            2.0 * (x * z - w * y),
            2.0 * (y * z + w * x),
            w * w - x * x - y * y + z * z,
        ],
    ]
}

fn mat_vec(a: [[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [
        a[0][0] * v[0] + a[0][1] * v[1] + a[0][2] * v[2],
        a[1][0] * v[0] + a[1][1] * v[1] + a[1][2] * v[2],
        a[2][0] * v[0] + a[2][1] * v[1] + a[2][2] * v[2],
    ]
}

fn norm4(q: [f64; 4]) -> [f64; 4] {
    let n = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    [q[0] / n, q[1] / n, q[2] / n, q[3] / n]
}

fn error_rad(a: [f64; 4], b: [f64; 4]) -> f64 {
    let d = (a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3])
        .abs()
        .min(1.0);
    2.0 * d.acos()
}

#[test]
fn quest_resolve_recovers_exact_pairs_with_weights() {
    let q_true = norm4([0.7, -0.3, 0.5, 0.4]);
    let a_true = quat_to_dcm(q_true);
    let refs = [[1.0, 2.0, -1.0], [-0.5, 1.5, 2.0], [0.2, -1.0, 0.8]];
    let bodies: Vec<[f64; 3]> = refs
        .iter()
        .enumerate()
        .map(|(i, &r)| {
            let b = mat_vec(a_true, r);
            let s = i as f64 + 1.5;
            [b[0] * s, b[1] * s, b[2] * s]
        })
        .collect();
    let est = AttitudeQUEST::new(Some(vec![1.0, 3.0, 0.5]), Vec::new()).unwrap();
    let q = est.resolve(&bodies, &refs).unwrap();
    let err = error_rad(q, q_true);
    assert!(err < 1e-7, "q={q:?} q_true={q_true:?} err={err}");
}

#[test]
fn triad_resolve_and_validation() {
    let q_true = norm4([0.6, 0.4, -0.5, 0.45]);
    let a_true = quat_to_dcm(q_true);
    let r1 = [1.2, -0.4, 0.8];
    let r2 = [-0.3, 1.1, 0.5];
    let est = AttitudeTRIAD::new(Vec::new()).unwrap();
    let q = est
        .resolve(mat_vec(a_true, r1), mat_vec(a_true, r2), r1, r2)
        .unwrap();
    assert!(error_rad(q, q_true) < 1e-7);
    assert!(triad([1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 2.0, 0.0]).is_err());
    assert!(quest(&[[1.0, 0.0, 0.0]], &[[0.0, 1.0, 0.0]], &[1.0]).is_err());
}

#[test]
fn quest_resolve_rejects_degenerate_references() {
    let est = AttitudeQUEST::new(None, Vec::new()).unwrap();
    let bodies = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
    // Both references along x: the roll about that direction is unobservable.
    let refs = [[1.0, 0.0, 0.0], [3.0, 0.0, 0.0]];
    assert!(est.resolve(&bodies, &refs).is_err());
    // Distinct references span a plane and resolve to a unit quaternion.
    let q = est
        .resolve(&bodies, &[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        .unwrap();
    let n = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    assert!((n - 1.0).abs() < 1e-12);
}

#[test]
fn step_determination_resolves_and_holds_in_eclipse() {
    let q_true = norm4([0.85, -0.25, 0.35, 0.3]);
    let a_true = quat_to_dcm(q_true);
    let mag_ref = [0.3, -0.5, 0.8];
    let sun_ref = [
        a_true[2][0],
        a_true[2][1],
        a_true[2][2],
    ];
    let mag_body = mat_vec(a_true, mag_ref);
    let cfg = SensorConfig {
        code: vec![0, 1, 3],
        orientation: vec![[1.0, 0.0, 0.0, 0.0]; 3],
        misalignment: vec![[1.0, 0.0, 0.0, 0.0]; 3],
        bias: vec![[0.0; 6]; 3],
        noise_cholesky: vec![[[0.0; 6]; 6]; 3],
        normal: vec![[0.0; 3], [0.0; 3], [0.0, 0.0, 1.0]],
        fov: vec![[0.0; 2]; 3],
        scalars: vec![[0.0; 3], [0.0; 3], [0.0, 1.0, 0.0]],
        enabled: vec![true; 3],
        offsets: vec![0, 3, 6],
        reference: vec![[0.0; 3]; 3],
        ..SensorConfig::default()
    };
    // The Sun lies along the coarse Sun normal, so the reading is the full
    // sensitivity: a shorter reading would mean an unseen Sun component.
    let mut readings = [0.01, -0.02, 0.03, mag_body[0], mag_body[1], mag_body[2], 1.0];
    let mut q = [1.0, 0.0, 0.0, 0.0];
    let mut w = [0.0; 3];
    let mut covariance = [[0.0; 6]; 6];
    let weights = [1.0; 8];
    step_determination(true, &mut q, &mut w, &mut covariance, &readings, &cfg, mag_ref, sun_ref, [0.0; 3], &weights);
    assert!(error_rad(q, q_true) < 1e-7);
    assert!((w[0] - 0.01).abs() < 1e-12);
    // The Wahba attitude covariance lands in the top-left 3x3 block.
    let p_att = [
        [covariance[0][0], covariance[0][1], covariance[0][2]],
        [covariance[1][0], covariance[1][1], covariance[1][2]],
        [covariance[2][0], covariance[2][1], covariance[2][2]],
    ];
    assert!(p_att.iter().flatten().all(|x| x.is_finite()));
    for i in 0..3 {
        for j in 0..3 {
            assert!((p_att[i][j] - p_att[j][i]).abs() < 1e-12);
        }
    }

    q = [1.0, 0.0, 0.0, 0.0];
    readings[6] = f64::NAN;
    step_determination(true, &mut q, &mut w, &mut covariance, &readings, &cfg, mag_ref, sun_ref, [0.0; 3], &weights);
    assert_eq!(q, [1.0, 0.0, 0.0, 0.0]);
}

/// Sensors gyro, magnetometers with the given limits, then one coarse Sun
/// sensor along +Z, packed in that order.
fn gyro_mags_css(limits: &[f64]) -> SensorConfig {
    let n = limits.len() + 2;
    let mut code = vec![0];
    code.extend(limits.iter().map(|_| 1));
    code.push(3);
    let mut scalars = vec![[0.0; 3]];
    scalars.extend(limits.iter().map(|&l| [l, 0.0, 0.0]));
    scalars.push([0.0, 1.0, 0.0]);
    let mut normal = vec![[0.0; 3]; n];
    normal[n - 1] = [0.0, 0.0, 1.0];
    SensorConfig {
        code,
        orientation: vec![[1.0, 0.0, 0.0, 0.0]; n],
        misalignment: vec![[1.0, 0.0, 0.0, 0.0]; n],
        bias: vec![[0.0; 6]; n],
        noise_cholesky: vec![[[0.0; 6]; 6]; n],
        normal,
        fov: vec![[0.0; 2]; n],
        scalars,
        enabled: vec![true; n],
        offsets: (0..n).map(|k| 3 * k).collect(),
        reference: vec![[0.0; 3]; n],
        ..SensorConfig::default()
    }
}

fn clip(v: [f64; 3], limit: f64) -> [f64; 3] {
    v.map(|x| {
        if limit > 0.0 {
            x.clamp(-limit, limit)
        } else {
            x
        }
    })
}

/// Issue #1038: a magnetometer reading with an axis at its limit is not a
/// direction. The raw reading is tested, before the bias is removed.
#[test]
fn step_determination_skips_a_clipped_magnetometer() {
    let q_true = norm4([0.85, -0.25, 0.35, 0.3]);
    let a_true = quat_to_dcm(q_true);
    let mag_ref = [0.3, -0.5, 0.8];
    let sun_ref = [a_true[2][0], a_true[2][1], a_true[2][2]];
    let raw = mat_vec(a_true, mag_ref);
    let length = (raw[0] * raw[0] + raw[1] * raw[1] + raw[2] * raw[2]).sqrt();
    let mag_body = raw.map(|x| x / length);
    let largest = mag_body.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
    let weights = [1.0; 8];
    for use_quest in [true, false] {
        // One magnetometer and the Sun: at its limit only the Sun is left, so
        // there is no fix; just below it, and with no limit, it is used.
        for limit in [0.0, largest * (1.0 + 1e-9), largest, 0.5 * largest] {
            let cfg = gyro_mags_css(&[limit]);
            let m = clip(mag_body, limit);
            let readings = [0.01, -0.02, 0.03, m[0], m[1], m[2], 1.0];
            let mut q = [1.0, 0.0, 0.0, 0.0];
            let mut w = [0.0; 3];
            let mut covariance = [[0.0; 6]; 6];
            step_determination(
                use_quest,
                &mut q,
                &mut w,
                &mut covariance,
                &readings,
                &cfg,
                mag_ref,
                sun_ref,
                [0.0; 3],
                &weights,
            );
            let block = (0..3).flat_map(|i| (0..3).map(move |j| (i, j)));
            if limit == 0.0 || limit > largest {
                assert!(error_rad(q, q_true) < 1e-7, "limit {limit}");
                assert!(block.clone().all(|(i, j)| covariance[i][j].is_finite()));
            } else {
                assert_eq!(q, [1.0, 0.0, 0.0, 0.0], "limit {limit}");
                assert!(block.clone().all(|(i, j)| covariance[i][j].is_nan()));
            }
        }
        // A second, clipped magnetometer is skipped: the attitude comes from
        // the unlimited one and the Sun alone, so it is exact.
        let cfg = gyro_mags_css(&[0.0, 0.5 * largest]);
        let m = clip(mag_body, 0.5 * largest);
        let readings = [
            0.01,
            -0.02,
            0.03,
            mag_body[0],
            mag_body[1],
            mag_body[2],
            m[0],
            m[1],
            m[2],
            1.0,
        ];
        let mut q = [1.0, 0.0, 0.0, 0.0];
        let mut w = [0.0; 3];
        let mut covariance = [[0.0; 6]; 6];
        step_determination(
            use_quest,
            &mut q,
            &mut w,
            &mut covariance,
            &readings,
            &cfg,
            mag_ref,
            sun_ref,
            [0.0; 3],
            &weights,
        );
        assert!(error_rad(q, q_true) < 1e-7);
    }
}

fn rodrigues(v: [f64; 3]) -> [[f64; 3]; 3] {
    let angle = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if angle == 0.0 {
        return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    }
    let u = [v[0] / angle, v[1] / angle, v[2] / angle];
    let k = [[0.0, -u[2], u[1]], [u[2], 0.0, -u[0]], [-u[1], u[0], 0.0]];
    let (s, c) = (angle.sin(), 1.0 - angle.cos());
    std::array::from_fn(|i| {
        std::array::from_fn(|j| {
            let kk: f64 = (0..3).map(|m| k[i][m] * k[m][j]).sum();
            (if i == j { 1.0 } else { 0.0 }) + s * k[i][j] + c * kk
        })
    })
}

fn mat_mul(a: [[f64; 3]; 3], b: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    std::array::from_fn(|i| std::array::from_fn(|j| (0..3).map(|m| a[i][m] * b[m][j]).sum()))
}

fn inverse(m: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let cof = |r: usize, c: usize| {
        let (r1, r2) = ((r + 1) % 3, (r + 2) % 3);
        let (c1, c2) = ((c + 1) % 3, (c + 2) % 3);
        m[r1][c1] * m[r2][c2] - m[r1][c2] * m[r2][c1]
    };
    let det = m[0][0] * cof(0, 0) + m[0][1] * cof(0, 1) + m[0][2] * cof(0, 2);
    std::array::from_fn(|i| std::array::from_fn(|j| cof(j, i) / det))
}

#[test]
fn request_validates_rho_and_starts_empty() {
    for bad in [0.0, -0.5, 1.5, f64::NAN] {
        assert!(AttitudeREQUEST::new(bad, None, Vec::new()).is_err());
    }
    assert!(AttitudeREQUEST::new(1.0, Some(vec![1.0, -1.0]), Vec::new()).is_err());
    let request = AttitudeREQUEST::new(0.9, None, Vec::new()).unwrap();
    assert_eq!(request.rho, 0.9);
    assert_eq!(request.memory, [0.0; REQUEST_MEMORY_SIZE]);
}

#[test]
fn request_resolves_from_a_magnetometer_once_the_field_has_turned() {
    // Noise-free gyro and magnetometer (sigma at the 1e-6 rad floor), constant
    // body rate, inertial field turning 4e-3 rad per tick. One direction gives
    // no solution; from the second tick on the attitude is exact and the
    // covariance is the Shuster-Oh covariance of every direction so far,
    // turned into the current body frame.
    let cfg = SensorConfig {
        code: vec![0, 1],
        orientation: vec![[1.0, 0.0, 0.0, 0.0]; 2],
        misalignment: vec![[1.0, 0.0, 0.0, 0.0]; 2],
        bias: vec![[0.0; 6]; 2],
        noise_cholesky: vec![[[0.0; 6]; 6]; 2],
        normal: vec![[0.0; 3]; 2],
        fov: vec![[0.0; 2]; 2],
        scalars: vec![[0.0; 3]; 2],
        enabled: vec![true; 2],
        offsets: vec![0, 3],
        reference: vec![[0.0; 3]; 2],
        ..SensorConfig::default()
    };
    let rate = [0.02, -0.01, 0.015];
    let axis_norm = (0.3f64 * 0.3 + 0.9 * 0.9 + 0.2 * 0.2).sqrt();
    let axis = [0.3 / axis_norm, 0.9 / axis_norm, -0.2 / axis_norm];
    let field0: [f64; 3] = [2.0e-5, -1.0e-5, 3.0e-5];
    let field_norm = (field0[0] * field0[0] + field0[1] * field0[1] + field0[2] * field0[2]).sqrt();
    let initial = quat_to_dcm(norm4([0.85, -0.25, 0.35, 0.3]));
    let sigma = 1e-6;
    let mut q = [1.0, 0.0, 0.0, 0.0];
    let mut w = [0.0; 3];
    let mut covariance = [[0.0; 6]; 6];
    let mut memory = [0.0; REQUEST_MEMORY_SIZE];
    let mut fields: Vec<[f64; 3]> = Vec::new();
    for tick in 0..20 {
        let t = tick as f64;
        // A(t + dt) = exp(-[w x] dt) A(t), and the field turns in inertial space.
        let attitude = mat_mul(rodrigues([-rate[0] * t, -rate[1] * t, -rate[2] * t]), initial);
        let field = mat_vec(
            rodrigues([4e-3 * t * axis[0], 4e-3 * t * axis[1], 4e-3 * t * axis[2]]),
            field0,
        );
        fields.push([field[0] / field_norm, field[1] / field_norm, field[2] / field_norm]);
        let body = mat_vec(attitude, field);
        let readings = [rate[0], rate[1], rate[2], body[0], body[1], body[2]];
        step_request(
            &mut q,
            &mut w,
            &mut covariance,
            &mut memory,
            1.0,
            if tick == 0 { 0.0 } else { 1.0 },
            &readings,
            &cfg,
            field,
            [0.0; 3],
            [0.0; 3],
            &[],
        );
        assert_eq!(w, rate);
        if tick == 0 {
            assert!((0..3).all(|i| (0..3).all(|j| covariance[i][j].is_nan())));
            assert_eq!(q, [1.0, 0.0, 0.0, 0.0]);
            continue;
        }
        let estimate = quat_to_dcm(q);
        for i in 0..3 {
            for j in 0..3 {
                assert!((estimate[i][j] - attitude[i][j]).abs() < 1e-7);
            }
        }
        let mut information = [[0.0; 3]; 3];
        for r in &fields {
            let b = mat_vec(attitude, *r);
            for i in 0..3 {
                for j in 0..3 {
                    let ident = if i == j { 1.0 } else { 0.0 };
                    information[i][j] += (ident - b[i] * b[j]) / (sigma * sigma);
                }
            }
        }
        let expected = inverse(information);
        let scale = expected.iter().flatten().fold(0.0f64, |m, x| m.max(x.abs()));
        for i in 0..3 {
            for j in 0..3 {
                assert!((covariance[i][j] - expected[i][j]).abs() < 1e-5 * scale);
            }
        }
        // The rate block and the cross terms are not touched.
        for i in 0..6 {
            for j in 0..6 {
                if i >= 3 || j >= 3 {
                    assert_eq!(covariance[i][j], 0.0);
                }
            }
        }
    }
    assert_eq!(memory[1], 20.0);
}

// Reviewer regressions: observability from the inertial references, and the
// process noise of the rate that was actually used. Stationary body, exact
// magnetometer along an inertial axis, 1 nT on 30 uT, gyro noise 1e-3 rad/s.
const B_FIELD: f64 = 30e-6;
const B_STD: f64 = 1e-9;
const G_STD: f64 = 1e-3;

fn noisy_gyro_magnetometer() -> SensorConfig {
    let mut gyro = [[0.0; 6]; 6];
    let mut mag = [[0.0; 6]; 6];
    for i in 0..3 {
        gyro[i][i] = G_STD;
        mag[i][i] = B_STD;
    }
    SensorConfig {
        code: vec![0, 1],
        orientation: vec![[1.0, 0.0, 0.0, 0.0]; 2],
        misalignment: vec![[1.0, 0.0, 0.0, 0.0]; 2],
        bias: vec![[0.0; 6]; 2],
        noise_cholesky: vec![gyro, mag],
        normal: vec![[0.0; 3]; 2],
        fov: vec![[0.0; 2]; 2],
        scalars: vec![[0.0; 3]; 2],
        enabled: vec![true; 2],
        offsets: vec![0, 3],
        reference: vec![[0.0; 3]; 2],
        ..SensorConfig::default()
    }
}

/// REQUEST on a stationary body (body field = inertial field); per tick a gyro
/// reading and an optional field. Returns the attitude block and the
/// quaternion after every tick, NaN block while unresolved.
fn fixed_run(gyros: &[[f64; 3]], fields: &[Option<[f64; 3]>]) -> Vec<([[f64; 3]; 3], [f64; 4])> {
    let cfg = noisy_gyro_magnetometer();
    let mut q = [1.0, 0.0, 0.0, 0.0];
    let mut w = [0.0; 3];
    let mut covariance = [[0.0; 6]; 6];
    let mut memory = [0.0; REQUEST_MEMORY_SIZE];
    let mut out = Vec::new();
    for (tick, (gyro, field)) in gyros.iter().zip(fields).enumerate() {
        let mag = field.unwrap_or([f64::NAN; 3]);
        let readings = [gyro[0], gyro[1], gyro[2], mag[0], mag[1], mag[2]];
        step_request(
            &mut q,
            &mut w,
            &mut covariance,
            &mut memory,
            1.0,
            if tick == 0 { 0.0 } else { 1.0 },
            &readings,
            &cfg,
            field.unwrap_or([B_FIELD, 0.0, 0.0]),
            [0.0; 3],
            [0.0; 3],
            &[],
        );
        out.push((std::array::from_fn(|i| std::array::from_fn(|j| covariance[i][j])), q));
    }
    out
}

const X_FIELD: [f64; 3] = [B_FIELD, 0.0, 0.0];
const Y_FIELD: [f64; 3] = [0.0, B_FIELD, 0.0];
const NAN3: [f64; 3] = [f64::NAN; 3];

fn is_resolved(p: &[[f64; 3]; 3]) -> bool {
    p.iter().flatten().all(|v| v.is_finite())
}

#[test]
fn request_fixed_reference_stays_unresolved_whatever_the_gyro_says() {
    // The same inertial and body field at 0 s and 1 s. A gyro error turns the
    // body vectors apart, but the inertial references span one direction: the
    // rotation about the field is unobservable, so no solution is reported.
    for first_z in [0.0, 1e-3] {
        let run = fixed_run(
            &[[0.0, 0.0, first_z], [0.0; 3], [0.0; 3]],
            &[Some(X_FIELD), Some(X_FIELD), Some(X_FIELD)],
        );
        for (p, q) in run {
            assert!(!is_resolved(&p), "first_z = {first_z}");
            assert_eq!(q, [1.0, 0.0, 0.0, 0.0]);
        }
    }
}

fn expected_after_perpendicular_references() -> [[f64; 3]; 3] {
    // F_1 = diag(1, 1, 2) / s^2 and the information of the first tick alone
    // F_0 = diag(0, 1, 1) / s^2, s the direction sigma. The first interval's
    // rate noise (1e-6 rad^2 per axis) adds F_0 N F_0, so
    // P = F_1^-1 (F_1 + F_0 N F_0) F_1^-1, diagonal.
    let s2 = (B_STD / B_FIELD) * (B_STD / B_FIELD);
    let n = G_STD * G_STD;
    let f1 = [1.0 / s2, 1.0 / s2, 2.0 / s2];
    let f0 = [0.0, 1.0 / s2, 1.0 / s2];
    let mut p = [[0.0; 3]; 3];
    for i in 0..3 {
        p[i][i] = (f1[i] + f0[i] * n * f0[i]) / (f1[i] * f1[i]);
    }
    p
}

fn assert_diag_close(p: &[[f64; 3]; 3], expected: &[[f64; 3]; 3], rel: f64) {
    for i in 0..3 {
        for j in 0..3 {
            assert!(
                (p[i][j] - expected[i][j]).abs() <= rel * expected[i][i].abs().max(expected[j][j].abs()),
                "{i}{j}: {} vs {}",
                p[i][j],
                expected[i][j]
            );
        }
    }
}

#[test]
fn request_propagation_noise_is_that_of_the_rate_used() {
    // x then y references, then a second without a direction. The interval
    // used the previous tick's valid zero rate and adds its noise, 1e-6 rad^2
    // per axis, whether the gyro on arrival is a valid zero or missing.
    let expected = expected_after_perpendicular_references();
    for arriving in [[0.0; 3], NAN3] {
        let run = fixed_run(
            &[[0.0; 3], [0.0; 3], arriving],
            &[Some(X_FIELD), Some(Y_FIELD), None],
        );
        assert!(!is_resolved(&run[0].0));
        assert!(is_resolved(&run[1].0) && is_resolved(&run[2].0));
        assert_diag_close(&run[1].0, &expected, 1e-9);
        let added: [[f64; 3]; 3] =
            std::array::from_fn(|i| std::array::from_fn(|j| run[2].0[i][j] - run[1].0[i][j]));
        let noise = std::array::from_fn(|i| {
            std::array::from_fn(|j| if i == j { G_STD * G_STD } else { 0.0 })
        });
        assert_diag_close(&added, &noise, 1e-6);
    }
}

#[test]
fn request_missing_previous_gyro_holds_the_rate_and_its_noise() {
    // The old gyro error's share after the y field is diag(0, 1, 1/2).
    // Reusing it for another second adds 1 + twice that share per axis.
    let run = fixed_run(
        &[[0.0; 3], NAN3, NAN3],
        &[Some(X_FIELD), Some(Y_FIELD), None],
    );
    assert_diag_close(&run[1].0, &expected_after_perpendicular_references(), 1e-9);
    let added: [[f64; 3]; 3] =
        std::array::from_fn(|i| std::array::from_fn(|j| run[2].0[i][j] - run[1].0[i][j]));
    let noise = std::array::from_fn(|i| {
        std::array::from_fn(|j| if i == j { [1., 3., 2.][i] * G_STD * G_STD } else { 0. })
    });
    assert_diag_close(&added, &noise, 1e-9);
    // No gyro reading ever: no rate noise, no added covariance.
    let none = fixed_run(&[NAN3, NAN3, NAN3], &[Some(X_FIELD), Some(Y_FIELD), None]);
    let s2 = (B_STD / B_FIELD) * (B_STD / B_FIELD);
    let bare: [[f64; 3]; 3] = std::array::from_fn(|i| {
        std::array::from_fn(|j| if i == j { s2 / [1.0, 1.0, 2.0][i] } else { 0.0 })
    });
    assert_diag_close(&none[1].0, &bare, 1e-9);
    assert_diag_close(&none[2].0, &bare, 1e-9);
}

#[test]
fn request_held_gyro_accumulates_one_error_over_ten_seconds() {
    for (arrival, factor) in [(NAN3, 100.), ([0.; 3], 10.)] {
        let mut gyros = [arrival; 12];
        gyros[..2].fill([0.; 3]);
        let mut fields = [None; 12];
        fields[0] = Some(X_FIELD);
        fields[1] = Some(Y_FIELD);
        let run = fixed_run(&gyros, &fields);
        for i in 0..3 {
            let added = run[11].0[i][i] - run[1].0[i][i];
            assert!((added - factor * G_STD * G_STD).abs() < 1e-15);
        }
    }
}

#[test]
fn request_large_weight_cannot_resolve_parallel_references() {
    let mut cfg = noisy_gyro_magnetometer();
    for i in 0..3 {
        cfg.noise_cholesky[1][i][i] = 1e-12;
    }
    let field = [2e-5, 1e-5, 2e-5];
    let mut q = [1., 0., 0., 0.];
    let mut w = [0.; 3];
    let mut covariance = [[0.; 6]; 6];
    let mut memory = [0.; REQUEST_MEMORY_SIZE];
    for reference in [field, field, Y_FIELD] {
        let readings = [[0.; 3], reference].concat();
        step_request(
            &mut q, &mut w, &mut covariance, &mut memory, 1., 1., &readings, &cfg,
            reference, [0.; 3], [0.; 3], &[1., 1e6],
        );
        for row in &covariance[..3] {
            if reference == Y_FIELD {
                assert!(row[..3].iter().all(|x| x.is_finite()));
            } else {
                assert!(row[..3].iter().all(|x| x.is_nan()));
            }
        }
    }
}

#[test]
fn request_turning_field_resolves_with_a_gyro_error() {
    // Positive control: stationary body, field turning 4e-3 rad per tick, the
    // first gyro sample reads 1e-3 rad/s about z (a 1 sigma error). The
    // inertial references span two directions, so it resolves; the error
    // against the truth is within a few sigma of the recorded covariance.
    let cfg = noisy_gyro_magnetometer();
    let axis_norm = (0.3f64 * 0.3 + 0.9 * 0.9 + 0.2 * 0.2).sqrt();
    let axis = [0.3 / axis_norm, 0.9 / axis_norm, -0.2 / axis_norm];
    let initial = quat_to_dcm(norm4([0.85, -0.25, 0.35, 0.3]));
    let mut q = [1.0, 0.0, 0.0, 0.0];
    let mut w = [0.0; 3];
    let mut covariance = [[0.0; 6]; 6];
    let mut memory = [0.0; REQUEST_MEMORY_SIZE];
    for tick in 0..41 {
        let t = tick as f64;
        let field = mat_vec(rodrigues([4e-3 * t * axis[0], 4e-3 * t * axis[1], 4e-3 * t * axis[2]]), X_FIELD);
        let body = mat_vec(initial, field);
        let gyro = if tick == 0 { [0.0, 0.0, 1e-3] } else { [0.0; 3] };
        let readings = [gyro[0], gyro[1], gyro[2], body[0], body[1], body[2]];
        step_request(
            &mut q, &mut w, &mut covariance, &mut memory, 1.0,
            if tick == 0 { 0.0 } else { 1.0 }, &readings, &cfg, field, [0.0; 3], [0.0; 3], &[],
        );
    }
    let p: [[f64; 3]; 3] = std::array::from_fn(|i| std::array::from_fn(|j| covariance[i][j]));
    assert!(is_resolved(&p));
    // Body-frame rotation vector from the estimate to the truth, small: the
    // error matrix truth * estimate^T = I + [e]x.
    let t = mat_mul(initial, transpose_of(quat_to_dcm(q)));
    let e = [0.5 * (t[2][1] - t[1][2]), 0.5 * (t[0][2] - t[2][0]), 0.5 * (t[1][0] - t[0][1])];
    let pinv = inverse(p);
    let pe = mat_vec(pinv, e);
    let nees = e[0] * pe[0] + e[1] * pe[1] + e[2] * pe[2];
    assert!(nees < 25.0, "nees {nees}");
    assert!(e.iter().map(|x| x * x).sum::<f64>().sqrt() < 5e-3);
}

fn transpose_of(a: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    std::array::from_fn(|r| std::array::from_fn(|c| a[c][r]))
}
