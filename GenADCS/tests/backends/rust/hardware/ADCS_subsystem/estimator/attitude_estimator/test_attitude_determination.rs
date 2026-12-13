use super::attitude_determination::{quest, step_determination, triad, AttitudeQUEST, AttitudeTRIAD};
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
