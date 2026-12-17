use super::{quat_to_mat3, quat_to_rotvec, rotvec_to_quat, so3_left_jacobian};

/// The left Jacobian is the mean of Exp(s v) for s from 0 to 1, which does not
/// use the closed form. The angles include both sides of the 1e-5 rad series
/// limit, where 1 - cos t has lost most of its digits.
#[test]
fn left_jacobian_matches_its_integral() {
    let norm = (1.0f64 + 4.0 + 0.25).sqrt();
    let axis = [1.0 / norm, -2.0 / norm, 0.5 / norm];
    for angle in [0.0, 1e-13, 1e-9, 9.9e-6, 1.01e-5, 1e-3, 0.4, 2.5] {
        let v = axis.map(|x| angle * x);
        let n = 200; // Simpson's rule
        let mut mean = [[0.0; 3]; 3];
        for i in 0..=n {
            let weight = match i {
                0 => 1.0,
                _ if i == n => 1.0,
                _ if i % 2 == 1 => 4.0,
                _ => 2.0,
            };
            let rotation = quat_to_mat3(rotvec_to_quat(v.map(|x| x * i as f64 / n as f64)));
            for r in 0..3 {
                for c in 0..3 {
                    mean[r][c] += weight * rotation[r][c] / (3.0 * n as f64);
                }
            }
        }
        let jacobian = so3_left_jacobian(v);
        for r in 0..3 {
            for c in 0..3 {
                assert!((jacobian[r][c] - mean[r][c]).abs() < 2e-10, "angle {angle}");
            }
        }
        let q = rotvec_to_quat(v);
        for back in [quat_to_rotvec(q), quat_to_rotvec(q.map(|x| -x))] {
            for i in 0..3 {
                assert!((back[i] - v[i]).abs() <= 1e-15 + 1e-14 * angle);
            }
        }
    }
}
