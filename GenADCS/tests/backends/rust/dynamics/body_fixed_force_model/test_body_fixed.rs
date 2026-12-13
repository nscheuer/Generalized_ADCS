// Body-fixed force kernel against hand-computed values. No Python.
use crate::body_fixed_force_model::{body_fixed_force as kernel, body_fixed_force_body};

const ZERO: [[f64; 3]; 3] = [[0.; 3]; 3];
const STREAM: u32 = 0x6000_0000;

#[test]
fn offset_point_gives_r_cross_f() {
    // Point (0, 0.1, 0) m, force (1e-3, 0, 0) N: r x F = (0, 0, -1e-4) N m.
    let (force_i, torque_b) =
        kernel([1., 0., 0., 0.], [1e-3, 0., 0.], [0., 0.1, 0.], ZERO, 0, 0, STREAM);
    assert_eq!(force_i, [1e-3, 0., 0.]);
    assert!((torque_b[2] + 1e-4).abs() < 1e-20 && torque_b[0] == 0. && torque_b[1] == 0.);
    let (_, through) = kernel([1., 0., 0., 0.], [1e-3, 2e-3, 0.], [0.; 3], ZERO, 0, 0, STREAM);
    assert_eq!(through, [0.; 3]);
}

#[test]
fn body_force_is_rotated_to_inertial() {
    // q_b_from_i = [cos 45, 0, 0, sin 45] maps inertial -y onto body +x.
    let h = 0.5_f64.sqrt();
    let (force_i, _) = kernel([h, 0., 0., h], [1., 0., 0.], [0.; 3], ZERO, 0, 0, STREAM);
    assert!(force_i[0].abs() < 1e-15 && (force_i[1] + 1.).abs() < 1e-15 && force_i[2].abs() < 1e-15);
}

#[test]
fn force_and_torque_share_one_noise_draw() {
    let factor = [[1e-4, 0., 0.], [0., 1e-4, 0.], [0., 0., 1e-4]];
    let z = philox_native::philox::standard_normals(5, 11, STREAM + 2, 3);
    let noisy = [1e-3 + 1e-4 * z[0], 1e-4 * z[1], 1e-4 * z[2]];
    assert_eq!(body_fixed_force_body([1e-3, 0., 0.], factor, 5, 11, STREAM + 2), noisy);
    let (force_i, torque_b) =
        kernel([1., 0., 0., 0.], [1e-3, 0., 0.], [0., 0.1, 0.], factor, 5, 11, STREAM + 2);
    for i in 0..3 {
        assert!((force_i[i] - noisy[i]).abs() < 1e-18);
    }
    let expected = [0.1 * noisy[2], 0., -0.1 * noisy[0]];
    for i in 0..3 {
        assert!((torque_b[i] - expected[i]).abs() < 1e-20);
    }
    assert_eq!(body_fixed_force_body([1., 2., 3.], ZERO, 5, 11, STREAM), [1., 2., 3.]);
}
