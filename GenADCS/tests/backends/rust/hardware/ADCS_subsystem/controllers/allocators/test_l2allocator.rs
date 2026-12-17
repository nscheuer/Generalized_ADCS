use nalgebra::DMatrix;

use crate::controllers::allocator::{allocate_l2, Allocator, L2Allocator};

#[test]
fn test_l2_allocator_solves_minimum_norm_and_saturates() {
    let s3 = 1.0 / 3.0_f64.sqrt();
    let a_mat = DMatrix::from_row_slice(
        3,
        4,
        &[1.0, 0.0, 0.0, s3, 0.0, 1.0, 0.0, s3, 0.0, 0.0, 1.0, s3],
    );
    let a_pinv = a_mat.clone().pseudo_inverse(1e-15).unwrap();
    let null_proj = DMatrix::identity(4, 4) - &a_pinv * &a_mat;
    let tau_c = [0.3, -0.1, 0.2];
    let u = allocate_l2(tau_c, &a_pinv, &null_proj, &[0.0; 4], &[1.0; 4]);
    assert_eq!(L2Allocator.kind(), 0);
    let u_vec = DMatrix::from_column_slice(4, 1, &u);
    let prod = &a_mat * &u_vec;
    for i in 0..3 {
        assert!((prod[(i, 0)] - tau_c[i]).abs() < 1e-12);
    }

    let u_sat = allocate_l2([2.0, 0.0, 0.0], &a_pinv, &null_proj, &[0.0; 4], &[0.2; 4]);
    assert!(u_sat.iter().all(|&v| v.abs() <= 0.2 + 1e-12));
}

#[test]
fn test_l2_largest_feasible_null_motion() {
    // Two parallel x wheels can take half of the requested null motion.
    let split = DMatrix::from_row_slice(
        4,
        3,
        &[0.5, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
    );
    let mut proj = DMatrix::zeros(4, 4);
    proj[(0, 0)] = 0.5;
    proj[(0, 1)] = -0.5;
    proj[(1, 0)] = -0.5;
    proj[(1, 1)] = 0.5;
    let u = allocate_l2(
        [0.4, 0.0, 0.0],
        &split,
        &proj,
        &[0.6, -0.6, 0.0, 0.0],
        &[0.5; 4],
    );
    assert_eq!(u.len(), 4);
    for (actual, expected) in u.iter().zip([0.5, -0.1, 0.0, 0.0]) {
        assert!((actual - expected).abs() < 1e-14);
    }
}

#[test]
fn in_place_control_matches_zero_desaturation_with_limits_and_idle_wheels() {
    use crate::controllers::allocator::l2allocator::allocate_l2_control;
    let a_pinv = DMatrix::from_row_slice(
        4,
        3,
        &[1., 0., 0., 0., 1., 0., 0., 0., 1., -0.6, -0.8, 0.],
    );
    let limits = [0.2, 0.3, 0.0, 0.1];
    let mut commands = [f64::NAN; 4];
    for torque in [[0.1, 0.2, 0.3], [-0.4, 0.7, -0.1], [0.; 3]] {
        let reference = allocate_l2(torque, &a_pinv, &DMatrix::identity(4, 4), &[0.; 4], &limits);
        allocate_l2_control(torque, &a_pinv, &limits, &mut commands);
        for (actual, expected) in commands.iter().zip(reference) {
            assert_eq!(actual.to_bits(), expected.to_bits());
        }
    }
}
