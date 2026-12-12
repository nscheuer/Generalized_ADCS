use nalgebra::DMatrix;

use crate::controllers::allocator::{
    allocate_l2, allocate_lp, check_combined_sizes, check_l2_sizes, check_linfinity_sizes,
};

fn rejects(result: Result<(), String>, arg: &str) -> bool {
    matches!(result, Err(msg) if msg.contains(arg))
}

#[test]
fn test_wheel_allocator_sizes_are_checked() {
    // Four wheels. Only the sizes are checked, so any 4 x 3 a_pinv will do.
    let a_pinv = DMatrix::from_element(4, 3, 1.0);
    let null_proj = DMatrix::<f64>::identity(4, 4);
    let null_basis = DMatrix::from_element(4, 1, 1.0);
    let u_0 = [0.0; 4];
    let max_torque = [1e-3; 4];

    assert!(check_l2_sizes(&a_pinv, &null_proj, &u_0, &max_torque).is_ok());
    assert!(rejects(
        check_l2_sizes(&a_pinv, &null_proj, &u_0, &max_torque[..1]),
        "max_torque"
    ));
    let a_pinv_4x2 = a_pinv.columns(0, 2).into_owned();
    assert!(rejects(
        check_l2_sizes(&a_pinv_4x2, &null_proj, &u_0, &max_torque),
        "a_pinv"
    ));
    let null_proj_2x4 = null_proj.rows(0, 2).into_owned();
    assert!(rejects(
        check_l2_sizes(&a_pinv, &null_proj_2x4, &u_0, &max_torque),
        "null_proj"
    ));
    assert!(rejects(
        check_l2_sizes(&a_pinv, &null_proj, &u_0[..2], &max_torque),
        "null_proj"
    ));

    assert!(check_linfinity_sizes(&a_pinv, &null_basis, &null_proj, &u_0, &max_torque).is_ok());
    // The controller passes a 4 x 0 null basis when the wheels span no null space.
    let no_null = DMatrix::<f64>::zeros(4, 0);
    assert!(check_linfinity_sizes(&a_pinv, &no_null, &null_proj, &u_0, &max_torque).is_ok());
    let null_basis_2x1 = null_basis.rows(0, 2).into_owned();
    assert!(rejects(
        check_linfinity_sizes(&a_pinv, &null_basis_2x1, &null_proj, &u_0, &max_torque),
        "null_basis"
    ));
    assert!(rejects(
        check_linfinity_sizes(&a_pinv, &null_basis, &null_proj, &u_0, &max_torque[..1]),
        "max_torque"
    ));
}

#[test]
fn test_combined_allocator_sizes_are_checked() {
    let a_rw = DMatrix::<f64>::identity(3, 3);
    let a_mtq = DMatrix::<f64>::identity(3, 3);
    let rw_max = [1e-3; 3];
    let mtq_max = [0.2; 3];

    assert!(check_combined_sizes(&a_rw, &a_mtq, &rw_max, &mtq_max).is_ok());
    // Wheels only, as the controller calls LP/QP when magnetorquers dump momentum.
    assert!(check_combined_sizes(&a_rw, &DMatrix::zeros(3, 0), &rw_max, &[]).is_ok());
    assert!(rejects(
        check_combined_sizes(&a_rw, &a_mtq, &rw_max[..1], &mtq_max),
        "rw_max_torque"
    ));
    assert!(rejects(
        check_combined_sizes(&a_rw, &a_mtq, &rw_max, &[]),
        "mtq_max_dipole"
    ));
    let a_rw_2x3 = a_rw.rows(0, 2).into_owned();
    assert!(rejects(
        check_combined_sizes(&a_rw_2x3, &a_mtq, &rw_max, &mtq_max),
        "a_rw"
    ));
    let a_mtq_2x3 = a_mtq.rows(0, 2).into_owned();
    assert!(rejects(
        check_combined_sizes(&a_rw, &a_mtq_2x3, &rw_max, &mtq_max),
        "a_mtq"
    ));
}

#[test]
fn test_allocators_accept_consistent_sizes() {
    // Three orthogonal wheels with a_pinv = I and no null space: the L2 and LP
    // commands are tau itself, inside the 1e-3 limits.
    let tau = [1e-4, -2e-4, 3e-4];
    let eye3 = DMatrix::<f64>::identity(3, 3);
    let zero3 = DMatrix::<f64>::zeros(3, 3);
    assert!(check_l2_sizes(&eye3, &zero3, &[0.0; 3], &[1e-3; 3]).is_ok());
    let u_l2 = allocate_l2(tau, &eye3, &zero3, &[0.0; 3], &[1e-3; 3]);
    let (u_lp, u_mtq) = allocate_lp(
        tau,
        &eye3,
        &DMatrix::zeros(3, 0),
        [1e-5, 2e-5, 3e-5],
        &[1e-3; 3],
        &[],
    );
    for i in 0..3 {
        assert!((u_l2[i] - tau[i]).abs() < 1e-15);
        assert!((u_lp[i] - tau[i]).abs() < 1e-12);
    }
    assert!(u_mtq.is_empty());
}
