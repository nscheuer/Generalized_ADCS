use nalgebra::{DMatrix, Quaternion, UnitQuaternion, Vector3};

use crate::controllers::{prepare_controllers, sync_actuator_enable, ControllerRuntime};

fn runtime(axes: &[[f64; 3]]) -> ControllerRuntime {
    let limits = vec![1.0; axes.len()];
    prepare_controllers(
        &[],
        &[],
        axes.to_vec(),
        limits.clone(),
        None,
        Some(axes.to_vec()),
        Some(limits),
        None,
        None,
    )
    .unwrap()
}

fn check_geometry(rt: &ControllerRuntime, null_dim: usize) {
    let n = rt.wheel_axes.len();
    let a = DMatrix::from_fn(3, n, |i, j| rt.wheel_axes[j][i]);
    let p = &rt.a_pinv;
    assert!(p.iter().all(|x| x.is_finite()));
    let proj = &rt.null_proj;
    let basis = rt.null_basis.columns(0, rt.null_dim);
    assert_eq!(rt.null_dim, null_dim);
    assert!((&a * p * &a - &a).amax() < 2e-13 * a.amax().max(1.0));
    assert!((p * &a * p - p).amax() < 2e-13 * p.amax().max(1.0));
    assert!((&a * proj).amax() < 2e-13 * a.amax().max(1.0));
    assert!((proj - proj.transpose()).amax() < 2e-13);
    assert!((proj * proj - proj).amax() < 2e-13);
    assert!((basis * basis.transpose() - proj).amax() < 2e-13);
}

#[test]
fn rotated_pyramid_recovers_the_minimum_norm_solution() {
    // The two horizontal singular values are equal. Rotating the frame must
    // rotate the body vectors, leaving the actuator commands unchanged.
    let q = UnitQuaternion::new_normalize(Quaternion::new(10.0, 1.0, 1.0, 8.0));
    let (r, h) = (12.0 / 13.0, 5.0 / 13.0);
    let base = [[r, 0.0, h], [0.0, r, h], [-r, 0.0, h], [0.0, -r, h]];
    let axes = base.map(|v| (q * Vector3::from(v)).into());
    // In the unrotated frame A A^T = diag(2 r², 2 r², 4 h²).
    let expected = DMatrix::from_fn(4, 3, |i, j| {
        let [x, y, z] = base[i];
        (q * Vector3::new(x / (2.0 * r * r), y / (2.0 * r * r), z / (4.0 * h * h)))[j]
    });
    let mut rt = runtime(&axes);
    for refresh in [false, true] {
        if refresh {
            // Disable one direction, then restore the symmetric array.
            let mask = [true, false, true, true];
            sync_actuator_enable(
                &mask,
                &mask,
                &[1.0; 4],
                &[1.0; 4],
                &mut rt,
                &mut [0.0; 4],
                &mut [0.0; 4],
            );
            assert_eq!(rt.null_dim, 0);
            assert_eq!(rt.a_pinv.row(1).norm(), 0.0);
            assert_eq!(rt.mtq_pinv.row(1).norm(), 0.0);
            let a = DMatrix::from_fn(3, 4, |i, j| axes[j][i]);
            let eye = DMatrix::identity(3, 3);
            assert!((&a * &rt.a_pinv - &eye).amax() < 1e-13);
            assert!((&a * &rt.mtq_pinv - &eye).amax() < 1e-13);
            sync_actuator_enable(
                &[true; 4],
                &[true; 4],
                &[1.0; 4],
                &[1.0; 4],
                &mut rt,
                &mut [0.0; 4],
                &mut [0.0; 4],
            );
        }
        assert!((&rt.a_pinv - &expected).amax() < 1e-13);
        assert!((&rt.mtq_pinv - &expected).amax() < 1e-13);
        check_geometry(&rt, 1);
    }
}

#[test]
fn rectangular_and_rank_deficient_sets_remain_projectors() {
    let x = [1.0, 0.0, 0.0];
    let y = [0.0, 1.0, 0.0];
    let z = [0.0, 0.0, 1.0];
    for (axes, null_dim) in [
        (vec![x], 0),
        (vec![x, y], 0),
        (vec![x, x], 1),
        (vec![x, y, x, y], 2),
        (vec![x, x, y, y, z, z], 3),
        (vec![x, [1.0, 1e-10, 0.0], z], 0),
    ] {
        let rt = runtime(&axes);
        check_geometry(&rt, null_dim);
        if axes[1..].contains(&x) {
            assert!((rt.a_pinv[(0, 0)] - 0.5).abs() < 1e-14);
        }
    }
}

#[test]
fn multiple_free_axes_preserve_torque_under_peak_minimization() {
    use crate::controllers::allocate_linfinity;
    let axes: Vec<_> = (0..5)
        .map(|i| {
            let phi = std::f64::consts::TAU * f64::from(i) / 5.0;
            [0.8 * phi.cos(), 0.8 * phi.sin(), 0.6]
        })
        .collect();
    let a = DMatrix::from_fn(3, 5, |i, j| axes[j][i]);
    let tau = [0.3, 0.0, 0.045];
    let rt = runtime(&axes);
    check_geometry(&rt, 2);
    let command = allocate_linfinity(
        tau,
        &rt.a_pinv,
        &rt.null_basis.columns(0, rt.null_dim),
        &rt.null_proj,
        &[],
        &[1.0; 5],
    );
    // Symmetry permits tied wheel choices. Check their physical result and
    // compare the peak to the initial minimum-norm allocation's peak.
    let u = nalgebra::DVector::from_vec(command);
    let expected = Vector3::from(tau);
    assert!((&a * &u - expected).amax() < 1e-13);
    assert!(u.amax() <= (&rt.a_pinv * expected).amax() + 1e-13);
}

#[test]
fn relative_inverse_and_absolute_basis_cutoffs_remain_distinct() {
    let x = [1.0, 0.0, 0.0];
    let y = [0.0, 1.0, 0.0];
    let weak = [1.0, 0.0, 1e-13];
    // The weak direction is above the inverse cutoff but below 1e-12.
    let rt = runtime(&[x, y, weak]);
    assert_eq!(rt.null_dim, 1);
    assert!(rt.null_proj.amax() < 1e-13);
    assert!((rt.a_pinv[(2, 2)] * 1e-13 - 1.0).abs() < 1e-13);
}
