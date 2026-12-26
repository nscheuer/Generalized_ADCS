use super::*;
use pyo3::IntoPyObjectExt;
#[test]
fn canonicalization_shadow_and_kernel_roundtrip() {
    Python::attach(|py| {
        let raw = vec![2., 0., 0.].into_py_any(py).unwrap();
        let p = MRP::new(py, Some(raw.bind(py))).unwrap();
        assert!((p.p[0] + 0.5).abs() < 1e-12);
        assert!(p.norm() <= 1.);
        let original = vec![0.2, 0.3, 0.4].into_py_any(py).unwrap();
        let shadow = mrp_shadow_set(py, original.bind(py)).unwrap();
        let restored = mrp_shadow_set(py, shadow.bind(py)).unwrap();
        let r = fixed::<3>(py, restored.bind(py), "p").unwrap();
        for i in 0..3 {
            assert!((r[i] - [0.2, 0.3, 0.4][i]).abs() < 1e-12);
        }
        let q = mrp_to_quaternion(py, original.bind(py)).unwrap();
        let back = quaternion_to_mrp(py, q.bind(py)).unwrap();
        let b = fixed::<3>(py, back.bind(py), "p").unwrap();
        for i in 0..3 {
            assert!((b[i] - [0.2, 0.3, 0.4][i]).abs() < 1e-12);
        }
        let zero = vec![0., 0., 0.].into_py_any(py).unwrap();
        assert!(mrp_shadow_set(py, zero.bind(py)).is_err());
        assert!(MRP::identity().switch_shadow_set().is_err());
    });
}
#[test]
fn class_constructors_rotation_and_group_operations() {
    Python::attach(|py| {
        let axis = vec![0., 0., 1.].into_py_any(py).unwrap();
        let p = MRP::from_axis_angle(py, axis.bind(py), std::f64::consts::FRAC_PI_2).unwrap();
        let x = vec![1., 0., 0.].into_py_any(py).unwrap();
        let y = p.rotate(py, x.bind(py)).unwrap();
        assert!((fixed::<3>(py, y.bind(py), "y").unwrap()[1] - 1.).abs() < 1e-12);
        let back = p.body_to_inertial(py, y.bind(py)).unwrap();
        assert!((fixed::<3>(py, back.bind(py), "x").unwrap()[0] - 1.).abs() < 1e-12);
        let q = p.to_quaternion(py).unwrap();
        let m = p.to_dcm(py).unwrap();
        let pq = MRP::from_quaternion(py, q.into_py_any(py).unwrap().bind(py)).unwrap();
        assert!((pq.p[2] - p.p[2]).abs() < 1e-12);
        let pd = MRP::from_dcm(py, m.bind(py)).unwrap();
        assert!((pd.p[2] - p.p[2]).abs() < 1e-12);
        let inverse = p.inverse(py).unwrap();
        let product = p
            .multiply(py, inverse.into_py_any(py).unwrap().bind(py))
            .unwrap();
        assert!(product.norm() < 1e-12);
        let shadow = p.switch_shadow_set().unwrap();
        let shadow_m = shadow.to_dcm(py).unwrap();
        let shadow_m = mat3(py, shadow_m.bind(py), "shadow").unwrap();
        assert!((shadow_m - mat3(py, m.bind(py), "m").unwrap()).norm() < 1e-12);
        // The shadow set has a norm above one; normalized() returns the primary set.
        assert!(shadow.norm() > 1.);
        assert!((shadow.normalized().p[2] - p.p[2]).abs() < 1e-12);
        let reflection = vec![vec![1., 0., 0.], vec![0., 1., 0.], vec![0., 0., -1.]]
            .into_py_any(py)
            .unwrap();
        assert!(MRP::from_dcm(py, reflection.bind(py)).is_err());
    });
}
#[test]
fn relative_rotation_is_target_after_inverse_reference() {
    // Quarter turns about i (reference) and j (target): j * inverse(i) = [1, -1, 1, 1] / 2.
    let quarter = std::f64::consts::SQRT_2 - 1.;
    let relative = mrp_relative_native([0., quarter, 0.], [quarter, 0., 0.]).unwrap();
    for (value, expected) in relative.iter().zip([-1. / 3., 1. / 3., 1. / 3.]) {
        assert!((value - expected).abs() < 1e-12);
    }
}
