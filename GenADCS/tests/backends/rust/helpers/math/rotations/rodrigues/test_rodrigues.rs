use super::*;
use pyo3::IntoPyObjectExt;
#[test]
fn kernel_roundtrip_antipodal_and_singularity() {
    Python::attach(|py| {
        for p in [[0., 0., 0.], [0.1, -0.2, 0.3], [1., 0., 0.]] {
            let arg = p.to_vec().into_py_any(py).unwrap();
            let q = rodrigues_to_quaternion(py, arg.bind(py)).unwrap();
            let out = quaternion_to_rodrigues(py, q.bind(py)).unwrap();
            let r = fixed::<3>(py, out.bind(py), "r").unwrap();
            for i in 0..3 {
                assert!((r[i] - p[i]).abs() < 1e-12);
            }
        }
        let half = vec![0., 1., 0., 0.].into_py_any(py).unwrap();
        assert!(quaternion_to_rodrigues(py, half.bind(py)).is_err());
        let q = vec![0.8, 0.6, 0., 0.].into_py_any(py).unwrap();
        let neg = vec![-0.8, -0.6, 0., 0.].into_py_any(py).unwrap();
        let a = quaternion_to_rodrigues(py, q.bind(py)).unwrap();
        let b = quaternion_to_rodrigues(py, neg.bind(py)).unwrap();
        assert_eq!(
            fixed::<3>(py, a.bind(py), "a").unwrap(),
            fixed::<3>(py, b.bind(py), "b").unwrap()
        );
    });
}
#[test]
fn class_constructors_rotation_and_validation() {
    Python::attach(|py| {
        let id = Rodrigues::identity();
        assert_eq!(id.p, [0.; 3]);
        let axis = vec![0., 0., 1.].into_py_any(py).unwrap();
        let p = Rodrigues::from_axis_angle(py, axis.bind(py), std::f64::consts::FRAC_PI_2).unwrap();
        let x = vec![1., 0., 0.].into_py_any(py).unwrap();
        let y = p.rotate(py, x.bind(py)).unwrap();
        assert!((fixed::<3>(py, y.bind(py), "y").unwrap()[1] - 1.).abs() < 1e-12);
        let back = p.body_to_inertial(py, y.bind(py)).unwrap();
        assert!((fixed::<3>(py, back.bind(py), "x").unwrap()[0] - 1.).abs() < 1e-12);
        let q = p.to_quaternion(py).unwrap();
        let from_q = Rodrigues::from_quaternion(py, q.into_py_any(py).unwrap().bind(py)).unwrap();
        assert!((from_q.p[2] - p.p[2]).abs() < 1e-12);
        let m = p.to_dcm(py).unwrap();
        let from_m = Rodrigues::from_dcm(py, m.bind(py)).unwrap();
        assert!((from_m.p[2] - p.p[2]).abs() < 1e-12);
        let reflection = vec![vec![1., 0., 0.], vec![0., 1., 0.], vec![0., 0., -1.]]
            .into_py_any(py)
            .unwrap();
        assert!(Rodrigues::from_dcm(py, reflection.bind(py)).is_err());
        let inverse = p.inverse(py).unwrap();
        let result = p
            .multiply(py, inverse.into_py_any(py).unwrap().bind(py))
            .unwrap();
        assert!(result.norm() < 1e-12);
        assert!(Rodrigues::from_axis_angle(py, axis.bind(py), std::f64::consts::PI).is_err());
        let bad = vec![f64::NAN, 0., 0.].into_py_any(py).unwrap();
        assert!(Rodrigues::new(py, Some(bad.bind(py))).is_err());
    });
}
#[test]
fn relative_rotation_is_target_after_inverse_reference() {
    // Quarter turns about i (reference) and j (target): j * inverse(i) = [1, -1, 1, 1] / 2.
    let relative = rodrigues_relative_native([0., 1., 0.], [1., 0., 0.]).unwrap();
    for (value, expected) in relative.iter().zip([-1., 1., 1.]) {
        assert!((value - expected).abs() < 1e-12);
    }
}
