use super::*;
use pyo3::IntoPyObjectExt;
fn near(a: M, b: M) {
    assert!((a - b).norm() < 1e-10, "{a:?} != {b:?}");
}
#[test]
fn construction_rotation_inverse_and_composition() {
    Python::attach(|py| {
        let axis = vec![0., 0., 2.].into_py_any(py).unwrap();
        let a = DCM::from_axis_angle(py, axis.bind(py), std::f64::consts::FRAC_PI_2).unwrap();
        let rv = vec![0., 0., std::f64::consts::FRAC_PI_2]
            .into_py_any(py)
            .unwrap();
        let b = DCM::from_rotation_vector(py, rv.bind(py)).unwrap();
        near(a.m, b.m);
        near(DCM::identity().m, M::identity());
        assert!(a.norm() < 1e-12);
        assert!(a.orthogonality_error() < 1e-12);
        let x = vec![1., 0., 0.].into_py_any(py).unwrap();
        let y = a.rotate(py, x.bind(py)).unwrap();
        assert!((fixed::<3>(py, y.bind(py), "v").unwrap()[1] - 1.).abs() < 1e-12);
        let back = a.body_to_inertial(py, y.bind(py)).unwrap();
        assert!((fixed::<3>(py, back.bind(py), "v").unwrap()[0] - 1.).abs() < 1e-12);
        near(a.inverse().m * a.m, M::identity());
        near(a.conjugate().m, a.inverse().m);
        near(
            a.multiply(py, b.into_py_any(py).unwrap().bind(py))
                .unwrap()
                .m,
            a.m * a.m,
        );
        near(
            a.relative_to(py, DCM::identity().into_py_any(py).unwrap().bind(py))
                .unwrap()
                .m,
            a.m,
        );
        near(
            DCM::from_quaternion(
                py,
                a.to_quaternion(py)
                    .unwrap()
                    .into_py_any(py)
                    .unwrap()
                    .bind(py),
            )
            .unwrap()
            .m,
            a.m,
        );
    });
}
#[test]
fn normalization_and_validation() {
    Python::attach(|py| {
        let mut drift = M::identity();
        drift[(0, 0)] += 1e-4;
        drift[(1, 1)] -= 1e-4;
        let repaired = normalize_dcm(py, pymat(py, &drift).bind(py)).unwrap();
        let m = mat3(py, repaired.bind(py), "m").unwrap();
        assert!((m.transpose() * m - M::identity()).norm() < 1e-12);
        assert!((m.determinant() - 1.).abs() < 1e-12);
        let zero = M::zeros();
        assert!(normalize_dcm(py, pymat(py, &zero).bind(py)).is_err());
        let mut parallel = M::zeros();
        parallel.set_column(0, &nalgebra::Vector3::new(1., 0., 0.));
        parallel.set_column(1, &nalgebra::Vector3::new(2., 0., 0.));
        assert!(normalize_dcm(py, pymat(py, &parallel).bind(py)).is_err());
        let mut reflected = M::identity();
        reflected[(0, 0)] = -1.;
        assert!(DCM::new(py, Some(pymat(py, &reflected).bind(py))).is_err());
        let bad = vec![0., 0., 0.].into_py_any(py).unwrap();
        assert!(axis_angle_to_dcm(py, bad.bind(py), 1.).is_err());
    });
}
