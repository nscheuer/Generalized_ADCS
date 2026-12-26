use super::*;
use pyo3::IntoPyObjectExt;

#[test]
fn quaternion_rotation_is_orthogonal_and_invertible() {
    Python::attach(|py| {
        let q = vec![2.0_f64.sqrt() / 2.0, 0.0, 0.0, 2.0_f64.sqrt() / 2.0]
            .into_py_any(py)
            .unwrap();
        let m = inertial_to_body_matrix(py, q.bind(py)).unwrap();
        let m = matrix(py, m.bind(py), "rotation").unwrap();
        assert!((m * m.transpose() - M::identity()).norm() < 1e-14);
        let v = vec![1.0, 0.0, 0.0].into_py_any(py).unwrap();
        let result = inertial_to_body(py, v.bind(py), q.bind(py)).unwrap();
        let values: Vec<f64> = result
            .bind(py)
            .call_method0("tolist")
            .unwrap()
            .extract()
            .unwrap();
        assert!(values[0].abs() < 1e-14 && (values[1] - 1.0).abs() < 1e-14);
        let result = body_to_inertial(py, result.bind(py), q.bind(py)).unwrap();
        let values: Vec<f64> = result
            .bind(py)
            .call_method0("tolist")
            .unwrap()
            .extract()
            .unwrap();
        assert!((values[0] - 1.0).abs() < 1e-14);
    });
}

#[test]
fn covariance_transform_matches_formula_and_preserves_symmetry() {
    Python::attach(|py| {
        let q = vec![0.5, 0.5, 0.5, 0.5].into_py_any(py).unwrap();
        let m = inertial_to_body_matrix(py, q.bind(py)).unwrap();
        let covariance = vec![vec![4., 1., 0.], vec![1., 2., 0.], vec![0., 0., 3.]]
            .into_py_any(py)
            .unwrap();
        let actual = transform_covariance(py, covariance.bind(py), m.bind(py)).unwrap();
        let actual = matrix(py, actual.bind(py), "result").unwrap();
        let rotation = matrix(py, m.bind(py), "rotation").unwrap();
        let input = M::from_row_slice(&[4., 1., 0., 1., 2., 0., 0., 0., 3.]);
        assert!((actual - rotation * input * rotation.transpose()).norm() < 1e-14);
        assert!((actual - actual.transpose()).norm() < 1e-14);
    });
}

#[test]
fn invalid_shapes_and_nonfinite_values_are_rejected() {
    Python::attach(|py| {
        let vector = vec![1.0, 2.0].into_py_any(py).unwrap();
        let identity = vec![vec![1., 0., 0.], vec![0., 1., 0.], vec![0., 0., 1.]]
            .into_py_any(py)
            .unwrap();
        assert!(transform_vector(py, vector.bind(py), identity.bind(py)).is_err());
        let bad_matrix = vec![vec![1., 0.], vec![0., 1.]].into_py_any(py).unwrap();
        assert!(matrix(py, bad_matrix.bind(py), "matrix").is_err());
        let bad_q = vec![1.0, f64::NAN, 0.0, 0.0].into_py_any(py).unwrap();
        assert!(inertial_to_body_matrix(py, bad_q.bind(py)).is_err());
        let bad_shape_q = vec![1.0, 0.0, 0.0].into_py_any(py).unwrap();
        assert!(inertial_to_body_matrix(py, bad_shape_q.bind(py)).is_err());
        let bad_covariance = vec![vec![1., 0.], vec![0., 1.]].into_py_any(py).unwrap();
        assert!(transform_covariance(py, bad_covariance.bind(py), identity.bind(py)).is_err());
    });
}

#[test]
fn precession_and_nutation_direction_in_2026() {
    let jd_2026 = 2461041.5;
    let g2t = gcrf_teme(jd_2026);
    let t2g = tr(g2t);
    let pole_in_gcrf = mv(t2g, [0.0, 0.0, 1.0]);
    let equinox_in_gcrf = mv(t2g, [1.0, 0.0, 0.0]);
    assert!(pole_in_gcrf[0] > 0.002 && pole_in_gcrf[0] < 0.004);
    assert!(equinox_in_gcrf[1] < -0.004 && equinox_in_gcrf[1] > -0.007);
    assert!(equinox_in_gcrf[2] < -0.002 && equinox_in_gcrf[2] > -0.004);
    let g2e = gcrf_to_ecef_matrix_native(jd_2026, jd_2026, 0.0, 0.0);
    assert!((g2e * g2e.transpose() - M::identity()).norm() < 1e-14);
}
