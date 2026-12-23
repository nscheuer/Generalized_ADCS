use super::*;
use pyo3::IntoPyObjectExt;
#[test]
fn residual_dipole_cross_product_and_malformed_inputs() {
    pyo3::Python::initialize();
    Python::attach(|py| {
        let m = vec![1., 0., 0.].into_py_any(py).unwrap();
        let b = vec![0., 0., 2e-5].into_py_any(py).unwrap();
        let q = vec![1., 0., 0., 0.].into_py_any(py).unwrap();
        let t =
            static_residual_dipole_torque(py, m.bind(py), b.bind(py), q.bind(py)).unwrap();
        let a: Vec<f64> = t
            .bind(py)
            .call_method0("tolist")
            .unwrap()
            .extract()
            .unwrap();
        assert!((a[1] + 2e-5).abs() < 1e-14);
        let bad = vec![1., 2.].into_py_any(py).unwrap();
        assert!(
            static_residual_dipole_torque(py, bad.bind(py), b.bind(py), q.bind(py)).is_err()
        );
    });
}
