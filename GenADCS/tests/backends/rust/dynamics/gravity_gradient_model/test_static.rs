use super::*;
use pyo3::IntoPyObjectExt;
use pyo3::types::PyList;
#[test]
fn gravity_gradient_torque_and_bad_inputs() {
    pyo3::Python::initialize();
    Python::attach(|py| {
        let p = vec![7e6, 7e6, 0.].into_py_any(py).unwrap();
        let q = vec![1., 0., 0., 0.].into_py_any(py).unwrap();
        let i = PyList::new(py, [vec![2., 0., 0.], vec![0., 3., 0.], vec![0., 0., 4.]]).unwrap();
        let t =
            static_gravity_gradient_torque(py, p.bind(py), q.bind(py), i.as_ref(), 3.986e14)
                .unwrap();
        let a: Vec<f64> = t
            .bind(py)
            .call_method0("tolist")
            .unwrap()
            .extract()
            .unwrap();
        assert!(a.iter().any(|v| v.abs() > 0.));
        let zero = vec![0., 0., 0.].into_py_any(py).unwrap();
        assert!(
            static_gravity_gradient_torque(py, zero.bind(py), q.bind(py), i.as_ref(), 1.)
                .is_err()
        );
        let bad = vec![1., 2.].into_py_any(py).unwrap();
        assert!(
            static_gravity_gradient_torque(py, p.bind(py), q.bind(py), bad.bind(py), 1.)
                .is_err()
        );
    });
}
