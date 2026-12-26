use super::*;
use pyo3::types::PyList;
use pyo3::IntoPyObjectExt;
#[test]
fn srp_force_torque_illumination_and_collision() {
    pyo3::Python::initialize();
    Python::attach(|py| {
        let p = vec![0., 0., 0.].into_py_any(py).unwrap();
        let sun = vec![149597870700., 0., 0.].into_py_any(py).unwrap();
        let q = vec![1., 0., 0., 0.].into_py_any(py).unwrap();
        let n = PyList::new(py, [vec![1., 0., 0.]]).unwrap();
        let a = vec![2.].into_py_any(py).unwrap();
        let o = PyList::new(py, [vec![0., 0., 1.]]).unwrap();
        let f = projected_area_srp_force(
            py,
            p.bind(py),
            sun.bind(py),
            q.bind(py),
            n.as_ref(),
            a.bind(py),
            o.as_ref(),
            1.,
        )
        .unwrap();
        let full: Vec<f64> = f
            .bind(py)
            .call_method0("tolist")
            .unwrap()
            .extract()
            .unwrap();
        assert!(full.iter().any(|v| v.abs() > 0.));
        let half = projected_area_srp_force(
            py,
            p.bind(py),
            sun.bind(py),
            q.bind(py),
            n.as_ref(),
            a.bind(py),
            o.as_ref(),
            0.5,
        )
        .unwrap();
        let h: Vec<f64> = half
            .bind(py)
            .call_method0("tolist")
            .unwrap()
            .extract()
            .unwrap();
        assert!((h[0] - 0.5 * full[0]).abs() < 1e-14);
        let arms = PyList::new(py, [vec![0., 1., 0.]]).unwrap();
        assert!(projected_area_srp_torque(
            py,
            p.bind(py),
            sun.bind(py),
            q.bind(py),
            n.as_ref(),
            arms.as_ref(),
            a.bind(py),
            o.as_ref(),
            1.
        )
        .is_ok());
        assert!(projected_area_srp_force(
            py,
            p.bind(py),
            p.bind(py),
            q.bind(py),
            n.as_ref(),
            a.bind(py),
            o.as_ref(),
            1.
        )
        .is_err());
    });
}
