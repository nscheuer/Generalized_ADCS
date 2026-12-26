use super::*;
use pyo3::types::PyList;
use pyo3::IntoPyObjectExt;
fn vec(py: Python<'_>, x: &[f64]) -> Py<PyAny> {
    x.to_vec().into_py_any(py).unwrap()
}
#[test]
fn drag_force_torque_scaling_and_invalid_panel_counts() {
    pyo3::Python::initialize();
    Python::attach(|py| {
        let q = vec(py, &[1., 0., 0., 0.]);
        let v = vec(py, &[0., 0., 7500.]);
        let n = PyList::new(py, [vec(py, &[0., 0., 1.])]).unwrap();
        let a = vec(py, &[2.]);
        let cd = vec(py, &[2.2]);
        let f = projected_area_drag_force(
            py,
            v.bind(py),
            q.bind(py),
            1e-11,
            n.as_ref(),
            a.bind(py),
            cd.bind(py),
        )
        .unwrap();
        let actual: Vec<f64> = f
            .bind(py)
            .call_method0("tolist")
            .unwrap()
            .extract()
            .unwrap();
        assert!(actual[2] < 0.);
        let twice = projected_area_drag_force(
            py,
            v.bind(py),
            q.bind(py),
            2e-11,
            n.as_ref(),
            a.bind(py),
            cd.bind(py),
        )
        .unwrap();
        let scaled: Vec<f64> = twice
            .bind(py)
            .call_method0("tolist")
            .unwrap()
            .extract()
            .unwrap();
        assert!((scaled[2] - 2. * actual[2]).abs() < 1e-14);
        let zero = projected_area_drag_force(
            py,
            v.bind(py),
            q.bind(py),
            0.,
            n.as_ref(),
            a.bind(py),
            cd.bind(py),
        )
        .unwrap();
        let no_force: Vec<f64> = zero
            .bind(py)
            .call_method0("tolist")
            .unwrap()
            .extract()
            .unwrap();
        assert!(no_force.iter().all(|x| *x == 0.));
        let t = projected_area_drag_torque(
            py,
            v.bind(py),
            q.bind(py),
            1.,
            n.as_ref(),
            PyList::new(py, [vec(py, &[1., 0., 0.])]).unwrap().as_ref(),
            a.bind(py),
            cd.bind(py),
        )
        .unwrap();
        assert!(t
            .bind(py)
            .call_method0("tolist")
            .unwrap()
            .extract::<Vec<f64>>()
            .unwrap()
            .iter()
            .all(|x| x.is_finite()));
        assert!(projected_area_drag_force(
            py,
            v.bind(py),
            q.bind(py),
            1.,
            PyList::empty(py).as_ref(),
            a.bind(py),
            cd.bind(py)
        )
        .is_err());
    });
}
