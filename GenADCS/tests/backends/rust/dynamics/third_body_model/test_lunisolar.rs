use super::*;
use pyo3::IntoPyObjectExt;
#[test]
fn lunisolar_acceleration_is_plausible_and_rejects_collisions() {
    pyo3::Python::initialize();
    Python::attach(|py| {
        let p = vec![7e6, 0., 0.].into_py_any(py).unwrap();
        let s = vec![1.5e11, 0., 0.].into_py_any(py).unwrap();
        let m = vec![0., 3.8e8, 0.].into_py_any(py).unwrap();
        let out = lunisolar_acceleration(
            py,
            p.bind(py),
            s.bind(py),
            m.bind(py),
            1.3271244e20,
            4.902800076e12,
        )
        .unwrap();
        let a: Vec<f64> = out
            .bind(py)
            .call_method0("tolist")
            .unwrap()
            .extract()
            .unwrap();
        let norm = a.iter().map(|x| x * x).sum::<f64>().sqrt();
        assert!(norm > 1e-8 && norm < 1e-5);
        let z = vec![0., 0., 0.].into_py_any(py).unwrap();
        assert!(
            lunisolar_acceleration(py, z.bind(py), z.bind(py), m.bind(py), 1., 1.).is_err()
        );
        assert!(
            lunisolar_acceleration(py, z.bind(py), s.bind(py), z.bind(py), 1., 1.).is_err()
        );
    });
}
