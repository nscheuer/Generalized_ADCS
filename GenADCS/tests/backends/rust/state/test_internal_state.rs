use super::*;
use pyo3::IntoPyObjectExt;

#[test]
fn default_and_owned_momentum() {
    Python::attach(|py| {
        assert!(InternalState::new(py, None)
            .unwrap()
            .wheel_momentum
            .is_empty());
        let source = vec![1.0, -2.0].into_py_any(py).unwrap();
        let state = InternalState::new(py, Some(source.bind(py))).unwrap();
        assert_eq!(state.wheel_momentum, vec![1.0, -2.0]);
        source.bind(py).set_item(0, 99.0).unwrap();
        assert_eq!(state.wheel_momentum[0], 1.0);
    });
}

#[test]
fn rejects_nonfinite_and_nonvector_values() {
    Python::attach(|py| {
        for value in [vec![f64::NAN], vec![f64::INFINITY]] {
            let value = value.into_py_any(py).unwrap();
            assert!(InternalState::new(py, Some(value.bind(py))).is_err());
        }
        let scalar: Py<PyAny> = 1.0.into_py_any(py).unwrap();
        assert!(InternalState::new(py, Some(scalar.bind(py))).is_err());
    });
}

#[test]
fn getter_is_read_only_and_setter_validates() {
    Python::attach(|py| {
        let source = vec![1.0].into_py_any(py).unwrap();
        let mut state = InternalState::new(py, Some(source.bind(py))).unwrap();
        let error = state
            .wheel_momentum(py)
            .unwrap()
            .bind(py)
            .set_item(0, 9.0)
            .unwrap_err();
        assert!(error.is_instance_of::<pyo3::exceptions::PyValueError>(py));
        assert_eq!(state.wheel_momentum[0], 1.0);
        let bad = vec![f64::INFINITY].into_py_any(py).unwrap();
        assert!(state.set_wheel_momentum(py, bad.bind(py)).is_err());
        assert_eq!(state.wheel_momentum[0], 1.0);
        let replacement = vec![9.0].into_py_any(py).unwrap();
        state
            .set_wheel_momentum(py, replacement.bind(py))
            .unwrap();
        assert_eq!(state.wheel_momentum, vec![9.0]);
    });
}
