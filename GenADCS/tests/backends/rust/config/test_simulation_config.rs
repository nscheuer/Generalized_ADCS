use super::*;
use pyo3::IntoPyObjectExt;
use pyo3::types::{PyList, PyModule, PyTuple};

fn dependencies(
    py: Python<'_>,
    wheel_count: usize,
    date: f64,
) -> (Py<PyAny>, Py<PyAny>, Py<PyAny>, Py<PyAny>, Py<PyAny>, Py<PyAny>) {
    let types = PyModule::import(py, "types").unwrap();
    let namespace = types.getattr("SimpleNamespace").unwrap();
    let wheels = PyList::empty(py);
    for _ in 0..wheel_count {
        wheels.append(py.None()).unwrap();
    }
    let adcs = namespace.call1(()).unwrap();
    adcs.setattr("reaction_wheels", wheels).unwrap();
    let satellite = namespace.call0().unwrap();
    satellite.setattr("adcs", adcs).unwrap();
    let environment = namespace.call0().unwrap();
    let record = PyList::new(py, ["state-record"]).unwrap();
    let state = namespace.call0().unwrap();
    let orbit = namespace.call0().unwrap();
    orbit.setattr("julian_date", date).unwrap();
    state.setattr("orbit", orbit).unwrap();
    state.setattr("record", record.clone()).unwrap();
    state.setattr("wheel_count", py.None()).unwrap();
    let scope = pyo3::types::PyDict::new(py);
    scope.set_item("state", state.clone()).unwrap();
    let callback = py
        .eval(
            std::ffi::CStr::from_bytes_with_nul(
                b"lambda count: (setattr(state, 'wheel_count', count), state.record)[1]\0",
            )
            .unwrap(),
            Some(&scope),
            Some(&scope),
        )
        .unwrap();
    state.setattr("to_record", callback).unwrap();
    let propagator = namespace.call0().unwrap();
    let solver = namespace.call0().unwrap();
    (
        satellite.into_py_any(py).unwrap(),
        environment.into_py_any(py).unwrap(),
        state.into_py_any(py).unwrap(),
        propagator.into_py_any(py).unwrap(),
        solver.into_py_any(py).unwrap(),
        record.into_py_any(py).unwrap(),
    )
}

fn construct(
    py: Python<'_>,
    values: &(Py<PyAny>, Py<PyAny>, Py<PyAny>, Py<PyAny>, Py<PyAny>, Py<PyAny>),
    backend: &str,
) -> PyResult<SimulationConfig> {
    SimulationConfig::new(
        py,
        values.0.clone_ref(py),
        values.1.clone_ref(py),
        values.2.clone_ref(py),
        values.3.clone_ref(py),
        values.4.clone_ref(py),
        backend,
    )
}

#[test]
fn defaults_preserve_dependencies_and_build_record_with_wheel_count() {
    Python::attach(|py| {
        let values = dependencies(py, 2, 2460000.25);
        let config = construct(py, &values, "Python").unwrap();
        assert_eq!(config.backend(), "Python");
        assert!(config.satellite(py).bind(py).is(values.0.bind(py)));
        assert!(config.environment(py).bind(py).is(values.1.bind(py)));
        assert!(config.state(py).bind(py).is(values.2.bind(py)));
        assert!(config.propagator(py).bind(py).is(values.3.bind(py)));
        assert!(config.solver(py).bind(py).is(values.4.bind(py)));
        assert!(config.state_record(py).bind(py).is(values.5.bind(py)));
        assert_eq!(config.julian_date(), 2460000.25);
        assert_eq!(
            values
                .2
                .bind(py)
                .getattr("wheel_count")
                .unwrap()
                .extract::<usize>()
                .unwrap(),
            2
        );
    });
}

#[test]
fn all_supported_backends_are_accepted_and_invalid_backend_rejected_before_state_use() {
    Python::attach(|py| {
        for backend in ["Python", "C", "Rust"] {
            let values = dependencies(py, 0, 2451545.0);
            assert_eq!(construct(py, &values, backend).unwrap().backend(), backend);
        }
        for backend in ["", "python", "CUDA", "JAX"] {
            let values = dependencies(py, 0, 2451545.0);
            let error = match construct(py, &values, backend) {
                Ok(_) => panic!("unsupported backend unexpectedly accepted"),
                Err(error) => error,
            };
            assert!(error.is_instance_of::<PyValueError>(py));
            assert!(values
                .2
                .bind(py)
                .getattr("wheel_count")
                .unwrap()
                .is_none());
        }
    });
}

#[test]
fn derived_snapshots_are_getter_only_and_julian_date_is_copied() {
    Python::attach(|py| {
        let values = dependencies(py, 0, 2451545.0);
        let config = construct(py, &values, "Rust").unwrap();
        assert_eq!(
            config
                .state_record(py)
                .bind(py).cast::<PyList>()
                .unwrap()
                .len(),
            1
        );
        values
            .2
            .bind(py)
            .setattr("orbit", PyTuple::new(py, [2460000.0]).unwrap())
            .unwrap();
        assert_eq!(config.julian_date(), 2451545.0);

        let py_config = Py::new(py, config).unwrap();
        assert!(py_config
            .bind(py)
            .setattr("state_record", PyList::empty(py))
            .is_err());
        assert!(py_config
            .bind(py)
            .setattr("julian_date", 2452000.0)
            .is_err());
    });
}

#[test]
fn zero_and_many_wheels_are_passed_as_exact_counts() {
    Python::attach(|py| {
        for count in [0, 1, 4] {
            let values = dependencies(py, count, 2451545.0);
            construct(py, &values, "Python").unwrap();
            assert_eq!(
                values
                    .2
                    .bind(py)
                    .getattr("wheel_count")
                    .unwrap()
                    .extract::<usize>()
                    .unwrap(),
                count
            );
        }
    });
}

#[test]
fn dependency_errors_are_propagated_without_constructing_a_partial_config() {
    Python::attach(|py| {
        let values = dependencies(py, 2, 2451545.0);
        // A state lacking the method required to make its record should surface
        // Python's original AttributeError through the Rust binding layer.
        values.2.bind(py).delattr("to_record").unwrap();
        let error = match construct(py, &values, "Python") {
            Err(error) => error,
            Ok(_) => panic!("construction should fail when to_record is missing"),
        };
        assert!(error.is_instance_of::<pyo3::exceptions::PyAttributeError>(py));
    });
}

#[test]
fn dependency_properties_are_mutable_and_snapshot_fields_remain_fixed() {
    Python::attach(|py| {
        let values = dependencies(py, 1, 2451545.0);
        let mut config = construct(py, &values, "Rust").unwrap();
        config.set_satellite("new-satellite".into_py_any(py).unwrap());
        config.set_environment("new-environment".into_py_any(py).unwrap());
        config.set_state("new-state".into_py_any(py).unwrap());
        config.set_propagator("new-propagator".into_py_any(py).unwrap());
        config.set_solver("new-solver".into_py_any(py).unwrap());
        config.set_backend("C").unwrap();
        assert_eq!(
            config.satellite(py).bind(py).extract::<String>().unwrap(),
            "new-satellite"
        );
        assert_eq!(
            config
                .environment(py)
                .bind(py)
                .extract::<String>()
                .unwrap(),
            "new-environment"
        );
        assert_eq!(
            config.state(py).bind(py).extract::<String>().unwrap(),
            "new-state"
        );
        assert_eq!(
            config
                .propagator(py)
                .bind(py)
                .extract::<String>()
                .unwrap(),
            "new-propagator"
        );
        assert_eq!(
            config.solver(py).bind(py).extract::<String>().unwrap(),
            "new-solver"
        );
        assert_eq!(config.backend(), "C");
        assert!(config.state_record(py).bind(py).is(values.5.bind(py)));
        assert_eq!(config.julian_date(), 2451545.0);
    });
}
