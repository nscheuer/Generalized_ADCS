use super::*;
use pyo3::types::{PyList, PyTuple};
use pyo3::IntoPyObjectExt;

#[test]
fn defaults_are_empty_and_independent() {
    Python::attach(|py| {
        let mut first = DynamicsConfig::new(py, None, None);
        let second = DynamicsConfig::new(py, None, None);
        assert!(first
            .forces(py)
            .unwrap()
            .bind(py)
            .cast::<PyTuple>()
            .unwrap()
            .is_empty());
        assert!(first
            .torques(py)
            .unwrap()
            .bind(py)
            .cast::<PyTuple>()
            .unwrap()
            .is_empty());
        first.forces.push("drag".into_py_any(py).unwrap());
        first.torques.push("magnetic".into_py_any(py).unwrap());
        assert!(second
            .forces(py)
            .unwrap()
            .bind(py)
            .cast::<PyTuple>()
            .unwrap()
            .is_empty());
        assert!(second
            .torques(py)
            .unwrap()
            .bind(py)
            .cast::<PyTuple>()
            .unwrap()
            .is_empty());
    });
}

#[test]
fn constructor_and_property_setters_preserve_elements() {
    Python::attach(|py| {
        let force = PyList::new(py, ["force-object"]).unwrap();
        let torque = PyList::new(py, ["torque-object"]).unwrap();
        let config = DynamicsConfig::new(
            py,
            Some(vec![force.clone().into_py_any(py).unwrap()]),
            Some(vec![torque.clone().into_py_any(py).unwrap()]),
        );
        let forces = config.forces(py).unwrap();
        let torques = config.torques(py).unwrap();
        assert!(forces
            .bind(py)
            .cast::<PyTuple>()
            .unwrap()
            .get_item(0)
            .unwrap()
            .is(&force));
        assert!(torques
            .bind(py)
            .cast::<PyTuple>()
            .unwrap()
            .get_item(0)
            .unwrap()
            .is(&torque));

        force.append("changed").unwrap();
        assert_eq!(force.len(), 2);

        let replacement = PyList::new(py, ["replacement"]).unwrap();
        let mut config = config;
        config.set_forces(py, vec![replacement.clone().into_py_any(py).unwrap()]);
        let exposed = config.forces(py).unwrap();
        assert!(exposed
            .bind(py)
            .cast::<PyTuple>()
            .unwrap()
            .get_item(0)
            .unwrap()
            .is(replacement));
    });
}

#[test]
fn getters_return_read_only_tuples_of_the_same_python_items() {
    Python::attach(|py| {
        let item = PyList::empty(py);
        let config =
            DynamicsConfig::new(py, Some(vec![item.clone().into_py_any(py).unwrap()]), None);
        let first = config.forces(py).unwrap();
        let tuple = first.bind(py).cast::<PyTuple>().unwrap();
        assert!(tuple.get_item(0).unwrap().is(item));
        // A tuple has no append, so an in-place edit raises instead of being lost.
        assert!(first.bind(py).getattr("append").is_err());
        assert_eq!(config.forces.len(), 1);
    });
}

#[test]
fn missing_collections_default_independently_and_supplied_collections_are_copied() {
    Python::attach(|py| {
        let mut first = DynamicsConfig::new(py, None, None);
        let second = DynamicsConfig::new(py, None, None);
        first.forces.push("drag".into_py_any(py).unwrap());
        first.torques.push("magnetic".into_py_any(py).unwrap());
        assert!(second.forces.is_empty());
        assert!(second.torques.is_empty());

        let source = PyList::new(py, ["gravity", "srp"]).unwrap();
        let config = DynamicsConfig::new(
            py,
            Some(
                source
                    .iter()
                    .map(|item| item.into_py_any(py).unwrap())
                    .collect(),
            ),
            None,
        );
        source.append("later").unwrap();
        let exposed = config.forces(py).unwrap();
        let exposed = exposed.bind(py).cast::<PyTuple>().unwrap();
        assert_eq!(exposed.len(), 2);
        assert_eq!(
            exposed.get_item(0).unwrap().extract::<String>().unwrap(),
            "gravity"
        );
    });
}

#[test]
fn setters_replace_collections_without_changing_the_other_collection() {
    Python::attach(|py| {
        let mut config = DynamicsConfig::new(
            py,
            Some(vec!["initial-force".into_py_any(py).unwrap()]),
            Some(vec!["initial-torque".into_py_any(py).unwrap()]),
        );
        config.set_forces(py, vec!["replacement-force".into_py_any(py).unwrap()]);
        let forces = config.forces(py).unwrap();
        let torques = config.torques(py).unwrap();
        assert_eq!(
            forces
                .bind(py)
                .cast::<PyTuple>()
                .unwrap()
                .get_item(0)
                .unwrap()
                .extract::<String>()
                .unwrap(),
            "replacement-force"
        );
        assert_eq!(
            torques
                .bind(py)
                .cast::<PyTuple>()
                .unwrap()
                .get_item(0)
                .unwrap()
                .extract::<String>()
                .unwrap(),
            "initial-torque"
        );

        config.set_torques(py, Vec::new());
        assert!(config
            .torques(py)
            .unwrap()
            .bind(py)
            .cast::<PyTuple>()
            .unwrap()
            .is_empty());
    });
}
