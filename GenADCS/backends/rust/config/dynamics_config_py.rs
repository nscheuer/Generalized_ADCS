use pyo3::IntoPyObjectExt;

use crate::dynamics_config::DynamicsConfigCore;

/// Force and torque model instances configured for a simulation.
///
/// Create the configuration from a list of force models and a list of torque models, both empty by
/// default.
#[pyclass]
pub struct DynamicsConfig {
    pub inner: DynamicsConfigCore,
    pub forces: Vec<Py<PyAny>>,
    pub torques: Vec<Py<PyAny>>,
}

fn model_kinds(py: Python<'_>, models: &[Py<PyAny>]) -> PyResult<Vec<String>> {
    models
        .iter()
        .map(|model| {
            model
                .bind(py)
                .getattr("__class__")?
                .getattr("__name__")?
                .extract()
        })
        .collect()
}

#[pymethods]
impl DynamicsConfig {
    #[new]
    #[pyo3(signature = (forces=None, torques=None))]
    fn new(
        py: Python<'_>,
        forces: Option<Vec<Py<PyAny>>>,
        torques: Option<Vec<Py<PyAny>>>,
    ) -> Self {
        let forces = forces.unwrap_or_default();
        let torques = torques.unwrap_or_default();
        let force_model_kinds = model_kinds(py, &forces).unwrap_or_default();
        let torque_model_kinds = model_kinds(py, &torques).unwrap_or_default();
        let inner = DynamicsConfigCore::new(force_model_kinds, torque_model_kinds);
        Self {
            inner,
            forces,
            torques,
        }
    }

    /// Force models as a read-only tuple; assign a new sequence to change them.
    #[getter]
    fn forces(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        // A tuple, so an in-place append raises instead of changing a copy.
        pyo3::types::PyTuple::new(py, &self.forces)?.into_py_any(py)
    }

    #[setter]
    fn set_forces(&mut self, py: Python<'_>, forces: Vec<Py<PyAny>>) {
        self.inner.force_model_kinds = model_kinds(py, &forces).unwrap_or_default();
        self.forces = forces;
    }

    /// Torque models as a read-only tuple; assign a new sequence to change them.
    #[getter]
    fn torques(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        pyo3::types::PyTuple::new(py, &self.torques)?.into_py_any(py)
    }

    #[setter]
    fn set_torques(&mut self, py: Python<'_>, torques: Vec<Py<PyAny>>) {
        self.inner.torque_model_kinds = model_kinds(py, &torques).unwrap_or_default();
        self.torques = torques;
    }
}
