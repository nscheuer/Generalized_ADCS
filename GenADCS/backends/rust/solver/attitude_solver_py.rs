use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use super::attitude_solver::AttitudeSolverConfig;

/// Wrapper around an attitude propagator for split-mode simulation.
///
/// Create the solver from an attitude propagator; its dt is the step in seconds.
#[pyclass(name = "AttitudeSolver")]
pub struct PyAttitudeSolver {
    propagator: Py<PyAny>,
    config: AttitudeSolverConfig,
}

#[pymethods]
impl PyAttitudeSolver {
    #[new]
    fn new(py: Python<'_>, propagator: Py<PyAny>) -> PyResult<Self> {
        let dt = propagator.bind(py).getattr("dt")?.extract()?;
        let config = AttitudeSolverConfig::new(dt).map_err(PyValueError::new_err)?;
        Ok(Self { propagator, config })
    }

    #[getter]
    fn propagator(&self, py: Python<'_>) -> Py<PyAny> {
        self.propagator.clone_ref(py)
    }

    #[setter]
    fn set_propagator(&mut self, py: Python<'_>, value: Py<PyAny>) -> PyResult<()> {
        let dt = value.bind(py).getattr("dt")?.extract()?;
        self.config = AttitudeSolverConfig::new(dt).map_err(PyValueError::new_err)?;
        self.propagator = value;
        Ok(())
    }

    #[getter]
    fn dt(&self) -> f64 {
        self.config.dt
    }
}
