use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use super::orbital_solver::OrbitalSolverConfig;

/// Wrapper around an orbital propagator for split-mode simulation.
///
/// Create the solver from an orbital propagator; its dt is the step in seconds.
#[pyclass(name = "OrbitalSolver")]
pub struct PyOrbitalSolver {
    propagator: Py<PyAny>,
    config: OrbitalSolverConfig,
}

#[pymethods]
impl PyOrbitalSolver {
    #[new]
    fn new(py: Python<'_>, propagator: Py<PyAny>) -> PyResult<Self> {
        let dt: f64 = propagator.bind(py).getattr("dt")?.extract()?;
        let config = OrbitalSolverConfig::new(dt).map_err(PyValueError::new_err)?;
        Ok(Self { propagator, config })
    }

    #[getter]
    fn propagator(&self, py: Python<'_>) -> Py<PyAny> {
        self.propagator.clone_ref(py)
    }

    #[setter]
    fn set_propagator(&mut self, py: Python<'_>, value: Py<PyAny>) -> PyResult<()> {
        let dt: f64 = value.bind(py).getattr("dt")?.extract()?;
        self.config = OrbitalSolverConfig::new(dt).map_err(PyValueError::new_err)?;
        self.propagator = value;
        Ok(())
    }

    #[getter]
    fn dt(&self) -> f64 {
        self.config.dt
    }
}
