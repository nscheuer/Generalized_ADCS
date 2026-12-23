use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::IntoPyObjectExt;

use super::coupled_solver::CoupledSolverConfig;

/// Wrapper around a coupled orbit-attitude propagator.
///
/// Create the solver from a coupled propagator and tf, the final simulation time in elapsed
/// seconds. progress turns the progress display on and progress_chunk_steps is the positive number
/// of steps between its updates.
#[pyclass(name = "CoupledSolver")]
pub struct PyCoupledSolver {
    propagator: Py<PyAny>,
    config: CoupledSolverConfig,
}

#[pymethods]
impl PyCoupledSolver {
    #[new]
    #[pyo3(signature=(propagator,tf,progress=true,progress_chunk_steps=500))]
    fn new(
        propagator: Py<PyAny>,
        tf: f64,
        progress: bool,
        progress_chunk_steps: usize,
    ) -> PyResult<Self> {
        let config = CoupledSolverConfig::new(tf, progress, progress_chunk_steps)
            .map_err(PyValueError::new_err)?;
        Ok(Self { propagator, config })
    }

    #[getter]
    fn propagator(&self, py: Python<'_>) -> Py<PyAny> {
        self.propagator.clone_ref(py)
    }

    #[setter]
    fn set_propagator(&mut self, value: Py<PyAny>) {
        self.propagator = value;
    }

    #[getter]
    fn tf(&self) -> f64 {
        self.config.final_time
    }

    #[setter]
    fn set_tf(&mut self, value: f64) -> PyResult<()> {
        self.config = CoupledSolverConfig::new(
            value,
            self.config.progress,
            self.config.progress_chunk_steps,
        )
        .map_err(PyValueError::new_err)?;
        Ok(())
    }

    #[getter]
    fn progress(&self) -> bool {
        self.config.progress
    }

    #[setter]
    fn set_progress(&mut self, value: bool) {
        self.config.progress = value;
    }

    #[getter]
    fn progress_chunk_steps(&self) -> usize {
        self.config.progress_chunk_steps
    }

    #[setter]
    fn set_progress_chunk_steps(&mut self, value: usize) -> PyResult<()> {
        self.config = CoupledSolverConfig::new(self.config.final_time, self.config.progress, value)
            .map_err(PyValueError::new_err)?;
        Ok(())
    }

    #[getter]
    fn dt(&self, py: Python<'_>) -> PyResult<f64> {
        self.propagator.bind(py).getattr("dt")?.extract()
    }

    /// Advance the coupled orbit and attitude by one propagator step and return the updated state.
    fn step(
        &self,
        py: Python<'_>,
        state: Py<PyAny>,
        satellite: Py<PyAny>,
        environment: Py<PyAny>,
        dynamics: Py<PyAny>,
    ) -> PyResult<Py<PyAny>> {
        Ok(self
            .propagator
            .bind(py)
            .call_method1("step", (state, satellite, environment, dynamics))?
            .into_py_any(py)?)
    }
}

impl PyCoupledSolver {
    pub fn native_config(&self) -> CoupledSolverConfig {
        self.config
    }
}
