use crate::simulation_config::SimulationConfig as SimulationConfigCore;

/// Stored configuration of one simulation, holding the satellite, environment, initial state,
/// propagator and solver. simulate() does not take it.
///
/// Create the configuration. backend is a stored label (Python, C or Rust); any other value
/// raises ValueError. The state is packed with state.to_record for the reaction wheel count of
/// satellite.adcs, and state.orbit.julian_date is read as the initial Julian date (UTC).
#[pyclass]
pub struct SimulationConfig {
    inner: SimulationConfigCore,
    satellite: Py<PyAny>,
    environment: Py<PyAny>,
    state: Py<PyAny>,
    propagator: Py<PyAny>,
    solver: Py<PyAny>,
    state_record: Py<PyAny>,
}

#[pymethods]
impl SimulationConfig {
    #[new]
    #[pyo3(signature = (satellite, environment, state, propagator, solver, backend="Python"))]
    fn new(
        py: Python<'_>,
        satellite: Py<PyAny>,
        environment: Py<PyAny>,
        state: Py<PyAny>,
        propagator: Py<PyAny>,
        solver: Py<PyAny>,
        backend: &str,
    ) -> PyResult<Self> {
        crate::simulation_config::SimulationBackend::parse(backend)
            .map_err(PyValueError::new_err)?;
        let wheel_count = satellite
            .bind(py)
            .getattr("adcs")?
            .getattr("reaction_wheels")?
            .len()?;
        let state_record = state
            .bind(py)
            .call_method1("to_record", (wheel_count,))?
            .into_py_any(py)?;
        let julian_date = state
            .bind(py)
            .getattr("orbit")?
            .getattr("julian_date")?
            .extract::<f64>()?;
        let inner =
            SimulationConfigCore::new(backend, julian_date).map_err(PyValueError::new_err)?;
        Ok(Self {
            inner,
            satellite,
            environment,
            state,
            propagator,
            solver,
            state_record,
        })
    }

    #[getter]
    fn satellite(&self, py: Python<'_>) -> Py<PyAny> {
        self.satellite.clone_ref(py)
    }
    #[setter]
    fn set_satellite(&mut self, value: Py<PyAny>) {
        self.satellite = value;
    }

    #[getter]
    fn environment(&self, py: Python<'_>) -> Py<PyAny> {
        self.environment.clone_ref(py)
    }
    #[setter]
    fn set_environment(&mut self, value: Py<PyAny>) {
        self.environment = value;
    }

    #[getter]
    fn state(&self, py: Python<'_>) -> Py<PyAny> {
        self.state.clone_ref(py)
    }
    #[setter]
    fn set_state(&mut self, value: Py<PyAny>) {
        self.state = value;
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
    fn solver(&self, py: Python<'_>) -> Py<PyAny> {
        self.solver.clone_ref(py)
    }
    #[setter]
    fn set_solver(&mut self, value: Py<PyAny>) {
        self.solver = value;
    }

    #[getter]
    fn backend(&self) -> &str {
        &self.inner.backend
    }
    #[setter]
    fn set_backend(&mut self, value: &str) -> PyResult<()> {
        self.inner.backend = value.to_owned();
        Ok(())
    }

    #[getter]
    fn state_record(&self, py: Python<'_>) -> Py<PyAny> {
        self.state_record.clone_ref(py)
    }

    /// Initial Julian date (UTC), read from state.orbit.julian_date at construction.
    #[getter]
    fn julian_date(&self) -> f64 {
        self.inner.julian_date
    }
}
