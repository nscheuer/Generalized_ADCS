use pyo3::IntoPyObjectExt;

use super::*;

/// Top-level satellite hardware configuration with geometry, ADCS subsystem, mode state machine and
/// optional on-board computer.
///
/// Create a satellite from a SatelliteGeometry. adcs defaults to an ADCSSubsystem without arguments
/// and state_machine to a StateMachine without arguments. obc is optional.
#[pyclass(name = "Satellite")]
pub(super) struct PySatellite {
    inner: NativeSatellite<Py<PyAny>, Py<PyAny>, Py<PyAny>>,
    obc: Py<PyAny>,
}

#[pymethods]
impl PySatellite {
    #[new]
    #[pyo3(signature = (geometry, adcs=None, state_machine=None, obc=None))]
    fn new(
        py: Python<'_>,
        geometry: Py<PyAny>,
        adcs: Option<Py<PyAny>>,
        state_machine: Option<Py<PyAny>>,
        obc: Option<Py<PyAny>>,
    ) -> PyResult<Self> {
        let adcs = match adcs {
            Some(value) if !value.is_none(py) => value,
            _ => py
                .import("GenADCS.backends.rust.hardware.ADCS_subsystem")?
                .getattr("ADCSSubsystem")?
                .call0()?
                .into_py_any(py)?,
        };
        // Match the Python and C++ wrappers, which default to a minimal
        // StateMachine instance rather than None.
        let state_machine = match state_machine {
            Some(value) if !value.is_none(py) => value,
            _ => py
                .import("GenADCS.backends.python.hardware.state_machine")?
                .getattr("StateMachine")?
                .call0()?
                .into_py_any(py)?,
        };
        let obc = obc.unwrap_or_else(|| py.None());
        Ok(Self {
            inner: NativeSatellite::new(geometry, adcs, state_machine),
            obc,
        })
    }

    #[getter]
    fn geometry(&self, py: Python<'_>) -> Py<PyAny> {
        self.inner.geometry.clone_ref(py)
    }

    #[setter]
    fn set_geometry(&mut self, geometry: Py<PyAny>) {
        self.inner.geometry = geometry;
    }

    #[getter]
    fn adcs(&self, py: Python<'_>) -> Py<PyAny> {
        self.inner.adcs.clone_ref(py)
    }

    #[setter]
    fn set_adcs(&mut self, adcs: Py<PyAny>) {
        self.inner.adcs = adcs;
    }

    #[getter]
    fn state_machine(&self, py: Python<'_>) -> Py<PyAny> {
        self.inner.state_machine.clone_ref(py)
    }

    #[setter]
    fn set_state_machine(&mut self, state_machine: Py<PyAny>) {
        self.inner.state_machine = state_machine;
    }

    #[getter]
    fn obc(&self, py: Python<'_>) -> Py<PyAny> {
        self.obc.clone_ref(py)
    }

    #[setter]
    fn set_obc(&mut self, obc: Py<PyAny>) {
        self.obc = obc;
    }
}
