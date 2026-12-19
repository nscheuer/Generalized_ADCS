use super::*;

/// Top-level satellite hardware configuration with geometry, ADCS subsystem, mode state machine and
/// optional on-board computer.
///
/// Create a satellite from a SatelliteGeometry. adcs defaults to an ADCSSubsystem without arguments
/// and state_machine to a StateMachine without arguments. obc is optional.
#[pyclass(name = "Satellite")]
pub(super) struct PySatellite {
    inner: NativeSatellite<PyObject, PyObject, PyObject>,
    obc: PyObject,
}

#[pymethods]
impl PySatellite {
    #[new]
    #[pyo3(signature = (geometry, adcs=None, state_machine=None, obc=None))]
    fn new(
        py: Python<'_>,
        geometry: PyObject,
        adcs: Option<PyObject>,
        state_machine: Option<PyObject>,
        obc: Option<PyObject>,
    ) -> PyResult<Self> {
        let adcs = match adcs {
            Some(value) if !value.is_none(py) => value,
            _ => py
                .import("GenADCS.backends.rust.hardware.ADCS_subsystem")?
                .getattr("ADCSSubsystem")?
                .call0()?
                .into_py(py),
        };
        // Match the Python and C++ wrappers, which default to a minimal
        // StateMachine instance rather than None.
        let state_machine = match state_machine {
            Some(value) if !value.is_none(py) => value,
            _ => py
                .import("GenADCS.backends.python.hardware.state_machine")?
                .getattr("StateMachine")?
                .call0()?
                .into_py(py),
        };
        let obc = obc.unwrap_or_else(|| py.None());
        Ok(Self {
            inner: NativeSatellite::new(geometry, adcs, state_machine),
            obc,
        })
    }

    #[getter]
    fn geometry(&self, py: Python<'_>) -> PyObject {
        self.inner.geometry.clone_ref(py)
    }

    #[setter]
    fn set_geometry(&mut self, geometry: PyObject) {
        self.inner.geometry = geometry;
    }

    #[getter]
    fn adcs(&self, py: Python<'_>) -> PyObject {
        self.inner.adcs.clone_ref(py)
    }

    #[setter]
    fn set_adcs(&mut self, adcs: PyObject) {
        self.inner.adcs = adcs;
    }

    #[getter]
    fn state_machine(&self, py: Python<'_>) -> PyObject {
        self.inner.state_machine.clone_ref(py)
    }

    #[setter]
    fn set_state_machine(&mut self, state_machine: PyObject) {
        self.inner.state_machine = state_machine;
    }

    #[getter]
    fn obc(&self, py: Python<'_>) -> PyObject {
        self.obc.clone_ref(py)
    }

    #[setter]
    fn set_obc(&mut self, obc: PyObject) {
        self.obc = obc;
    }
}
