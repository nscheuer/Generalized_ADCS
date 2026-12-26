use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::IntoPyObjectExt;

use super::satellite_panel::SatellitePanel as NativeSatellitePanel;

fn fixed_values<const N: usize>(
    py: Python<'_>,
    value: &Bound<'_, PyAny>,
    name: &str,
) -> PyResult<[f64; N]> {
    let values: Vec<f64> = py
        .import("numpy")?
        .call_method1("asarray", (value,))?
        .call_method1("astype", ("float64",))?
        .call_method0("tolist")?
        .extract()?;
    if values.len() != N || values.iter().any(|value| !value.is_finite()) {
        return Err(PyValueError::new_err(format!(
            "{name} must contain {N} finite values"
        )));
    }
    Ok(std::array::from_fn(|index| values[index]))
}

/// Flat surface panel for the aerodynamic drag and solar radiation pressure models.
///
/// Create a panel from position, its center in the body frame (m), orientation and dimensions, its
/// width and height (m). orientation holds extrinsic XYZ Euler angles (roll, pitch, yaw) in rad
/// that rotate the local +Z normal to the outward panel normal in body axes. eta_s, eta_d and eta_a
/// are the specular, diffuse and absorbed fractions, and cd is the drag coefficient.
#[pyclass(name = "SatellitePanel")]
pub struct SatellitePanel {
    pub(super) inner: NativeSatellitePanel,
    position_value: Py<PyAny>,
    orientation_value: Py<PyAny>,
    dimensions_value: Py<PyAny>,
}

#[pymethods]
impl SatellitePanel {
    #[new]
    #[pyo3(signature = (position, orientation, dimensions, eta_s=0.0, eta_d=0.0, eta_a=1.0, cd=2.2))]
    fn new(
        py: Python<'_>,
        position: &Bound<'_, PyAny>,
        orientation: &Bound<'_, PyAny>,
        dimensions: &Bound<'_, PyAny>,
        eta_s: f64,
        eta_d: f64,
        eta_a: f64,
        cd: f64,
    ) -> PyResult<Self> {
        let mut inner = NativeSatellitePanel::new(
            fixed_values(py, position, "position").unwrap_or([0.0; 3]),
            fixed_values(py, orientation, "orientation").unwrap_or([0.0; 3]),
            fixed_values(py, dimensions, "dimensions").unwrap_or([0.0; 2]),
        );
        inner.eta_s = eta_s;
        inner.eta_d = eta_d;
        inner.eta_a = eta_a;
        inner.cd = cd;
        Ok(Self {
            inner,
            position_value: position.into_py_any(py)?,
            orientation_value: orientation.into_py_any(py)?,
            dimensions_value: dimensions.into_py_any(py)?,
        })
    }

    #[getter]
    fn position(&self, py: Python<'_>) -> Py<PyAny> {
        self.position_value.clone_ref(py)
    }
    #[setter]
    fn set_position(&mut self, py: Python<'_>, value: &Bound<'_, PyAny>) -> PyResult<()> {
        if let Ok(v) = fixed_values(py, value, "position") {
            self.inner.position = v;
        }
        self.position_value = value.into_py_any(py)?;
        Ok(())
    }
    #[getter]
    fn orientation(&self, py: Python<'_>) -> Py<PyAny> {
        self.orientation_value.clone_ref(py)
    }
    #[setter]
    fn set_orientation(&mut self, py: Python<'_>, value: &Bound<'_, PyAny>) -> PyResult<()> {
        if let Ok(v) = fixed_values(py, value, "orientation") {
            self.inner.orientation = v;
        }
        self.orientation_value = value.into_py_any(py)?;
        Ok(())
    }
    #[getter]
    fn dimensions(&self, py: Python<'_>) -> Py<PyAny> {
        self.dimensions_value.clone_ref(py)
    }
    #[setter]
    fn set_dimensions(&mut self, py: Python<'_>, value: &Bound<'_, PyAny>) -> PyResult<()> {
        if let Ok(v) = fixed_values(py, value, "dimensions") {
            self.inner.dimensions = v;
        }
        self.dimensions_value = value.into_py_any(py)?;
        Ok(())
    }
    #[getter]
    fn eta_s(&self) -> f64 {
        self.inner.eta_s
    }
    #[setter]
    fn set_eta_s(&mut self, value: f64) {
        self.inner.eta_s = value;
    }
    #[getter]
    fn eta_d(&self) -> f64 {
        self.inner.eta_d
    }
    #[setter]
    fn set_eta_d(&mut self, value: f64) {
        self.inner.eta_d = value;
    }
    #[getter]
    fn eta_a(&self) -> f64 {
        self.inner.eta_a
    }
    #[setter]
    fn set_eta_a(&mut self, value: f64) {
        self.inner.eta_a = value;
    }
    #[getter]
    fn cd(&self) -> f64 {
        self.inner.cd
    }
    #[setter]
    fn set_cd(&mut self, value: f64) {
        self.inner.cd = value;
    }
}

impl SatellitePanel {
    pub fn native(&self) -> &NativeSatellitePanel {
        &self.inner
    }
}
