use super::*;

/// Base class of the geomagnetic field models. A model returns the magnetic field in GCRF axes
/// (tesla) at a GCRF position (m) and a Julian date (UTC).
#[pyclass(subclass)]
pub(super) struct MagneticFieldModel;

#[pymethods]
impl MagneticFieldModel {
    #[new]
    fn new() -> Self {
        Self
    }

    /// Raise NotImplementedError: the base class has no field. Use IGRF14, WMM or CHAOS8.
    fn field_inertial_tesla(
        &self,
        position_inertial_m: &Bound<'_, PyAny>,
        epoch_jd: f64,
    ) -> PyResult<()> {
        // The arguments carry the Python backend's names. This base class reads none.
        let _ = (position_inertial_m, epoch_jd);
        Err(pyo3::exceptions::PyNotImplementedError::new_err(
            "Choose a magnetic field model",
        ))
    }

    /// Raise NotImplementedError: the base class has no field. Use IGRF14, WMM or CHAOS8.
    fn field_and_rate_inertial_tesla(
        &self,
        position_inertial_m: &Bound<'_, PyAny>,
        velocity_inertial_m_s: &Bound<'_, PyAny>,
        epoch_jd: f64,
    ) -> PyResult<()> {
        let _ = (position_inertial_m, velocity_inertial_m_s, epoch_jd);
        Err(pyo3::exceptions::PyNotImplementedError::new_err(
            "Choose a magnetic field model",
        ))
    }

    /// Raise NotImplementedError: the base class has no field. Use IGRF14, WMM or CHAOS8.
    fn field(&self, position_inertial_m: &Bound<'_, PyAny>, epoch_jd: f64) -> PyResult<()> {
        let _ = (position_inertial_m, epoch_jd);
        Err(pyo3::exceptions::PyNotImplementedError::new_err(
            "Choose a magnetic field model",
        ))
    }
}

/// Return the magnetic field in GCRF axes (tesla) at a GCRF position (m) and a Julian date (UTC)
/// for one set of internal Gauss coefficients. g and h are 2-D arrays in nT indexed (n, m) with at
/// least nmax + 1 rows and columns and with the Schmidt factors folded in, as read_shc returns
/// them.
#[pyfunction]
#[pyo3(signature = (position_inertial_m, epoch_jd, g, h, nmax))]
pub(super) fn magnetic_field_inertial_tesla(
    py: Python<'_>,
    position_inertial_m: &Bound<'_, PyAny>,
    epoch_jd: f64,
    g: &Bound<'_, PyAny>,
    h: &Bound<'_, PyAny>,
    nmax: i64,
) -> PyResult<Py<PyAny>> {
    let nmax =
        usize::try_from(nmax).map_err(|_| PyValueError::new_err("nmax must be nonnegative"))?;
    let position = vec3_from_py(py, position_inertial_m)?;
    let g = coefficients_from_py(py, g)?;
    let h = coefficients_from_py(py, h)?;
    let field = super::magnetic_field_model::magnetic_field_inertial_tesla(
        position, epoch_jd, &g, &h, nmax,
    )
    .map_err(PyValueError::new_err)?;
    Ok(py_vec3(py, field))
}

fn coefficients_from_py(py: Python<'_>, value: &Bound<'_, PyAny>) -> PyResult<Vec<Vec<f64>>> {
    let numpy_array = py
        .import("numpy")?
        .call_method1("asarray", (value,))?
        .call_method1("astype", ("float64",))?;
    let nested = numpy_array.call_method0("tolist")?;
    // A 2-D array is one epoch. An empty one is passed on, so the kernel
    // reports it as too small, as it does for any other undersized array.
    if let Ok(rows) = nested.extract::<Vec<Vec<f64>>>() {
        return Ok(rows);
    }
    // A 3-D array is a stack of epochs; the first one is used.
    nested
        .extract::<Vec<Vec<Vec<f64>>>>()?
        .into_iter()
        .next()
        .ok_or_else(|| PyValueError::new_err("coefficient arrays are empty"))
}
