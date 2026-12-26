use pyo3::exceptions::PyValueError;
use pyo3::types::PyTuple;

fn to_py_error(error: GravityError) -> PyErr {
    PyValueError::new_err(error.to_string())
}

fn vector3(py: Python<'_>, value: &Bound<'_, PyAny>, name: &str) -> PyResult<[f64; 3]> {
    let values: Vec<f64> = py
        .import("numpy")?
        .call_method1("asarray", (value,))?
        .call_method1("astype", ("float64",))?
        .call_method0("tolist")?
        .extract()?;
    if values.len() != 3 {
        return Err(PyValueError::new_err(format!("{name} must be a 3-vector")));
    }
    Ok([values[0], values[1], values[2]])
}

/// Return the central plus zonal (J2 to J6) gravitational acceleration in inertial coordinates
/// (m/s^2). position_inertial_m is the position from the center of the body (m), with the inertial
/// z axis as the symmetry axis. gravitational_parameter_m3_s2 is in m^3/s^2 and reference_radius_m
/// in m. zonal_coefficients holds the five values J2, J3, J4, J5, J6; a zero omits that term.
/// epoch_jd is not used.
#[pyfunction]
fn gravity_acceleration_inertial_m_s2(
    py: Python<'_>,
    position_inertial_m: &Bound<'_, PyAny>,
    epoch_jd: f64,
    gravitational_parameter_m3_s2: f64,
    reference_radius_m: f64,
    zonal_coefficients: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    let position = vector3(py, position_inertial_m, "position_inertial_m")?;
    let coefficients: Vec<f64> = py
        .import("numpy")?
        .call_method1("asarray", (zonal_coefficients,))?
        .call_method1("astype", ("float64",))?
        .call_method0("tolist")?
        .extract()?;
    let _ = epoch_jd;
    let acceleration = native_acceleration(
        position,
        gravitational_parameter_m3_s2,
        reference_radius_m,
        &coefficients,
    )
    .map_err(to_py_error)?;
    Ok(acceleration.to_pyarray(py).into_any().unbind())
}

/// Earth gravity model: the central term plus a selectable subset of the zonal harmonics J2 to J6.
///
/// Create a model with the listed degrees (2 to 6; all five by default). coefficients, when given,
/// holds five values ordered J2, J3, J4, J5, J6; otherwise the EGM2008 values are used. The model
/// evaluates with the EGM2008 gravitational parameter and reference radius.
#[pyclass(name = "JGravityModel", subclass)]
struct JGravityModelPy {
    inner: JGravityModel,
}

impl JGravityModelPy {
    fn configured(degrees: Vec<i32>, coefficients: Option<Vec<f64>>) -> PyResult<Self> {
        Ok(Self {
            inner: JGravityModel::configured(degrees, coefficients).map_err(to_py_error)?,
        })
    }
}

#[pymethods]
impl JGravityModelPy {
    #[new]
    #[pyo3(signature = (degrees=None, coefficients=None))]
    fn new(degrees: Option<Vec<i32>>, coefficients: Option<Vec<f64>>) -> PyResult<Self> {
        let model = JGravityModel::new(degrees, coefficients).map_err(to_py_error)?;
        Ok(Self { inner: model })
    }

    #[getter]
    fn degrees(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        Ok(PyTuple::new(py, self.inner.degrees().iter())?
            .into_any()
            .unbind())
    }

    #[getter]
    fn uses_default_coefficients(&self) -> bool {
        self.inner.uses_default_coefficients()
    }

    #[getter]
    fn zonal_coefficients(&self, py: Python<'_>) -> Py<PyAny> {
        self.inner
            .zonal_coefficients()
            .to_pyarray(py)
            .into_any()
            .unbind()
    }

    #[classattr]
    fn degree() -> Option<i32> {
        None
    }

    /// Return the central plus zonal gravitational acceleration in inertial coordinates (m/s^2) at
    /// an Earth-centered inertial position (m). epoch_jd is not used.
    #[pyo3(signature = (position_inertial_m, epoch_jd=0.0))]
    fn evaluate(
        &self,
        py: Python<'_>,
        position_inertial_m: &Bound<'_, PyAny>,
        epoch_jd: f64,
    ) -> PyResult<Py<PyAny>> {
        let position = vector3(py, position_inertial_m, "position_inertial_m")?;
        let _ = epoch_jd;
        let acceleration = self.inner.evaluate(position).map_err(to_py_error)?;
        Ok(acceleration.to_pyarray(py).into_any().unbind())
    }

    /// Return the central plus zonal gravitational acceleration in inertial coordinates (m/s^2) at
    /// an Earth-centered inertial position (m). Same as evaluate.
    #[pyo3(signature = (position_inertial_m, epoch_jd=0.0))]
    fn acceleration(
        &self,
        py: Python<'_>,
        position_inertial_m: &Bound<'_, PyAny>,
        epoch_jd: f64,
    ) -> PyResult<Py<PyAny>> {
        self.evaluate(py, position_inertial_m, epoch_jd)
    }

    /// Return the central plus zonal (J2 to J6) gravitational acceleration in inertial coordinates
    /// (m/s^2). position_inertial_m is the position from the center of the body (m), with the
    /// inertial z axis as the symmetry axis. gravitational_parameter_m3_s2 is in m^3/s^2 and
    /// reference_radius_m in m. zonal_coefficients holds the five values J2, J3, J4, J5, J6; a zero
    /// omits that term. epoch_jd is not used.
    #[staticmethod]
    fn acceleration_inertial_m_s2(
        py: Python<'_>,
        position_inertial_m: &Bound<'_, PyAny>,
        epoch_jd: f64,
        gravitational_parameter_m3_s2: f64,
        reference_radius_m: f64,
        zonal_coefficients: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        gravity_acceleration_inertial_m_s2(
            py,
            position_inertial_m,
            epoch_jd,
            gravitational_parameter_m3_s2,
            reference_radius_m,
            zonal_coefficients,
        )
    }
}
