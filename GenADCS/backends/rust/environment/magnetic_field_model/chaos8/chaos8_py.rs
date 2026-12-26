use super::*;

/// CHAOS-8.7 geomagnetic field model: the time-dependent core field of degrees 1 to 20 and,
/// optionally, the static field of degrees 21 to 185.
///
/// Load the bundled CHAOS-8.7 coefficients. include_static adds the static field of degrees 21 to
/// 185 to the core field.
#[pyclass(extends = MagneticFieldModel)]
pub(super) struct CHAOS8 {
    model: Chaos8,
}

#[pymethods]
impl CHAOS8 {
    #[new]
    #[pyo3(signature = (include_static = true))]
    fn new(include_static: bool) -> PyResult<PyClassInitializer<Self>> {
        let model = Chaos8::new(include_static).map_err(PyValueError::new_err)?;
        Ok(PyClassInitializer::from(MagneticFieldModel).add_subclass(Self { model }))
    }

    #[getter]
    fn include_static(&self) -> bool {
        self.model.includes_static()
    }

    #[setter]
    fn set_include_static(&self, _value: bool) -> PyResult<()> {
        Err(pyo3::exceptions::PyAttributeError::new_err(
            "include_static is read-only after construction",
        ))
    }

    /// Return the magnetic field in GCRF axes (tesla) at a GCRF position (m) and a Julian date
    /// (UTC).
    fn field_inertial_tesla(
        &self,
        py: Python<'_>,
        position_inertial_m: &Bound<'_, PyAny>,
        epoch_jd: f64,
    ) -> PyResult<Py<PyAny>> {
        let position = vec3_from_py(py, position_inertial_m)?;
        let field = self
            .model
            .field_inertial_tesla(position, epoch_jd)
            .map_err(PyValueError::new_err)?;
        Ok(py_vec3(py, field))
    }

    /// Return the magnetic field in GCRF axes (tesla) and its time derivative (tesla/s) for a
    /// spacecraft at a GCRF position (m) with a GCRF velocity (m/s) at a Julian date (UTC). The
    /// rate combines the field gradient along the Earth-fixed velocity, the Earth rotation and the
    /// secular variation.
    fn field_and_rate_inertial_tesla(
        &self,
        py: Python<'_>,
        position_inertial_m: &Bound<'_, PyAny>,
        velocity_inertial_m_s: &Bound<'_, PyAny>,
        epoch_jd: f64,
    ) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
        let position = vec3_from_py(py, position_inertial_m)?;
        let velocity = vec3_from_py(py, velocity_inertial_m_s)
            .map_err(|_| PyValueError::new_err("velocity must be a finite 3-vector"))?;
        let (field, rate) = self
            .model
            .field_and_rate_inertial_tesla(position, velocity, epoch_jd)
            .map_err(PyValueError::new_err)?;
        Ok((py_vec3(py, field), py_vec3(py, rate)))
    }

    /// Return the magnetic field in GCRF axes (tesla) at a GCRF position (m) and a Julian date
    /// (UTC). Same as field_inertial_tesla.
    fn field(
        &self,
        py: Python<'_>,
        position_inertial_m: &Bound<'_, PyAny>,
        epoch_jd: f64,
    ) -> PyResult<Py<PyAny>> {
        self.field_inertial_tesla(py, position_inertial_m, epoch_jd)
    }
}
