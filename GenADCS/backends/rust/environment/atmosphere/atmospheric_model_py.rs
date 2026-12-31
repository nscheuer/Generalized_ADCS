/// Raise an error: the base atmospheric model has no density. Use a concrete model such as
/// NRLMSISE00 or SMADAtmosphere.
#[pyfunction]
fn atmospheric_density(
    _py: Python<'_>,
    position_inertial_m: &Bound<'_, PyAny>,
    epoch_jd: f64,
) -> PyResult<f64> {
    let _ = (position_inertial_m, epoch_jd);
    Err(PyNotImplementedError::new_err(
        generic_density([0.0; 3], 0.0).unwrap_err(),
    ))
}

/// Return the velocity of an atmosphere that rotates rigidly with the Earth, in inertial
/// coordinates (m/s): the cross product of angular_velocity_inertial_rad_s and the Earth-centered
/// inertial position (m). The default angular velocity is the Earth rotation rate about the
/// inertial z axis. epoch_jd is not used.
#[pyfunction]
#[pyo3(signature = (position_inertial_m, epoch_jd, angular_velocity_inertial_rad_s=None))]
fn co_rotating_atmosphere_velocity(
    py: Python<'_>,
    position_inertial_m: &Bound<'_, PyAny>,
    epoch_jd: f64,
    angular_velocity_inertial_rad_s: Option<[f64; 3]>,
) -> PyResult<Py<PyAny>> {
    let values: Vec<f64> = py
        .import("numpy")?
        .call_method1("asarray", (position_inertial_m,))?
        .call_method1("astype", ("float64",))?
        .call_method0("tolist")?
        .extract()?;
    let position: [f64; 3] = values
        .try_into()
        .map_err(|_| PyValueError::new_err("position_inertial_m must be a finite 3-vector"))?;
    let velocity = co_rotating_velocity(position, epoch_jd, angular_velocity_inertial_rad_s)
        .map_err(PyValueError::new_err)?;
    Ok(py
        .import("numpy")?
        .call_method1("asarray", (velocity,))?
        .into())
}

/// Base class of the atmospheric density models.
#[pyclass(name = "AtmosphericModel")]
struct AtmosphericModel;

#[pymethods]
impl AtmosphericModel {
    /// Raise an error: the base model has no density. Use a concrete model such as NRLMSISE00 or
    /// SMADAtmosphere.
    #[staticmethod]
    fn density(
        py: Python<'_>,
        position_inertial_m: &Bound<'_, PyAny>,
        epoch_jd: f64,
    ) -> PyResult<f64> {
        atmospheric_density(py, position_inertial_m, epoch_jd)
    }

    /// Return the velocity of an atmosphere that rotates rigidly with the Earth, in inertial
    /// coordinates (m/s): the cross product of angular_velocity_inertial_rad_s and the
    /// Earth-centered inertial position (m). The default angular velocity is the Earth rotation
    /// rate about the inertial z axis. epoch_jd is not used.
    #[staticmethod]
    #[pyo3(signature = (position_inertial_m, epoch_jd, angular_velocity_inertial_rad_s=None))]
    fn velocity(
        py: Python<'_>,
        position_inertial_m: &Bound<'_, PyAny>,
        epoch_jd: f64,
        angular_velocity_inertial_rad_s: Option<[f64; 3]>,
    ) -> PyResult<Py<PyAny>> {
        co_rotating_atmosphere_velocity(
            py,
            position_inertial_m,
            epoch_jd,
            angular_velocity_inertial_rad_s,
        )
    }
}
