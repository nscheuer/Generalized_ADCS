/// Return the central plus zonal (J2 to J6) gravity force in inertial coordinates (N). position_i
/// is the inertial position from the center of the body (m), mass is in kg, gravitational_parameter
/// in m^3/s^2 and reference_radius in m. zonal_coefficients holds the five values J2, J3, J4, J5,
/// J6. epoch_jd is not used.
#[pyfunction]
fn zonal_gravity_force(
    py: Python<'_>,
    position_i: &Bound<'_, PyAny>,
    mass: f64,
    epoch_jd: f64,
    gravitational_parameter: f64,
    reference_radius: f64,
    zonal_coefficients: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    let position_i = vec3(py, position_i, "position_i")?;
    let zonal_coefficients = vals(py, zonal_coefficients, "zonal_coefficients")?;
    let force = zonal_gravity_force_native(
        position_i,
        mass,
        epoch_jd,
        gravitational_parameter,
        reference_radius,
        &zonal_coefficients,
    )
    .map_err(PyValueError::new_err)?;
    Ok(out(py, force))
}
