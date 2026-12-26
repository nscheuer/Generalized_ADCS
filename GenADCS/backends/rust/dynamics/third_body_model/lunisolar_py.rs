/// Return the combined third-body acceleration of the Sun and the Moon in inertial coordinates
/// (m/s^2), including the indirect term for the acceleration of the Earth-centered origin.
/// position_i, sun_position_i and moon_position_i are Earth-centered inertial positions (m). sun_mu
/// and moon_mu are gravitational parameters (m^3/s^2).
#[pyfunction]
fn lunisolar_acceleration(
    py: Python<'_>,
    position_i: &Bound<'_, PyAny>,
    sun_position_i: &Bound<'_, PyAny>,
    moon_position_i: &Bound<'_, PyAny>,
    sun_mu: f64,
    moon_mu: f64,
) -> PyResult<Py<PyAny>> {
    let position_i = vec3(py, position_i, "position_i")?;
    let sun_position_i = vec3(py, sun_position_i, "sun_position_i")?;
    let moon_position_i = vec3(py, moon_position_i, "moon_position_i")?;
    let result =
        lunisolar_acceleration_native(position_i, sun_position_i, moon_position_i, sun_mu, moon_mu)
            .map_err(PyValueError::new_err)?;
    Ok(out(py, result))
}
