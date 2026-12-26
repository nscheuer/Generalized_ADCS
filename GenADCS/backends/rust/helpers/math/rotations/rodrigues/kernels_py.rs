/// Return the unit scalar-first Hamilton quaternion of Rodrigues parameters.
#[pyfunction]
fn rodrigues_to_quaternion(py: Python<'_>, parameters: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    pyvec(
        py,
        rodrigues_to_quaternion_native(fixed::<3>(py, parameters, "parameters")?),
    )
}

/// Return the Rodrigues parameters v / w of a scalar-first Hamilton quaternion (w, v). Raises
/// ValueError at a half turn, where they are singular.
#[pyfunction]
fn quaternion_to_rodrigues(py: Python<'_>, quaternion: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    let quaternion = fixed::<4>(py, quaternion, "quaternion")?;
    pyvec(py, quaternion_to_rodrigues_native(quaternion).map_err(PyValueError::new_err)?)
}
