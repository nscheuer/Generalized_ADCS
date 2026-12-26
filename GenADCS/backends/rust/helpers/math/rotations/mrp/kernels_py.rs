/// Return the unit scalar-first Hamilton quaternion of modified Rodrigues parameters.
#[pyfunction]
fn mrp_to_quaternion(py: Python<'_>, parameters: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    pyvec(
        py,
        mrp_to_quaternion_native(fixed::<3>(py, parameters, "parameters")?),
    )
}

/// Return the modified Rodrigues parameters v / (1 + w) of a scalar-first Hamilton quaternion (w,
/// v), after normalizing it and making w non-negative.
#[pyfunction]
fn quaternion_to_mrp(py: Python<'_>, quaternion: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    let quaternion = fixed::<4>(py, quaternion, "quaternion")?;
    pyvec(py, quaternion_to_mrp_native(quaternion).map_err(PyValueError::new_err)?)
}

/// Return the shadow set -p / (p . p) of modified Rodrigues parameters p. Raises ValueError for the
/// identity.
#[pyfunction]
fn mrp_shadow_set(py: Python<'_>, parameters: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    let parameters = fixed::<3>(py, parameters, "parameters")?;
    pyvec(py, mrp_shadow_set_native(parameters).map_err(PyValueError::new_err)?)
}
