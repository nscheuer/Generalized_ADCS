/// Return the scalar-first Hamilton quaternion for a rotation by angle (rad) about a nonzero axis.
#[pyfunction]
fn _axis_angle_to_quaternion(py: Python<'_>, axis: &Bound<'_, PyAny>, angle: f64) -> PyResult<Py<PyAny>> {
    let axis = fixed::<3>(py, axis, "axis")?;
    let quaternion = axis_angle_to_quaternion_native(axis, angle)
        .map_err(PyValueError::new_err)?;
    pyvec(py, quaternion)
}

/// Return the unit scalar-first Hamilton quaternion of a 3 x 3 direction cosine matrix.
#[pyfunction]
fn _dcm_to_quaternion(py: Python<'_>, matrix: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    let matrix = mat3(py, matrix, "matrix")?;
    let quaternion = dcm_to_quaternion_native(matrix)
        .map_err(PyValueError::new_err)?;
    pyvec(py, quaternion)
}
