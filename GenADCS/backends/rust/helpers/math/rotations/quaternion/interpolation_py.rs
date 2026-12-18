/// Return the scalar-first Hamilton quaternion of a rotation vector (axis times angle in rad).
#[pyfunction]
fn rotation_vector_to_quaternion(py: Python<'_>, r: &PyAny) -> PyResult<PyObject> {
    let vector = fixed::<3>(py, r, "rotation_vector")?;
    pyvec(py, rotation_vector_to_quaternion_native(vector).map_err(PyValueError::new_err)?)
}

/// Return the rotation vector (axis times angle in rad, angle at most pi) of a scalar-first
/// Hamilton quaternion.
#[pyfunction]
fn quaternion_to_rotation_vector(py: Python<'_>, q: &PyAny) -> PyResult<PyObject> {
    let quaternion = fixed::<4>(py, q, "quaternion")?;
    pyvec(py, quaternion_to_rotation_vector_native(quaternion).map_err(PyValueError::new_err)?)
}

/// Interpolate along the shorter arc between two scalar-first Hamilton quaternions. Fraction 0
/// gives the first rotation and 1 the second. Returns a unit quaternion.
#[pyfunction]
fn slerp(py: Python<'_>, a: &PyAny, b: &PyAny, t: f64) -> PyResult<PyObject> {
    let q0 = fixed::<4>(py, a, "q0")?;
    let q1 = fixed::<4>(py, b, "q1")?;
    pyvec(py, slerp_native(q0, q1, t).map_err(PyValueError::new_err)?)
}
