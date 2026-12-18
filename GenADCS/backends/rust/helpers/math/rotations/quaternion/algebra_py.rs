/// Return the quaternion divided by its norm. Raises ValueError for a zero quaternion.
#[pyfunction]
fn _normalize_quaternion(py: Python<'_>, q: &PyAny) -> PyResult<PyObject> {
    pyvec(py, normalize_quaternion_native(fixed(py, q, "quaternion")?).map_err(PyValueError::new_err)?)
}
/// Return the Euclidean norm of a quaternion.
#[pyfunction]
fn _quaternion_norm(py: Python<'_>, q: &PyAny) -> PyResult<f64> {
    Ok(quaternion_norm_native(fixed(py, q, "quaternion")?))
}
/// Convert a JPL quaternion (x, y, z, w) to the scalar-first Hamilton quaternion (w, -x, -y, -z).
#[pyfunction]
fn _jpl_to_hamilton(py: Python<'_>, q_jpl: &PyAny) -> PyResult<PyObject> {
    pyvec(py, jpl_to_hamilton_native(fixed(py, q_jpl, "quaternion")?))
}
/// Convert a scalar-first Hamilton quaternion (w, x, y, z) to the JPL quaternion (-x, -y, -z, w).
#[pyfunction]
fn _hamilton_to_jpl(py: Python<'_>, q_hamilton: &PyAny) -> PyResult<PyObject> {
    pyvec(
        py,
        hamilton_to_jpl_native(fixed(py, q_hamilton, "quaternion")?),
    )
}
/// Return the quaternion conjugate (w, -x, -y, -z).
#[pyfunction]
fn _conjugate(py: Python<'_>, q: &PyAny) -> PyResult<PyObject> {
    pyvec(py, conjugate_native(fixed(py, q, "quaternion")?))
}
/// Return the quaternion inverse, the conjugate divided by the squared norm.
#[pyfunction]
fn _inverse(py: Python<'_>, q: &PyAny) -> PyResult<PyObject> {
    pyvec(py, inverse_native(fixed(py, q, "quaternion")?).map_err(PyValueError::new_err)?)
}
/// Return the Hamilton product of two scalar-first quaternions. As rotations, the right factor is
/// applied first.
#[pyfunction]
fn _multiply(py: Python<'_>, p: &PyAny, q: &PyAny) -> PyResult<PyObject> {
    pyvec(
        py,
        multiply_native(
            fixed(py, p, "left quaternion")?,
            fixed(py, q, "right quaternion")?,
        ),
    )
}
/// Return target times the inverse of reference, normalized and with a non-negative scalar part.
#[pyfunction]
fn _relative_quaternion(py: Python<'_>, reference: &PyAny, target: &PyAny) -> PyResult<PyObject> {
    let result = relative_quaternion_native(
        fixed(py, reference, "reference")?,
        fixed(py, target, "target")?,
    )
    .map_err(PyValueError::new_err)?;
    pyvec(py, result)
}
/// Rotate a 3-vector by a scalar-first Hamilton quaternion. An attitude quaternion maps GCRF
/// coordinates into body axes.
#[pyfunction]
fn _rotate_vector(py: Python<'_>, q: &PyAny, vector: &PyAny) -> PyResult<PyObject> {
    pyvec(
        py,
        rotate_vector_native(fixed(py, q, "quaternion")?, fixed(py, vector, "vector")?),
    )
}
/// Return the 3 x 3 direction cosine matrix R of a scalar-first Hamilton quaternion. For an
/// attitude quaternion, v_body = R v_gcrf.
#[pyfunction]
fn _quaternion_to_dcm(py: Python<'_>, q: &PyAny) -> PyResult<PyObject> {
    Ok(pymat(py, &quaternion_to_dcm_native(fixed(py, q, "quaternion")?)))
}
