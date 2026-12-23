/// Placeholder for the base class of the rotation parameter classes. In this backend it has no
/// constructor and no methods.
#[pyclass(name = "_RotationParameter")]
struct RotationParameter;

/// Return the cross product a x b of two 3-vectors.
#[pyfunction]
fn cross(py: Python<'_>, a: &Bound<'_, PyAny>, b: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    pyvec(py, cross3(fixed(py, a, "a")?, fixed(py, b, "b")?))
}

/// Return the Euclidean norm of a vector.
#[pyfunction]
fn norm(py: Python<'_>, vector: &Bound<'_, PyAny>) -> PyResult<f64> {
    Ok(vector_norm(&vals(py, vector, "vector")?))
}

/// Return the vector divided by its norm, or a zero vector when the norm is zero.
#[pyfunction]
fn normalize(py: Python<'_>, vector: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    pyvec(py, vector_normalize(&vals(py, vector, "vector")?))
}

/// Return the vector divided by its norm. Raises ValueError for a zero vector.
#[pyfunction]
fn unit(py: Python<'_>, vector: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    let value = vector_unit(&vals(py, vector, "vector")?).map_err(PyValueError::new_err)?;
    pyvec(py, value)
}

/// Return the 3 x 3 skew-symmetric matrix S of a 3-vector a, for which S b is the cross product a x
/// b.
#[pyfunction]
fn skew(py: Python<'_>, vector: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    pyvec(py, vector_skew(fixed::<3>(py, vector, "vector")?))
}
