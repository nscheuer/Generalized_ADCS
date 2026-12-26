/// Return the 3 x 3 direction cosine matrix for a rotation by angle (rad) about a nonzero axis.
#[pyfunction]
fn axis_angle_to_dcm(py: Python<'_>, axis: &Bound<'_, PyAny>, angle: f64) -> PyResult<Py<PyAny>> {
    let axis = fixed::<3>(py, axis, "axis")?;
    let matrix = axis_angle_to_dcm_native(axis, angle).map_err(PyValueError::new_err)?;
    Ok(pymat(py, &matrix))
}

/// Return the product of a 3 x 3 direction cosine matrix and a 3-vector. A GCRF-to-body matrix maps
/// GCRF coordinates into body axes.
#[pyfunction]
fn rotate_vector(
    py: Python<'_>,
    dcm_b_from_i: &Bound<'_, PyAny>,
    vector_i: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    let matrix = mat3(py, dcm_b_from_i, "dcm")?;
    let vector = fixed::<3>(py, vector_i, "vector")?;
    pyvec(py, rotate_vector_dcm_native(matrix, vector))
}

/// Return the transpose of a direction cosine matrix, which is the inverse rotation.
#[pyfunction]
fn inverse_dcm(py: Python<'_>, dcm_b_from_i: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    Ok(pymat(
        py,
        &inverse_dcm_native(mat3(py, dcm_b_from_i, "dcm")?),
    ))
}

/// Return the matrix product of the left and the right direction cosine matrix, which applies the
/// right one first.
#[pyfunction]
fn compose_dcm(
    py: Python<'_>,
    left: &Bound<'_, PyAny>,
    right: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    let left = mat3(py, left, "left")?;
    let right = mat3(py, right, "right")?;
    Ok(pymat(py, &compose_dcm_native(left, right)))
}

/// Return the target matrix times the transpose of the reference matrix, the rotation from
/// reference to target.
#[pyfunction]
fn relative_dcm(
    py: Python<'_>,
    target: &Bound<'_, PyAny>,
    reference: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    let target = mat3(py, target, "target")?;
    let reference = mat3(py, reference, "reference")?;
    Ok(pymat(py, &relative_dcm_native(target, reference)))
}

/// Return the Frobenius norm of transpose(M) M - I for a 3 x 3 matrix M.
#[pyfunction]
fn dcm_orthogonality_error(py: Python<'_>, matrix: &Bound<'_, PyAny>) -> PyResult<f64> {
    Ok(dcm_orthogonality_error_native(mat3(py, matrix, "matrix")?))
}

/// Return a 3 x 3 matrix with orthonormal columns built from the input by Gram-Schmidt. The first
/// column keeps its direction and the third is the cross product of the first two.
#[pyfunction]
fn normalize_dcm(py: Python<'_>, matrix: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    let normalized =
        normalize_dcm_native(mat3(py, matrix, "matrix")?).map_err(PyValueError::new_err)?;
    Ok(pymat(py, &normalized))
}
