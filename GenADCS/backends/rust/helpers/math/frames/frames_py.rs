fn quaternion4(py: Python<'_>, q: &Bound<'_, PyAny>) -> PyResult<[f64; 4]> {
    let values: Vec<f64> = py
        .import("numpy")?
        .call_method1("asarray", (q,))?
        .call_method1("astype", ("float64",))?
        .call_method0("tolist")?
        .extract()?;
    if values.len() != 4 || values.iter().any(|value| !value.is_finite()) {
        return Err(PyValueError::new_err("q_b_from_i must be finite 4-vector"));
    }
    Ok(values.try_into().unwrap())
}
/// Return the 3 x 3 matrix that maps GCRF coordinates into body axes for the scalar-first attitude
/// quaternion from GCRF to body axes.
#[pyfunction]
fn inertial_to_body_matrix(py: Python<'_>, q_b_from_i: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    Ok(pymat(
        py,
        &inertial_to_body_matrix_native(quaternion4(py, q_b_from_i)?),
    ))
}
/// Return the 3 x 3 matrix that maps body coordinates into GCRF for the scalar-first attitude
/// quaternion from GCRF to body axes. It is the transpose of inertial_to_body_matrix.
#[pyfunction]
fn body_to_inertial_matrix(py: Python<'_>, q_b_from_i: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    Ok(pymat(
        py,
        &body_to_inertial_matrix_native(quaternion4(py, q_b_from_i)?),
    ))
}
/// Map a 3-vector from GCRF coordinates into body axes with the scalar-first attitude quaternion
/// from GCRF to body axes.
#[pyfunction]
fn inertial_to_body(
    py: Python<'_>,
    vector_i: &Bound<'_, PyAny>,
    q_b_from_i: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    pyarr(
        py,
        inertial_to_body_native(
            vec3(py, vector_i, "vector_i")?,
            quaternion4(py, q_b_from_i)?,
        ),
    )
}
/// Map a 3-vector from body axes into GCRF coordinates with the scalar-first attitude quaternion
/// from GCRF to body axes.
#[pyfunction]
fn body_to_inertial(
    py: Python<'_>,
    vector_b: &Bound<'_, PyAny>,
    q_b_from_i: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    pyarr(
        py,
        body_to_inertial_native(
            vec3(py, vector_b, "vector_b")?,
            quaternion4(py, q_b_from_i)?,
        ),
    )
}
/// Return the product of a 3 x 3 source-to-target rotation matrix and a 3-vector given in the
/// source frame.
#[pyfunction]
fn transform_vector(
    py: Python<'_>,
    vector: &Bound<'_, PyAny>,
    source_to_target_dcm: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    pyarr(
        py,
        transform_vector_native(
            vec3(py, vector, "vector")?,
            matrix(py, source_to_target_dcm, "source_to_target_dcm")?,
        ),
    )
}
/// Return R C transpose(R) for a 3 x 3 covariance C given in the source frame and a 3 x 3
/// source-to-target rotation matrix R.
#[pyfunction]
fn transform_covariance(
    py: Python<'_>,
    covariance_source: &Bound<'_, PyAny>,
    source_to_target_dcm: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    Ok(pymat(
        py,
        &transform_covariance_native(
            matrix(py, covariance_source, "covariance_source")?,
            matrix(py, source_to_target_dcm, "source_to_target_dcm")?,
        ),
    ))
}
/// Return the 3 x 3 rotation from GCRF to LVLH (RSW axes) for a GCRF position (m) and velocity
/// (m/s). The rows are R along the position, S along W x R and W along position x velocity.
#[pyfunction]
fn gcrf_to_lvlh_matrix(
    py: Python<'_>,
    position_gcrf: &Bound<'_, PyAny>,
    velocity_gcrf: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    let result = gcrf_to_lvlh_matrix_native(
        vec3(py, position_gcrf, "position_gcrf")?,
        vec3(py, velocity_gcrf, "velocity_gcrf")?,
    )
    .map_err(PyValueError::new_err)?;
    Ok(pymat(py, &result))
}
fn finite_argument(value: f64, name: &str) -> PyResult<()> {
    if !value.is_finite() {
        return Err(PyValueError::new_err(format!("{name} must be finite")));
    }
    Ok(())
}

/// Return the 3 x 3 rotation from GCRF to ECEF. jd_ut1 and jd_tt are the Julian dates in UT1 and
/// TT, and xp and yp are the polar motion angles in rad.
#[pyfunction]
#[pyo3(signature=(jd_ut1,jd_tt,xp=0.0,yp=0.0))]
fn gcrf_to_ecef_matrix(
    py: Python<'_>,
    jd_ut1: f64,
    jd_tt: f64,
    xp: f64,
    yp: f64,
) -> PyResult<Py<PyAny>> {
    finite_argument(jd_ut1, "jd_ut1")?;
    finite_argument(jd_tt, "jd_tt")?;
    finite_argument(xp, "xp")?;
    finite_argument(yp, "yp")?;
    Ok(pymat(
        py,
        &gcrf_to_ecef_matrix_native(jd_ut1, jd_tt, xp, yp),
    ))
}
/// Return the time derivative (1/s) of the GCRF-to-ECEF rotation matrix. jd_ut1 and jd_tt are the
/// Julian dates in UT1 and TT, and xp and yp are the polar motion angles in rad, taken as constant.
#[pyfunction]
#[pyo3(signature=(jd_ut1,jd_tt,xp=0.0,yp=0.0))]
fn gcrf_to_ecef_matrix_rate(
    py: Python<'_>,
    jd_ut1: f64,
    jd_tt: f64,
    xp: f64,
    yp: f64,
) -> PyResult<Py<PyAny>> {
    finite_argument(jd_ut1, "jd_ut1")?;
    finite_argument(jd_tt, "jd_tt")?;
    finite_argument(xp, "xp")?;
    finite_argument(yp, "yp")?;
    Ok(pymat(
        py,
        &gcrf_to_ecef_matrix_rate_native(jd_ut1, jd_tt, xp, yp),
    ))
}
/// Return the 3 x 3 rotation from ECEF to GCRF, the transpose of gcrf_to_ecef_matrix. jd_ut1 and
/// jd_tt are the Julian dates in UT1 and TT, and xp and yp are the polar motion angles in rad.
#[pyfunction]
#[pyo3(signature=(jd_ut1,jd_tt,xp=0.0,yp=0.0))]
fn ecef_to_gcrf_matrix(
    py: Python<'_>,
    jd_ut1: f64,
    jd_tt: f64,
    xp: f64,
    yp: f64,
) -> PyResult<Py<PyAny>> {
    finite_argument(jd_ut1, "jd_ut1")?;
    finite_argument(jd_tt, "jd_tt")?;
    finite_argument(xp, "xp")?;
    finite_argument(yp, "yp")?;
    Ok(pymat(
        py,
        &ecef_to_gcrf_matrix_native(jd_ut1, jd_tt, xp, yp),
    ))
}
/// Return the 3 x 3 rotation from GCRF to TEME for a Julian date in TT.
#[pyfunction]
fn gcrf_to_teme_matrix(py: Python<'_>, jd_tt: f64) -> PyResult<Py<PyAny>> {
    finite_argument(jd_tt, "jd_tt")?;
    Ok(pymat(py, &gcrf_to_teme_matrix_native(jd_tt)))
}
/// Return the 3 x 3 rotation from TEME to GCRF for a Julian date in TT.
#[pyfunction]
fn teme_to_gcrf_matrix(py: Python<'_>, jd_tt: f64) -> PyResult<Py<PyAny>> {
    finite_argument(jd_tt, "jd_tt")?;
    Ok(pymat(py, &teme_to_gcrf_matrix_native(jd_tt)))
}
/// Return the 3 x 3 rotation from TEME to ECEF for a Julian date in UT1. xp and yp are the polar
/// motion angles in rad.
#[pyfunction]
#[pyo3(signature=(jd_ut1,xp=0.0,yp=0.0))]
fn teme_to_ecef_matrix(py: Python<'_>, jd_ut1: f64, xp: f64, yp: f64) -> PyResult<Py<PyAny>> {
    finite_argument(jd_ut1, "jd_ut1")?;
    finite_argument(xp, "xp")?;
    finite_argument(yp, "yp")?;
    Ok(pymat(py, &teme_to_ecef_matrix_native(jd_ut1, xp, yp)))
}
/// Return the 3 x 3 rotation from ECEF to TEME for a Julian date in UT1. xp and yp are the polar
/// motion angles in rad.
#[pyfunction]
#[pyo3(signature=(jd_ut1,xp=0.0,yp=0.0))]
fn ecef_to_teme_matrix(py: Python<'_>, jd_ut1: f64, xp: f64, yp: f64) -> PyResult<Py<PyAny>> {
    finite_argument(jd_ut1, "jd_ut1")?;
    finite_argument(xp, "xp")?;
    finite_argument(yp, "yp")?;
    Ok(pymat(py, &ecef_to_teme_matrix_native(jd_ut1, xp, yp)))
}
