/// Return the time derivative (1/s) of the attitude quaternion, scalar-first from inertial to body
/// axes, for the body angular velocity relative to the inertial frame in body axes (rad/s).
#[pyfunction]
fn quaternion_derivative(py: Python<'_>, q: &PyAny, w: &PyAny) -> PyResult<PyObject> {
    pyvec(
        py,
        quaternion_derivative_native(
            fixed::<4>(py, q, "q")?,
            fixed::<3>(py, w, "angular_velocity")?,
        ),
    )
}
/// Return the 4 x 3 matrix G with dq/dt = G w for the attitude quaternion q, scalar-first from
/// inertial to body axes, and the body angular velocity w in body axes (rad/s).
#[pyfunction]
fn quaternion_rate_matrix(py: Python<'_>, q: &PyAny) -> PyResult<PyObject> {
    pyvec(py, quaternion_rate_matrix_native(fixed::<4>(py, q, "q")?))
}
/// Return the body angular velocity relative to the inertial frame in body axes (rad/s) from the
/// attitude quaternion, scalar-first from inertial to body axes, and its time derivative (1/s).
#[pyfunction]
fn angular_velocity_from_quaternion_derivative(
    py: Python<'_>,
    q: &PyAny,
    qd: &PyAny,
) -> PyResult<PyObject> {
    pyvec(
        py,
        angular_velocity_from_quaternion_derivative_native(
            fixed::<4>(py, q, "q")?,
            fixed::<4>(py, qd, "qdot")?,
        ),
    )
}
/// Return the 4 x 4 Jacobian of q / norm(q) with respect to q. Raises ValueError for a zero
/// quaternion.
#[pyfunction]
fn quaternion_normalization_jacobian(py: Python<'_>, q: &PyAny) -> PyResult<PyObject> {
    let result = quaternion_normalization_jacobian_native(fixed::<4>(py, q, "quaternion")?)
        .map_err(PyValueError::new_err)?;
    pyvec(py, result)
}
/// Return the 3 x 4 Jacobian of the rotated vector R(q) v with respect to the four components of
/// the scalar-first quaternion q, for a 3-vector v in inertial coordinates.
#[pyfunction]
fn rotated_vector_quaternion_jacobian(py: Python<'_>, q: &PyAny, v: &PyAny) -> PyResult<PyObject> {
    pyvec(
        py,
        rotated_vector_quaternion_jacobian_native(
            fixed::<4>(py, q, "q")?,
            fixed::<3>(py, v, "vector")?,
        ),
    )
}
/// Return the 3-2-1 Euler angles (roll, pitch, yaw) in rad of the body relative to the inertial
/// frame from the scalar-first quaternion from inertial to body axes. Pitch lies between -pi/2 and
/// pi/2.
#[pyfunction]
fn quaternion_to_euler321(py: Python<'_>, q: &PyAny) -> PyResult<PyObject> {
    pyvec(py, quaternion_to_euler321_native(fixed::<4>(py, q, "q")?))
}
