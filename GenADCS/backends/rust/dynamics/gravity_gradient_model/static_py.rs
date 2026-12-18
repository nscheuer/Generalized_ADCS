use super::super::*;

/// Return the gravity-gradient torque in body axes (N m): 3 mu / r^3 times the cross product of the
/// unit position and the inertia times the unit position, in body axes. The arguments are the
/// inertial position from the center of the central body (m), the scalar-first quaternion from
/// inertial to body axes, the 3 x 3 inertia tensor in body axes (kg m^2) and the gravitational
/// parameter of the central body (m^3/s^2).
#[pyfunction]
pub fn static_gravity_gradient_torque(
    py: Python<'_>,
    position_i: &PyAny,
    q_b_from_i: &PyAny,
    inertia_b: &PyAny,
    gravitational_parameter: f64,
) -> PyResult<PyObject> {
    let p = vec3(py, position_i, "position_i")?;
    let q = quat(py, q_b_from_i)?;
    let inertia = mat3(py, inertia_b, "inertia_b")?;
    let torque =
        super::static_model::static_gravity_gradient_torque(p, q, inertia, gravitational_parameter)
            .map_err(PyValueError::new_err)?;
    Ok(out(py, torque))
}
