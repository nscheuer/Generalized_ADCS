use crate::residual_dipole_model::static_residual_dipole_torque as residual_native_torque;

/// Return the torque of a residual magnetic dipole in body axes (N m): the cross product of the
/// dipole and the magnetic field. The arguments are the dipole in body axes (A m^2), the magnetic
/// field in inertial coordinates (tesla) and the scalar-first quaternion from inertial to body
/// axes.
#[pyfunction]
pub fn static_residual_dipole_torque(
    py: Python<'_>,
    dipole_b: &Bound<'_, PyAny>,
    magnetic_field_i: &Bound<'_, PyAny>,
    q_b_from_i: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    let dipole = vec3(py, dipole_b, "dipole_b")?;
    let field = vec3(py, magnetic_field_i, "field_i")?;
    let quaternion = quat(py, q_b_from_i)?;
    let torque = residual_native_torque(dipole, field, quaternion)
        .map_err(PyValueError::new_err)?;
    Ok(out(py, torque))
}
