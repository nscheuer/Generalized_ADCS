use crate::srp_model::{
    projected_area_srp_force as native_force,
    projected_area_srp_torque as srp_native_torque,
};

fn vectors3(rows: Vec<Vec<f64>>, name: &str) -> PyResult<Vec<Vector3>> {
    rows.into_iter()
        .map(|row| {
            row.try_into()
                .map_err(|_| PyValueError::new_err(format!("{name} must have 3 columns")))
        })
        .collect()
}

/// Return the solar radiation pressure force in inertial coordinates (N), summed over flat panels.
/// position_i and sun_position_i are the spacecraft and Sun positions from the same origin in
/// inertial coordinates (m) and q_b_from_i the scalar-first quaternion from inertial to body axes.
/// normals_b holds the unit outward panel normals in body axes with shape (n, 3), areas the panel
/// areas (m^2) and optical_coefficients the (specular, diffuse, absorptive) fractions of every
/// panel with shape (n, 3). illumination is the lit fraction of the Sun from 0 (eclipse) to 1. The
/// pressure is 1361 W/m^2 divided by the speed of light at 1 au and scales with the inverse square
/// of the distance to the Sun.
#[pyfunction]
#[pyo3(signature=(position_i,sun_position_i,q_b_from_i,normals_b,areas,optical_coefficients,illumination=1.0))]
pub fn projected_area_srp_force(
    py: Python<'_>,
    position_i: &Bound<'_, PyAny>,
    sun_position_i: &Bound<'_, PyAny>,
    q_b_from_i: &Bound<'_, PyAny>,
    normals_b: &Bound<'_, PyAny>,
    areas: &Bound<'_, PyAny>,
    optical_coefficients: &Bound<'_, PyAny>,
    illumination: f64,
) -> PyResult<Py<PyAny>> {
    let position = vec3(py, position_i, "position_i")?;
    let sun = vec3(py, sun_position_i, "sun_position_i")?;
    let quaternion = quat(py, q_b_from_i)?;
    let normals = vectors3(rows(py, normals_b, "normals_b", 3)?, "normals_b")?;
    let areas = vals(py, areas, "areas")?;
    let optical = vectors3(
        rows(py, optical_coefficients, "optical_coefficients", 3)?,
        "optical_coefficients",
    )?;
    let force = native_force(
        position,
        sun,
        quaternion,
        &normals,
        &areas,
        &optical,
        illumination,
    )
    .map_err(PyValueError::new_err)?;
    Ok(out(py, force))
}

/// Return the solar radiation pressure torque about the center of mass in body axes (N m), summed
/// over flat panels. The arguments are those of projected_area_srp_force plus arms_b, the panel
/// centers of pressure relative to the center of mass in body axes (m) with shape (n, 3).
#[pyfunction]
#[pyo3(signature=(position_i,sun_position_i,q_b_from_i,normals_b,arms_b,areas,optical_coefficients,illumination=1.0))]
pub fn projected_area_srp_torque(
    py: Python<'_>,
    position_i: &Bound<'_, PyAny>,
    sun_position_i: &Bound<'_, PyAny>,
    q_b_from_i: &Bound<'_, PyAny>,
    normals_b: &Bound<'_, PyAny>,
    arms_b: &Bound<'_, PyAny>,
    areas: &Bound<'_, PyAny>,
    optical_coefficients: &Bound<'_, PyAny>,
    illumination: f64,
) -> PyResult<Py<PyAny>> {
    let position = vec3(py, position_i, "position_i")?;
    let sun = vec3(py, sun_position_i, "sun_position_i")?;
    let quaternion = quat(py, q_b_from_i)?;
    let normals = vectors3(rows(py, normals_b, "normals_b", 3)?, "normals_b")?;
    let arms = vectors3(rows(py, arms_b, "arms_b", 3)?, "arms_b")?;
    let areas = vals(py, areas, "areas")?;
    let optical = vectors3(
        rows(py, optical_coefficients, "optical_coefficients", 3)?,
        "optical_coefficients",
    )?;
    let torque = srp_native_torque(
        position,
        sun,
        quaternion,
        &normals,
        &arms,
        &areas,
        &optical,
        illumination,
    )
    .map_err(PyValueError::new_err)?;
    Ok(out(py, torque))
}
