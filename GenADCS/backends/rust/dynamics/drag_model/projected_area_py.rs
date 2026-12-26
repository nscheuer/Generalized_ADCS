use super::super::*;

/// Return the aerodynamic drag force in inertial coordinates (N), summed over flat panels. The
/// arguments are the velocity relative to the atmosphere in inertial coordinates (m/s), the
/// scalar-first quaternion from inertial to body axes, the atmospheric mass density (kg/m^3), the
/// unit outward panel normals in body axes with shape (n, 3), the panel areas (m^2) and the panel
/// drag coefficients.
#[pyfunction]
pub fn projected_area_drag_force(
    py: Python<'_>,
    velocity_relative_i: &Bound<'_, PyAny>,
    q_b_from_i: &Bound<'_, PyAny>,
    density: f64,
    normals_b: &Bound<'_, PyAny>,
    areas: &Bound<'_, PyAny>,
    drag_coefficients: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    let velocity = vec3(py, velocity_relative_i, "velocity")?;
    let q = quat(py, q_b_from_i)?;
    let normals = rows(py, normals_b, "normals_b", 3)?
        .into_iter()
        .map(|v| [v[0], v[1], v[2]])
        .collect::<Vec<_>>();
    let areas = vals(py, areas, "areas")?;
    let cd = vals(py, drag_coefficients, "drag_coefficients")?;
    let (force, _) = super::projected_area::projected_area_drag(
        velocity, q, density, &normals, None, &areas, &cd,
    )
    .map_err(PyValueError::new_err)?;
    Ok(out(py, force))
}

/// Return the aerodynamic drag torque about the center of mass in body axes (N m), summed over flat
/// panels. The arguments are those of projected_area_drag_force plus arms_b, the panel centers of
/// pressure relative to the center of mass in body axes (m) with shape (n, 3).
#[pyfunction]
pub fn projected_area_drag_torque(
    py: Python<'_>,
    velocity_relative_i: &Bound<'_, PyAny>,
    q_b_from_i: &Bound<'_, PyAny>,
    density: f64,
    normals_b: &Bound<'_, PyAny>,
    arms_b: &Bound<'_, PyAny>,
    areas: &Bound<'_, PyAny>,
    drag_coefficients: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    let velocity = vec3(py, velocity_relative_i, "velocity")?;
    let q = quat(py, q_b_from_i)?;
    let normals = rows(py, normals_b, "normals_b", 3)?
        .into_iter()
        .map(|v| [v[0], v[1], v[2]])
        .collect::<Vec<_>>();
    let arms = rows(py, arms_b, "arms_b", 3)?
        .into_iter()
        .map(|v| [v[0], v[1], v[2]])
        .collect::<Vec<_>>();
    let areas = vals(py, areas, "areas")?;
    let cd = vals(py, drag_coefficients, "drag_coefficients")?;
    let (_, torque) = super::projected_area::projected_area_drag(
        velocity,
        q,
        density,
        &normals,
        Some(&arms),
        &areas,
        &cd,
    )
    .map_err(PyValueError::new_err)?;
    Ok(out(py, torque))
}
