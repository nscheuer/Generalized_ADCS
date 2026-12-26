use super::super::*;
use super::sentman::{SentmanParameters, Vector3};

fn parameters(
    gas_temperature: f64,
    wall_temperature: f64,
    accommodation: f64,
    molecular_mass_amu: f64,
) -> SentmanParameters {
    SentmanParameters {
        gas_temperature,
        wall_temperature,
        accommodation,
        molecular_mass_amu,
    }
}

fn rows3(py: Python<'_>, x: &Bound<'_, PyAny>, name: &str) -> PyResult<Vec<Vector3>> {
    Ok(rows(py, x, name, 3)?
        .into_iter()
        .map(|v| [v[0], v[1], v[2]])
        .collect())
}

/// Check the Sentman gas-surface parameters and return them as a tuple. Raises ValueError unless
/// all are finite, the gas temperature (K) and the molecular mass (amu) are positive, the wall
/// temperature (K) is not negative and the accommodation coefficient lies between 0 and 1.
#[pyfunction]
pub fn validate_sentman_parameters(
    gas_temperature: f64,
    wall_temperature: f64,
    accommodation: f64,
    molecular_mass_amu: f64,
) -> PyResult<(f64, f64, f64, f64)> {
    parameters(gas_temperature, wall_temperature, accommodation, molecular_mass_amu)
        .validate()
        .map_err(PyValueError::new_err)?;
    Ok((gas_temperature, wall_temperature, accommodation, molecular_mass_amu))
}

/// Return the speed ratio S = speed / sqrt(2 k T / m) for a flow speed (m/s), the free-stream gas
/// temperature T (K) and the mean molecular mass m (amu).
#[pyfunction]
pub fn sentman_speed_ratio(speed: f64, gas_temperature: f64, molecular_mass_amu: f64) -> f64 {
    super::sentman::sentman_speed_ratio(speed, gas_temperature, molecular_mass_amu)
}

/// Return the re-emission speed divided by the flow speed. The arguments are the flow speed (m/s),
/// the wall temperature (K), the energy accommodation coefficient (0 to 1) and the mean molecular
/// mass (amu). Raises ValueError unless speed is positive and finite.
#[pyfunction]
pub fn sentman_reemission_ratio(
    speed: f64,
    wall_temperature: f64,
    accommodation: f64,
    molecular_mass_amu: f64,
) -> PyResult<f64> {
    super::sentman::sentman_reemission_ratio(
        speed,
        wall_temperature,
        accommodation,
        molecular_mass_amu,
    )
    .map_err(pyo3::exceptions::PyValueError::new_err)
}

/// Return the Sentman drag and lift coefficients of every panel as two arrays of length n, each
/// referenced to the area of its own panel. velocity_b is the velocity relative to the atmosphere
/// in body axes (m/s) and normals_b the unit outward panel normals in body axes with shape (n, 3).
/// Temperatures are in K and the molecular mass in amu.
#[pyfunction]
pub fn sentman_drag_coefficients(
    py: Python<'_>,
    velocity_b: &Bound<'_, PyAny>,
    normals_b: &Bound<'_, PyAny>,
    gas_temperature: f64,
    wall_temperature: f64,
    accommodation: f64,
    molecular_mass_amu: f64,
) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
    let velocity = vec3(py, velocity_b, "velocity_b")?;
    let normals = rows3(py, normals_b, "normals_b")?;
    let p = parameters(gas_temperature, wall_temperature, accommodation, molecular_mass_amu);
    let (drag, lift) = super::sentman::sentman_coefficients(velocity, &normals, &p)
        .map_err(PyValueError::new_err)?;
    Ok((
        drag.to_pyarray(py).into_any().unbind(),
        lift.to_pyarray(py).into_any().unbind(),
    ))
}

/// Return the Sentman force on every panel in body axes (N) with shape (n, 3). velocity_b is the
/// velocity relative to the atmosphere in body axes (m/s). The density is in kg/m^3, the panel
/// areas in m^2, the temperatures in K and the molecular mass in amu.
#[pyfunction]
pub fn sentman_face_forces(
    py: Python<'_>,
    velocity_b: &Bound<'_, PyAny>,
    density: f64,
    normals_b: &Bound<'_, PyAny>,
    areas: &Bound<'_, PyAny>,
    gas_temperature: f64,
    wall_temperature: f64,
    accommodation: f64,
    molecular_mass_amu: f64,
) -> PyResult<Py<PyAny>> {
    let velocity = vec3(py, velocity_b, "velocity_b")?;
    let normals = rows3(py, normals_b, "normals_b")?;
    let areas = vals(py, areas, "areas")?;
    let p = parameters(
        gas_temperature,
        wall_temperature,
        accommodation,
        molecular_mass_amu,
    );
    let forces = super::sentman::sentman_face_forces(velocity, density, &normals, &areas, &p)
        .map_err(PyValueError::new_err)?;
    let count = forces.len();
    let flat: Vec<f64> = forces.into_iter().flatten().collect();
    Ok(flat.to_pyarray(py).reshape([count, 3])?.into_any().unbind())
}

/// Return the Sentman free-molecular aerodynamic force in inertial coordinates (N). The arguments
/// are the velocity relative to the atmosphere in inertial coordinates (m/s), the scalar-first
/// quaternion from inertial to body axes, the atmospheric mass density (kg/m^3), the unit outward
/// panel normals in body axes with shape (n, 3), the panel areas (m^2), the gas and wall
/// temperatures (K), the energy accommodation coefficient (0 to 1) and the mean molecular mass
/// (amu).
#[pyfunction]
pub fn sentman_drag_force(
    py: Python<'_>,
    velocity_relative_i: &Bound<'_, PyAny>,
    q_b_from_i: &Bound<'_, PyAny>,
    density: f64,
    normals_b: &Bound<'_, PyAny>,
    areas: &Bound<'_, PyAny>,
    gas_temperature: f64,
    wall_temperature: f64,
    accommodation: f64,
    molecular_mass_amu: f64,
) -> PyResult<Py<PyAny>> {
    let velocity = vec3(py, velocity_relative_i, "velocity")?;
    let q = quat(py, q_b_from_i)?;
    let normals = rows3(py, normals_b, "normals_b")?;
    let areas = vals(py, areas, "areas")?;
    let p = parameters(
        gas_temperature,
        wall_temperature,
        accommodation,
        molecular_mass_amu,
    );
    let (force, _) = super::sentman::sentman_drag(velocity, q, density, &normals, None, &areas, &p)
        .map_err(PyValueError::new_err)?;
    Ok(out(py, force))
}

/// Return the Sentman free-molecular aerodynamic torque about the center of mass in body axes (N
/// m). The arguments are those of sentman_drag_force plus arms_b, the panel centers of pressure
/// relative to the center of mass in body axes (m) with shape (n, 3).
#[pyfunction]
pub fn sentman_drag_torque(
    py: Python<'_>,
    velocity_relative_i: &Bound<'_, PyAny>,
    q_b_from_i: &Bound<'_, PyAny>,
    density: f64,
    normals_b: &Bound<'_, PyAny>,
    arms_b: &Bound<'_, PyAny>,
    areas: &Bound<'_, PyAny>,
    gas_temperature: f64,
    wall_temperature: f64,
    accommodation: f64,
    molecular_mass_amu: f64,
) -> PyResult<Py<PyAny>> {
    let velocity = vec3(py, velocity_relative_i, "velocity")?;
    let q = quat(py, q_b_from_i)?;
    let normals = rows3(py, normals_b, "normals_b")?;
    let arms = rows3(py, arms_b, "arms_b")?;
    let areas = vals(py, areas, "areas")?;
    let p = parameters(
        gas_temperature,
        wall_temperature,
        accommodation,
        molecular_mass_amu,
    );
    let (_, torque) =
        super::sentman::sentman_drag(velocity, q, density, &normals, Some(&arms), &areas, &p)
            .map_err(PyValueError::new_err)?;
    Ok(out(py, torque))
}
