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

fn rows3(py: Python<'_>, x: &PyAny, name: &str) -> PyResult<Vec<Vector3>> {
    Ok(rows(py, x, name, 3)?
        .into_iter()
        .map(|v| [v[0], v[1], v[2]])
        .collect())
}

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

#[pyfunction]
pub fn sentman_speed_ratio(speed: f64, gas_temperature: f64, molecular_mass_amu: f64) -> f64 {
    super::sentman::sentman_speed_ratio(speed, gas_temperature, molecular_mass_amu)
}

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

#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn sentman_drag_coefficients(
    py: Python<'_>,
    velocity_b: &PyAny,
    normals_b: &PyAny,
    gas_temperature: f64,
    wall_temperature: f64,
    accommodation: f64,
    molecular_mass_amu: f64,
) -> PyResult<(PyObject, PyObject)> {
    let velocity = vec3(py, velocity_b, "velocity_b")?;
    let normals = rows3(py, normals_b, "normals_b")?;
    let p = parameters(gas_temperature, wall_temperature, accommodation, molecular_mass_amu);
    let (drag, lift) = super::sentman::sentman_coefficients(velocity, &normals, &p)
        .map_err(PyValueError::new_err)?;
    Ok((
        drag.to_pyarray(py).into_py(py),
        lift.to_pyarray(py).into_py(py),
    ))
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn sentman_face_forces(
    py: Python<'_>,
    velocity_b: &PyAny,
    density_kg_m3: f64,
    normals_b: &PyAny,
    areas_m2: &PyAny,
    gas_temperature: f64,
    wall_temperature: f64,
    accommodation: f64,
    molecular_mass_amu: f64,
) -> PyResult<PyObject> {
    let velocity = vec3(py, velocity_b, "velocity_b")?;
    let normals = rows3(py, normals_b, "normals_b")?;
    let areas = vals(py, areas_m2, "areas")?;
    let p = parameters(gas_temperature, wall_temperature, accommodation, molecular_mass_amu);
    let forces =
        super::sentman::sentman_face_forces(velocity, density_kg_m3, &normals, &areas, &p)
            .map_err(PyValueError::new_err)?;
    let count = forces.len();
    let flat: Vec<f64> = forces.into_iter().flatten().collect();
    Ok(flat.to_pyarray(py).reshape([count, 3])?.into_py(py))
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn sentman_drag_force(
    py: Python<'_>,
    relative_velocity_i: &PyAny,
    q_b_from_i: &PyAny,
    density_kg_m3: f64,
    normals_b: &PyAny,
    areas_m2: &PyAny,
    gas_temperature: f64,
    wall_temperature: f64,
    accommodation: f64,
    molecular_mass_amu: f64,
) -> PyResult<PyObject> {
    let velocity = vec3(py, relative_velocity_i, "velocity")?;
    let q = quat(py, q_b_from_i)?;
    let normals = rows3(py, normals_b, "normals_b")?;
    let areas = vals(py, areas_m2, "areas")?;
    let p = parameters(gas_temperature, wall_temperature, accommodation, molecular_mass_amu);
    let (force, _) =
        super::sentman::sentman_drag(velocity, q, density_kg_m3, &normals, None, &areas, &p)
            .map_err(PyValueError::new_err)?;
    Ok(out(py, force))
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn sentman_drag_torque(
    py: Python<'_>,
    relative_velocity_i: &PyAny,
    q_b_from_i: &PyAny,
    density_kg_m3: f64,
    normals_b: &PyAny,
    arms_b: &PyAny,
    areas_m2: &PyAny,
    gas_temperature: f64,
    wall_temperature: f64,
    accommodation: f64,
    molecular_mass_amu: f64,
) -> PyResult<PyObject> {
    let velocity = vec3(py, relative_velocity_i, "velocity")?;
    let q = quat(py, q_b_from_i)?;
    let normals = rows3(py, normals_b, "normals_b")?;
    let arms = rows3(py, arms_b, "arms_b")?;
    let areas = vals(py, areas_m2, "areas")?;
    let p = parameters(gas_temperature, wall_temperature, accommodation, molecular_mass_amu);
    let (_, torque) = super::sentman::sentman_drag(
        velocity,
        q,
        density_kg_m3,
        &normals,
        Some(&arms),
        &areas,
        &p,
    )
    .map_err(PyValueError::new_err)?;
    Ok(out(py, torque))
}
