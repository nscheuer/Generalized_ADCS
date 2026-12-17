use crate::constant_torque_model::DISTURBANCE_STREAM;
use crate::body_disturbances::{body_load, Profile};

#[pyfunction]
#[pyo3(signature = (torque_b, noise_factor_b, seed, tick, stream = DISTURBANCE_STREAM, profile = None))]
pub fn constant_torque(
    py: Python<'_>,
    torque_b: &PyAny,
    noise_factor_b: &PyAny,
    seed: u64,
    tick: u64,
    stream: u32,
    profile: Option<Profile>,
) -> PyResult<PyObject> {
    let torque = vec3(py, torque_b, "torque_b")?;
    let factor = mat3(py, noise_factor_b, "noise_factor_b")?;
    Ok(out(py, body_load(torque, factor, seed, tick, stream, profile.as_ref())))
}
