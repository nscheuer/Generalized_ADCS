use crate::constant_torque_model::DISTURBANCE_STREAM;
use crate::body_disturbances::{body_load, Profile};

/// Return the torque in body axes (N m) for plant step tick: torque_b plus a noise sample.
/// noise_factor_b is a 3 x 3 factor of the torque noise covariance (N m): it multiplies three
/// standard normals drawn for tick from Philox stream stream. The optional profile rows (mean,
/// lower bound, upper bound) shift and clip the noise. A zero noise_factor_b returns torque_b
/// without a draw.
#[pyfunction]
#[pyo3(signature = (torque_b, noise_factor_b, seed, tick, stream = DISTURBANCE_STREAM, profile = None))]
pub fn constant_torque(
    py: Python<'_>,
    torque_b: &Bound<'_, PyAny>,
    noise_factor_b: &Bound<'_, PyAny>,
    seed: u64,
    tick: u64,
    stream: u32,
    profile: Option<Profile>,
) -> PyResult<Py<PyAny>> {
    let torque = vec3(py, torque_b, "torque_b")?;
    let factor = mat3(py, noise_factor_b, "noise_factor_b")?;
    Ok(out(py, body_load(torque, factor, seed, tick, stream, profile.as_ref())))
}
