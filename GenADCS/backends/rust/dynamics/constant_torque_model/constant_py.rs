use crate::constant_torque_model::{
    constant_torque as constant_native_torque, DISTURBANCE_STREAM,
};

#[pyfunction]
#[pyo3(signature = (torque_b, noise_factor_b, seed, tick, stream = DISTURBANCE_STREAM))]
pub fn constant_torque(
    py: Python<'_>,
    torque_b: &PyAny,
    noise_factor_b: &PyAny,
    seed: u64,
    tick: u64,
    stream: u32,
) -> PyResult<PyObject> {
    let torque = vec3(py, torque_b, "torque_b")?;
    let factor = mat3(py, noise_factor_b, "noise_factor_b")?;
    Ok(out(py, constant_native_torque(torque, factor, seed, tick, stream)))
}
