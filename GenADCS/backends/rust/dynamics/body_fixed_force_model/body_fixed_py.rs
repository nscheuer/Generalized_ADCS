use crate::body_fixed_force_model::body_fixed_force as body_fixed_native_force;

#[pyfunction]
#[pyo3(signature = (q_b_from_i, force_b, arm_b, noise_factor_b, seed, tick, stream = crate::constant_torque_model::DISTURBANCE_STREAM))]
#[allow(clippy::too_many_arguments)]
pub fn body_fixed_force(
    py: Python<'_>,
    q_b_from_i: &PyAny,
    force_b: &PyAny,
    arm_b: &PyAny,
    noise_factor_b: &PyAny,
    seed: u64,
    tick: u64,
    stream: u32,
) -> PyResult<(PyObject, PyObject)> {
    let q = quat(py, q_b_from_i)?;
    let force = vec3(py, force_b, "force_b")?;
    let arm = vec3(py, arm_b, "arm_b")?;
    let factor = mat3(py, noise_factor_b, "noise_factor_b")?;
    let (force_i, torque_b) = body_fixed_native_force(q, force, arm, factor, seed, tick, stream);
    Ok((out(py, force_i), out(py, torque_b)))
}
