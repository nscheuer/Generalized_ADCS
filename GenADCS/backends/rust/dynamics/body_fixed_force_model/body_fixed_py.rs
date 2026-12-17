#[pyfunction]
#[pyo3(signature = (q_b_from_i, force_b, arm_b, noise_factor_b, seed, tick, stream = DISTURBANCE_STREAM, profile = None))]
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
    profile: Option<Profile>,
) -> PyResult<(PyObject, PyObject)> {
    let q = quat(py, q_b_from_i)?;
    let force = vec3(py, force_b, "force_b")?;
    let arm = vec3(py, arm_b, "arm_b")?;
    let factor = mat3(py, noise_factor_b, "noise_factor_b")?;
    let body = body_load(force, factor, seed, tick, stream, profile.as_ref());
    let (force_i, torque_b) = body_fixed_force_model::force_and_torque(q, body, arm);
    Ok((out(py, force_i), out(py, torque_b)))
}
