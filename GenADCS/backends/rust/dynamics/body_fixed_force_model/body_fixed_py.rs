/// Return the force in inertial coordinates (N) and its torque in body axes (N m) for a force fixed
/// in the body. q_b_from_i is the scalar-first quaternion from inertial to body axes, force_b the
/// nominal force in body axes (N) and arm_b the point of application relative to the center of mass
/// in body axes (m). noise_factor_b is a 3 x 3 factor of the force noise covariance (N): it
/// multiplies three standard normals drawn for plant step tick from Philox stream stream. The
/// optional profile rows (mean, lower bound, upper bound) shift and clip the noise.
#[pyfunction]
#[pyo3(signature = (q_b_from_i, force_b, arm_b, noise_factor_b, seed, tick, stream = DISTURBANCE_STREAM, profile = None))]
pub fn body_fixed_force(
    py: Python<'_>,
    q_b_from_i: &Bound<'_, PyAny>,
    force_b: &Bound<'_, PyAny>,
    arm_b: &Bound<'_, PyAny>,
    noise_factor_b: &Bound<'_, PyAny>,
    seed: u64,
    tick: u64,
    stream: u32,
    profile: Option<Profile>,
) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
    let q = quat(py, q_b_from_i)?;
    let force = vec3(py, force_b, "force_b")?;
    let arm = vec3(py, arm_b, "arm_b")?;
    let factor = mat3(py, noise_factor_b, "noise_factor_b")?;
    let body = body_load(force, factor, seed, tick, stream, profile.as_ref());
    let (force_i, torque_b) = body_fixed_force_model::force_and_torque(q, body, arm);
    Ok((out(py, force_i), out(py, torque_b)))
}
