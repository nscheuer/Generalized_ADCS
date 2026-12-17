// Rotational dynamics in body axes: rad/s, N·m, kg·m² and N·m·s.
// See docs/source/CONVENTIONS.md.
/// Relative spin momentum rate for each wheel. Motor torque acts on the
/// rotor, opposite to the reaction torque command on the body.
pub fn relative_wheel_momentum_derivative_native(
    motor_torque: &[f64],
    alpha: [f64; 3],
    axes: &[[f64; 3]],
    wheel_inertias: &[f64],
) -> Result<Vec<f64>, &'static str> {
    if motor_torque.len() != axes.len() || wheel_inertias.len() != axes.len() {
        return Err("expected one torque, axis and inertia per wheel");
    }
    if motor_torque
        .iter()
        .chain(&alpha)
        .chain(axes.iter().flatten())
        .any(|v| !v.is_finite())
        || wheel_inertias.iter().any(|v| !v.is_finite() || *v <= 0.0)
    {
        return Err("wheel inputs must be finite and wheel inertias positive");
    }
    Ok(motor_torque
        .iter()
        .zip(axes)
        .zip(wheel_inertias)
        .map(|((tau, axis), inertia)| tau - inertia * dot(axis, &alpha))
        .collect())
}

/// Deprecated unit-inertia form. Use relative_wheel_momentum_derivative_native.
pub fn wheel_momentum_derivative_native(
    torque: &[f64],
    alpha: [f64; 3],
    axes: &[[f64; 3]],
) -> Result<Vec<f64>, &'static str> {
    if torque.len() != axes.len() {
        return Err("wheel_axes row count must match wheel_torque size");
    }
    Ok(torque
        .iter()
        .zip(axes)
        .map(|(tau, axis)| tau - dot(axis, &alpha))
        .collect())
}

/// Solve the 3x3 linear system `inertia * x = rhs`.
pub fn solve3_native(inertia: M, rhs: [f64; 3]) -> Result<[f64; 3], &'static str> {
    let rhs = SVector::<f64, 3>::from_row_slice(&rhs);
    let solution = inertia
        .full_piv_lu()
        .solve(&rhs)
        .ok_or("inertia matrix must be invertible")?;
    Ok([solution[0], solution[1], solution[2]])
}

/// Compute rigid-body angular acceleration from Euler's rotational equations.
pub fn rigid_body_angular_acceleration_native(
    w: [f64; 3],
    torque: [f64; 3],
    inertia: M,
) -> Result<[f64; 3], &'static str> {
    let omega = SVector::<f64, 3>::from_row_slice(&w);
    let torque = SVector::<f64, 3>::from_row_slice(&torque);
    let rhs = omega.cross(&(inertia * omega));
    solve3_native(inertia, (torque - rhs).into())
}

/// Supply absolute axial rotor momenta, effective bus inertia and the sum
/// of external torque and wheel reaction torque on the body.
pub fn wheel_coupled_angular_acceleration_native(
    w: [f64; 3],
    h: &[f64],
    axes: &[[f64; 3]],
    torque: [f64; 3],
    inertia: M,
) -> Result<[f64; 3], &'static str> {
    if h.len() != axes.len() {
        return Err("wheel_axes row count must match wheel_momentum size");
    }
    let omega = SVector::<f64, 3>::from_row_slice(&w);
    let mut total = inertia * omega;
    for (momentum, axis) in h.iter().zip(axes) {
        total += SVector::<f64, 3>::from_row_slice(axis) * *momentum;
    }
    let torque = SVector::<f64, 3>::from_row_slice(&torque);
    solve3_native(inertia, (torque - omega.cross(&total)).into())
}
