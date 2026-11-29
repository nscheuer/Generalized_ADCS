fn add_scaled(y: &[f64], k: &[f64], s: f64) -> Vec<f64> {
    y.iter().zip(k).map(|(yi, ki)| yi + s * ki).collect()
}
/// Advance coupled 6-DOF state by one fixed RK4 step.
pub fn rk4_vec(y: &[f64], jd: f64, dt: f64, p: &Runtime) -> Result<Vec<f64>, String> {
    let k1 = derivative_vec(y, jd, p)?;
    let k2 = derivative_vec(&add_scaled(y, &k1, dt * 0.5), jd + dt * 0.5 / 86400., p)?;
    let k3 = derivative_vec(&add_scaled(y, &k2, dt * 0.5), jd + dt * 0.5 / 86400., p)?;
    let k4 = derivative_vec(&add_scaled(y, &k3, dt), jd + dt / 86400., p)?;
    let mut out: Vec<f64> = (0..y.len())
        .map(|i| y[i] + dt * (k1[i] + 2. * k2[i] + 2. * k3[i] + k4[i]) / 6.)
        .collect();
    normalize_q(&mut out)?;
    if !p.wheel_commands.is_empty() {
        project_wheel_momentum(&mut out, p)?;
    }
    Ok(out)
}
