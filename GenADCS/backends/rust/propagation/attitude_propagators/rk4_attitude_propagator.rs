use super::super::{derivative_vec, normalize_q, project_wheel_momentum, Runtime};

fn separate_add_scaled(y: &[f64], k: &[f64], scale: f64) -> Vec<f64> {
    y.iter().zip(k).map(|(a, b)| a + scale * b).collect()
}

fn attitude_derivative(y: &[f64], jd: f64, runtime: &Runtime) -> Result<Vec<f64>, String> {
    let mut derivative = derivative_vec(y, jd, runtime)?;
    // The attitude step does not integrate the orbit; each stage is handed one.
    derivative[7..13].fill(0.0);
    Ok(derivative)
}

/// One RK4 attitude step with the orbit frozen at `y`.
pub(crate) fn attitude_rk4(
    y: &[f64],
    jd: f64,
    dt: f64,
    runtime: &Runtime,
) -> Result<Vec<f64>, String> {
    let expected = runtime.state_len();
    if y.len() != expected {
        return Err(format!("coupled state must contain {expected} values"));
    }
    let position = [y[7], y[8], y[9]];
    let velocity = [y[10], y[11], y[12]];
    attitude_rk4_on_orbit(y, jd, dt, runtime, position, velocity, position, velocity)
}

/// One RK4 attitude step with the orbit given at the stage times: stage 1
/// uses the orbit in `y`, stages 2 and 3 the orbit at `dt / 2` and stage 4
/// the orbit at `dt`. The result keeps the orbit of `y`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn attitude_rk4_on_orbit(
    y: &[f64],
    jd: f64,
    dt: f64,
    runtime: &Runtime,
    mid_position: [f64; 3],
    mid_velocity: [f64; 3],
    end_position: [f64; 3],
    end_velocity: [f64; 3],
) -> Result<Vec<f64>, String> {
    // The first derivative call rejects a state of the wrong length.
    let k1 = attitude_derivative(y, jd, runtime)?;
    let mut stage = separate_add_scaled(y, &k1, dt * 0.5);
    stage[7..10].copy_from_slice(&mid_position);
    stage[10..13].copy_from_slice(&mid_velocity);
    let k2 = attitude_derivative(&stage, jd + dt * 0.5 / 86400.0, runtime)?;
    stage = separate_add_scaled(y, &k2, dt * 0.5);
    stage[7..10].copy_from_slice(&mid_position);
    stage[10..13].copy_from_slice(&mid_velocity);
    let k3 = attitude_derivative(&stage, jd + dt * 0.5 / 86400.0, runtime)?;
    stage = separate_add_scaled(y, &k3, dt);
    stage[7..10].copy_from_slice(&end_position);
    stage[10..13].copy_from_slice(&end_velocity);
    let k4 = attitude_derivative(&stage, jd + dt / 86400.0, runtime)?;
    let mut result: Vec<f64> = (0..y.len())
        .map(|i| y[i] + dt * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]) / 6.0)
        .collect();
    normalize_q(&mut result)?;
    if !runtime.wheel_commands.is_empty() {
        project_wheel_momentum(&mut result, runtime)?;
    }
    Ok(result)
}
