/// Stage storage for `rk4_into`, kept between steps so that a step does not allocate.
pub struct Rk4Workspace {
    k1: Vec<f64>,
    k2: Vec<f64>,
    k3: Vec<f64>,
    k4: Vec<f64>,
    trial: Vec<f64>,
}

impl Rk4Workspace {
    pub fn new(n: usize) -> Self {
        Self {
            k1: vec![0.; n],
            k2: vec![0.; n],
            k3: vec![0.; n],
            k4: vec![0.; n],
            trial: vec![0.; n],
        }
    }
}

fn add_scaled(y: &[f64], k: &[f64], s: f64, out: &mut [f64]) {
    for i in 0..y.len() {
        out[i] = y[i] + s * k[i];
    }
}

/// Advance the coupled 6-DOF state `y` in place by one fixed RK4 step.
///
/// `y` is unchanged if the step fails.
pub fn rk4_into(
    y: &mut [f64],
    jd: f64,
    dt: f64,
    p: &Runtime,
    w: &mut Rk4Workspace,
) -> Result<(), String> {
    // The first derivative call rejects a state of the wrong length.
    derivative_into(y, jd, p, &mut w.k1)?;
    add_scaled(y, &w.k1, dt * 0.5, &mut w.trial);
    derivative_into(&w.trial, jd + dt * 0.5 / 86400., p, &mut w.k2)?;
    add_scaled(y, &w.k2, dt * 0.5, &mut w.trial);
    derivative_into(&w.trial, jd + dt * 0.5 / 86400., p, &mut w.k3)?;
    add_scaled(y, &w.k3, dt, &mut w.trial);
    derivative_into(&w.trial, jd + dt / 86400., p, &mut w.k4)?;
    for i in 0..y.len() {
        w.trial[i] = y[i] + dt * (w.k1[i] + 2. * w.k2[i] + 2. * w.k3[i] + w.k4[i]) / 6.;
    }
    normalize_q(&mut w.trial)?;
    if !p.wheel_commands.is_empty() {
        project_wheel_momentum(&mut w.trial, p)?;
    }
    y.copy_from_slice(&w.trial);
    Ok(())
}

/// Advance coupled 6-DOF state by one fixed RK4 step.
pub fn rk4_vec(y: &[f64], jd: f64, dt: f64, p: &Runtime) -> Result<Vec<f64>, String> {
    let mut out = y.to_vec();
    rk4_into(&mut out, jd, dt, p, &mut Rk4Workspace::new(y.len()))?;
    Ok(out)
}
