/// Stage storage for `rk4_into`, kept between steps so that a step does not allocate.
pub struct Rk4Workspace {
    k1: Vec<f64>,
    k2: Vec<f64>,
    k3: Vec<f64>,
    k4: Vec<f64>,
    trial: Vec<f64>,
    // Keep partial steps private until the complete step succeeds.
    accepted: Vec<f64>,
}

impl Rk4Workspace {
    pub fn new(n: usize) -> Self {
        Self {
            k1: vec![0.; n],
            k2: vec![0.; n],
            k3: vec![0.; n],
            k4: vec![0.; n],
            trial: vec![0.; n],
            accepted: if n > 13 { vec![0.; n] } else { Vec::new() },
        }
    }
}

fn add_scaled(y: &[f64], k: &[f64], s: f64, out: &mut [f64]) {
    for i in 0..y.len() {
        out[i] = y[i] + s * k[i];
    }
}

// A candidate across a stop estimates the first event time. Retrying a
// shortened step accounts for wheel rates that change over the interval.
// Snap only when approaching a stop, conserving body plus rotor momentum.
fn wheel_step_fraction(start: &[f64], trial: &mut [f64], p: &Runtime) -> Result<f64, String> {
    let mut fraction: f64 = 1.0;
    let mut moved = [0.0; 3];
    for (i, &limit) in p.wheel_max_momentum.iter().enumerate() {
        let h = trial[BASE_SIZE + i];
        if !h.is_finite() {
            return Err("RK4 produced non-finite wheel momentum".into());
        }
        if !limit.is_finite() {
            continue;
        }
        let h0 = start[BASE_SIZE + i];
        let bound = limit.copysign(h);
        let tolerance = 32.0 * f64::EPSILON * limit.max(h.abs());
        let excess = h.abs() - limit;
        if excess > tolerance && h0 * h.signum() < limit {
            fraction = fraction.min((bound - h0) / (h - h0));
        } else if excess > 0.0 || (excess >= -tolerance && (h - h0) * h.signum() > 0.0) {
            trial[BASE_SIZE + i] = bound;
            moved = add3(moved, scale3(p.wheel_axes[i], h - bound));
        }
    }
    if moved != [0.0; 3] {
        for (rate, delta) in trial[RATES..POSITION]
            .iter_mut()
            .zip(mv3(p.inverse_inertia, moved))
        {
            *rate += delta;
        }
    }
    Ok(fraction)
}

type StageOrbit = ([f64; 3], [f64; 3]);

fn set_stage_orbit(stage: &mut [f64], orbit: Option<StageOrbit>) {
    if let Some((position, velocity)) = orbit {
        stage[POSITION..VELOCITY].copy_from_slice(&position);
        stage[VELOCITY..BASE_SIZE].copy_from_slice(&velocity);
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
    rk4_with_orbit(y, jd, dt, p, w, |_, _| Ok(None))
}

// The split solver supplies its own orbit at each stage offset from the
// original step. Coupled integration uses the RK4 stage orbit throughout.
fn rk4_with_orbit(
    y: &mut [f64],
    jd: f64,
    dt: f64,
    p: &Runtime,
    w: &mut Rk4Workspace,
    orbit: impl Fn(&[f64], f64) -> Result<Option<StageOrbit>, String>,
) -> Result<(), String> {
    let count = p.wheel_commands.len();
    if p.wheel_axes.len() != count
        || p.wheel_inertias.len() != count
        || p.wheel_max_momentum.len() != count
    {
        return Err("reaction wheel arrays must have matching lengths".into());
    }
    let mut elapsed = 0.0;
    let mut step = dt;
    for _ in 0..64 * (count + 1) {
        let start: &[f64] = if elapsed == 0.0 { y } else { &w.accepted };
        let endpoint = if step == dt - elapsed {
            dt
        } else {
            elapsed + step
        };
        if !endpoint.is_finite() || endpoint <= elapsed {
            return Err("RK4 wheel saturation event made no progress".into());
        }
        let epoch = jd + elapsed / 86400.0;
        derivative_into(start, epoch, p, &mut w.k1)?;
        let middle = orbit(y, elapsed + 0.5 * step)?;
        let end = orbit(y, endpoint)?;
        let mid_jd = epoch + 0.5 * step / 86400.0;
        add_scaled(start, &w.k1, step * 0.5, &mut w.trial);
        set_stage_orbit(&mut w.trial, middle);
        derivative_from(&w.trial, mid_jd, p, &mut w.k2, start)?;
        add_scaled(start, &w.k2, step * 0.5, &mut w.trial);
        set_stage_orbit(&mut w.trial, middle);
        derivative_from(&w.trial, mid_jd, p, &mut w.k3, start)?;
        add_scaled(start, &w.k3, step, &mut w.trial);
        set_stage_orbit(&mut w.trial, end);
        derivative_from(&w.trial, epoch + step / 86400.0, p, &mut w.k4, start)?;
        for (i, &value) in start.iter().enumerate() {
            w.trial[i] = value + step * (w.k1[i] + 2. * w.k2[i] + 2. * w.k3[i] + w.k4[i]) / 6.;
        }
        set_stage_orbit(&mut w.trial, end);
        if !p.wheel_commands.is_empty() {
            let fraction = wheel_step_fraction(start, &mut w.trial, p)?;
            if fraction < 1.0 {
                let shorter = step * fraction;
                if shorter <= 0.0 || shorter >= step || elapsed + shorter == elapsed {
                    return Err("RK4 wheel saturation event made no progress".into());
                }
                step = shorter;
                continue;
            }
        }
        normalize_q(&mut w.trial)?;
        if endpoint == dt {
            y.copy_from_slice(&w.trial);
            return Ok(());
        }
        elapsed = endpoint;
        step = dt - elapsed;
        std::mem::swap(&mut w.accepted, &mut w.trial);
    }
    Err("RK4 wheel saturation events did not converge within one step".into())
}

/// Advance coupled 6-DOF state by one fixed RK4 step.
pub fn rk4_vec(y: &[f64], jd: f64, dt: f64, p: &Runtime) -> Result<Vec<f64>, String> {
    let mut out = y.to_vec();
    rk4_into(&mut out, jd, dt, p, &mut Rk4Workspace::new(y.len()))?;
    Ok(out)
}
