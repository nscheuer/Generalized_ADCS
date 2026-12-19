include!("_dop853_dense_coefficients.rs");

/// Stage storage for `dop853_into`, kept between steps so that a step does not allocate.
pub struct Dop853Workspace {
    // The last three stages are needed only for continuous output.
    k: [Vec<f64>; 16],
    trial: Vec<f64>,
    next: Vec<f64>,
}

impl Dop853Workspace {
    pub fn new(n: usize) -> Self {
        Self {
            k: std::array::from_fn(|_| vec![0.; n]),
            trial: vec![0.; n],
            next: vec![0.; n],
        }
    }
}

/// Perform one DOP853 trial step, returning `(candidate, endpoint derivative, error norm)`.
pub fn dop853_vec(
    y: &[f64],
    f: &[f64],
    jd: f64,
    h: f64,
    p: &Runtime,
    rtol: f64,
    atol: &[f64],
) -> Result<(Vec<f64>, Vec<f64>, f64), String> {
    let mut w = Dop853Workspace::new(y.len());
    let error = dop853_into(y, f, jd, h, p, rtol, atol, &mut w)?;
    Ok((w.next, std::mem::take(&mut w.k[12]), error))
}

/// Perform one DOP853 trial step in `w` and return its error norm.
///
/// `w.next` holds the candidate and `w.k[12]` its derivative.
#[allow(clippy::too_many_arguments)]
pub fn dop853_into(
    y: &[f64],
    f: &[f64],
    jd: f64,
    h: f64,
    p: &Runtime,
    rtol: f64,
    atol: &[f64],
    w: &mut Dop853Workspace,
) -> Result<f64, String> {
    let expected = p.state_len();
    if y.len() != expected
        || f.len() != expected
        || atol.len() != expected
        || w.next.len() != expected
    {
        return Err(format!("DOP853 vectors must contain {expected} values"));
    }
    let Dop853Workspace { k, trial, next } = w;
    k[0].copy_from_slice(f);
    for stage in 1..12 {
        trial.copy_from_slice(y);
        for prev in 0..stage {
            if A[stage][prev] != 0. {
                for i in 0..y.len() {
                    trial[i] += h * A[stage][prev] * k[prev][i];
                }
            }
        }
        derivative_into(trial, jd + C[stage] * h / 86400., p, &mut k[stage])?;
    }
    next.copy_from_slice(y);
    for stage in 0..12 {
        if B[stage] != 0. {
            for i in 0..y.len() {
                next[i] += h * B[stage] * k[stage][i];
            }
        }
    }
    normalize_q(next)?;
    if !p.wheel_commands.is_empty() {
        project_wheel_momentum(next, p)?;
    }
    derivative_into(next, jd + h / 86400., p, &mut k[12])?;
    let (mut n5, mut n3) = (0., 0.);
    for j in 0..y.len() {
        let scale = atol[j] + rtol * y[j].abs().max(next[j].abs());
        let (mut e5, mut e3) = (0., 0.);
        for stage in 0..13 {
            e5 += E5[stage] * k[stage][j];
            e3 += E3[stage] * k[stage][j];
        }
        n5 += (e5 / scale).powi(2);
        n3 += (e3 / scale).powi(2);
    }
    let error = if n5 == 0. && n3 == 0. {
        0.
    } else {
        h.abs() * n5 / ((n5 + 0.01 * n3) * y.len() as f64).sqrt()
    };
    Ok(error)
}

/// Seventh-degree continuous extension of one accepted step. Only prepare
/// the polynomial if at least one output lies strictly inside the step.
#[derive(Default)]
struct Dop853DenseOutput {
    coefficients: [Vec<f64>; 7],
}

impl Dop853DenseOutput {
    fn prepare(
        &mut self,
        y: &[f64],
        jd: f64,
        h: f64,
        p: &Runtime,
        w: &mut Dop853Workspace,
    ) -> Result<(), String> {
        // Extra stages see the accepted step's controls and held noise. Keep
        // its endpoint and the derivative used by the next step untouched.
        for i in 0..3 {
            w.trial.copy_from_slice(y);
            for (&a, slope) in A_EXTRA[i].iter().zip(&w.k).take(13 + i) {
                if a != 0.0 {
                    for (z, &k) in w.trial.iter_mut().zip(slope) {
                        *z += h * a * k;
                    }
                }
            }
            derivative_into(&w.trial, jd + C_EXTRA[i] * h / 86400., p, &mut w.k[13 + i])?;
        }
        for row in &mut self.coefficients {
            row.resize(y.len(), 0.0);
        }
        for (j, &value) in y.iter().enumerate() {
            let delta = w.next[j] - value;
            self.coefficients[0][j] = delta;
            self.coefficients[1][j] = h * w.k[0][j] - delta;
            self.coefficients[2][j] = 2.0 * delta - h * (w.k[12][j] + w.k[0][j]);
        }
        for (row, weights) in self.coefficients[3..].iter_mut().zip(&D) {
            row.fill(0.0);
            for (&weight, slope) in weights.iter().zip(&w.k) {
                if weight != 0.0 {
                    for (z, &k) in row.iter_mut().zip(slope) {
                        *z += weight * k;
                    }
                }
            }
            for z in row {
                *z *= h;
            }
        }
        Ok(())
    }

    fn sample(&self, y: &[f64], x: f64, p: &Runtime) -> Result<Vec<f64>, String> {
        // Nested form in alternating x and 1-x, with x measured from the start.
        let mut out = vec![0.; y.len()];
        for (i, row) in self.coefficients.iter().enumerate().rev() {
            let factor = if i % 2 == 0 { x } else { 1.0 - x };
            for (z, &a) in out.iter_mut().zip(row) {
                *z = (*z + a) * factor;
            }
        }
        for (z, &value) in out.iter_mut().zip(y) {
            *z += value;
        }
        normalize_q(&mut out)?;
        if !p.wheel_commands.is_empty() {
            project_wheel_momentum(&mut out, p)?;
        }
        Ok(out)
    }
}

/// Treat a wheel reaching its momentum limit as an event.
///
/// The held-wheel switch in `derivative_vec` is a discontinuity, so no step
/// may straddle it. A wheel driven outward and within its error scale
/// `atol + rtol * limit` of the limit is set onto the limit, its momentum goes
/// to the body rate so `J w + sum a h` is unchanged, and `f` is recomputed so
/// the next step starts with the wheel held. Otherwise the step is limited to
/// end just short of the predicted crossing. Returns that step limit
/// (infinity if no wheel is near its limit).
pub fn wheel_saturation_step(
    y: &mut [f64],
    f: &mut [f64],
    jd: f64,
    p: &Runtime,
    rtol: f64,
    atol: &[f64],
) -> Result<f64, String> {
    let mut changed = true;
    while changed {
        changed = false;
        for (wheel, &limit) in p.wheel_max_momentum.iter().enumerate() {
            let rate = f[BASE_SIZE + wheel];
            let gap = if rate > 0. {
                limit - y[BASE_SIZE + wheel]
            } else {
                limit + y[BASE_SIZE + wheel]
            };
            if rate != 0. && gap > 0. && gap <= atol[BASE_SIZE + wheel] + rtol * limit {
                let held = if rate > 0. { limit } else { -limit };
                let moved = scale3(p.wheel_axes[wheel], y[BASE_SIZE + wheel] - held);
                for (omega, change) in y[RATES..POSITION]
                    .iter_mut()
                    .zip(mv3(p.inverse_inertia, moved))
                {
                    *omega += change;
                }
                y[BASE_SIZE + wheel] = held;
                changed = true;
            }
        }
        if changed {
            derivative_into(y, jd, p, f)?;
        }
    }
    let mut step = f64::INFINITY;
    for (wheel, &limit) in p.wheel_max_momentum.iter().enumerate() {
        let rate = f[BASE_SIZE + wheel];
        let gap = if rate > 0. {
            limit - y[BASE_SIZE + wheel]
        } else {
            limit + y[BASE_SIZE + wheel]
        };
        if rate != 0. && gap > 0. {
            let band = atol[BASE_SIZE + wheel] + rtol * limit;
            step = step.min((gap - 0.5 * band) / rate.abs());
        }
    }
    Ok(step)
}
