/// Stage storage for `dop853_into`, kept between steps so that a step does not allocate.
pub struct Dop853Workspace {
    k: [Vec<f64>; 13],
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
    let [.., slope] = w.k;
    Ok((w.next, slope, error))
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
            let rate = f[13 + wheel];
            let gap = if rate > 0. {
                limit - y[13 + wheel]
            } else {
                limit + y[13 + wheel]
            };
            if rate != 0. && gap > 0. && gap <= atol[13 + wheel] + rtol * limit {
                let held = if rate > 0. { limit } else { -limit };
                let moved = scale3(p.wheel_axes[wheel], y[13 + wheel] - held);
                for (omega, change) in y[4..7].iter_mut().zip(mv3(p.inverse_inertia, moved)) {
                    *omega += change;
                }
                y[13 + wheel] = held;
                changed = true;
            }
        }
        if changed {
            derivative_into(y, jd, p, f)?;
        }
    }
    let mut step = f64::INFINITY;
    for (wheel, &limit) in p.wheel_max_momentum.iter().enumerate() {
        let rate = f[13 + wheel];
        let gap = if rate > 0. {
            limit - y[13 + wheel]
        } else {
            limit + y[13 + wheel]
        };
        if rate != 0. && gap > 0. {
            let band = atol[13 + wheel] + rtol * limit;
            step = step.min((gap - 0.5 * band) / rate.abs());
        }
    }
    Ok(step)
}
