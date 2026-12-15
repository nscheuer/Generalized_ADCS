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
    let expected = p.state_len();
    if y.len() != expected || f.len() != expected || atol.len() != expected {
        return Err(format!("DOP853 vectors must contain {expected} values"));
    }
    let mut k = vec![Vec::new(); 13];
    k[0] = f.to_vec();
    for stage in 1..12 {
        let mut trial = y.to_vec();
        for prev in 0..stage {
            if A[stage][prev] != 0. {
                for i in 0..y.len() {
                    trial[i] += h * A[stage][prev] * k[prev][i];
                }
            }
        }
        k[stage] = derivative_vec(&trial, jd + C[stage] * h / 86400., p)?;
    }
    let mut next = y.to_vec();
    for stage in 0..12 {
        if B[stage] != 0. {
            for i in 0..y.len() {
                next[i] += h * B[stage] * k[stage][i];
            }
        }
    }
    normalize_q(&mut next)?;
    if !p.wheel_commands.is_empty() {
        project_wheel_momentum(&mut next, p)?;
    }
    k[12] = derivative_vec(&next, jd + h / 86400., p)?;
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
    Ok((next, k[12].to_vec(), error))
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
    f: &mut Vec<f64>,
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
            *f = derivative_vec(y, jd, p)?;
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
