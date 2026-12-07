use super::{normalize_q, project_wheel_momentum, NativeProgress, Runtime};

pub(super) fn integrate_uncoupled_native(
    y: Vec<f64>,
    jd: f64,
    dt: f64,
    tf: f64,
    runtime: &mut Runtime,
    reference_mode: i32,
    progress: bool,
    progress_chunk_steps: usize,
    record_every: usize,
    poll: impl FnMut() -> bool,
) -> Result<(Vec<f64>, Vec<Vec<f64>>), String> {
    integrate_uncoupled_observed(
        y,
        jd,
        dt,
        tf,
        runtime,
        reference_mode,
        progress,
        progress_chunk_steps,
        record_every,
        poll,
        |_, _, _, _| Ok(()),
    )
}

pub(super) fn integrate_uncoupled_observed(
    mut y: Vec<f64>,
    jd: f64,
    dt: f64,
    tf: f64,
    runtime: &mut Runtime,
    reference_mode: i32,
    progress: bool,
    progress_chunk_steps: usize,
    record_every: usize,
    mut poll: impl FnMut() -> bool,
    mut observe: impl FnMut(f64, &[f64], bool, &mut Runtime) -> Result<(), String>,
) -> Result<(Vec<f64>, Vec<Vec<f64>>), String> {
    runtime.validate()?;
    if !dt.is_finite() || dt <= 0.0 {
        return Err("dt must be finite and positive seconds".into());
    }
    if !tf.is_finite() || tf < 0.0 {
        return Err("tf must be finite and nonnegative seconds".into());
    }
    let expected = runtime.state_len();
    if y.len() != expected || y.iter().any(|v| !v.is_finite()) {
        return Err(format!("uncoupled state must contain {expected} finite values"));
    }
    if record_every == 0 {
        return Err("record_every must be a positive integer".into());
    }
    if reference_mode < -1 || reference_mode > 2 {
        return Err("reference_mode must be -1, 0, 1, or 2".into());
    }
    if runtime.body_disturbances.body_fixed_force {
        // The orbit is a two-body Keplerian step; its torque alone can be
        // given as a ConstantTorqueModel.
        return Err("the split (Keplerian) solver flies a two-body orbit and cannot apply a body-fixed force; use a CoupledSolver, or a ConstantTorqueModel for its torque alone".into());
    }
    normalize_q(&mut y)?;
    if !runtime.wheel_commands.is_empty() {
        project_wheel_momentum(&mut y, runtime)?;
    }
    if reference_mode >= 0 {
        super::attitude_propagators::reference_attitude_propagator::set_reference(
            &mut y,
            jd,
            reference_mode,
            runtime,
        )?;
    }
    let full = (tf / dt).floor() as usize;
    let mut remainder = tf - full as f64 * dt;
    if remainder <= 1e-12 * tf.max(1.0) {
        remainder = 0.0;
    }
    let total = full + usize::from(remainder > 0.0);
    observe(0.0, &y, true, runtime)?;
    let mut times = vec![0.0];
    let mut states = vec![y.clone()];
    let mut bar = if progress {
        Some(NativeProgress::new(
            "Running Rust (native)",
            Some(total),
            None,
            dt,
            progress_chunk_steps,
        ))
    } else {
        None
    };
    for row in 0..total {
        if row % progress_chunk_steps.max(1) == 0 && !poll() {
            return Err("simulation interrupted".into());
        }
        let elapsed = row as f64 * dt;
        let step_dt = if row == full { remainder } else { dt };
        let epoch = jd + elapsed / 86400.0;
        runtime.body_disturbances.refresh(row as u64);
        let (position, velocity) =
            super::orbital_propagators::keplerian_orbital_propagator::keplerian_step_native(
                [y[7], y[8], y[9]],
                [y[10], y[11], y[12]],
                runtime.mu,
                step_dt,
            )?;
        if reference_mode < 0 {
            // Each attitude RK4 stage sees the Keplerian orbit at its own stage time.
            let (mid_position, mid_velocity) =
                super::orbital_propagators::keplerian_orbital_propagator::keplerian_step_native(
                    [y[7], y[8], y[9]],
                    [y[10], y[11], y[12]],
                    runtime.mu,
                    step_dt * 0.5,
                )?;
            y = super::attitude_propagators::rk4_attitude_propagator::attitude_rk4_on_orbit(
                &y,
                epoch,
                step_dt,
                runtime,
                mid_position,
                mid_velocity,
                position,
                velocity,
            )?;
        }
        y[7..10].copy_from_slice(&position);
        y[10..13].copy_from_slice(&velocity);
        if reference_mode >= 0 {
            super::attitude_propagators::reference_attitude_propagator::set_reference(
                &mut y,
                epoch + step_dt / 86400.0,
                reference_mode,
                runtime,
            )?;
        }
        let completed = row + 1;
        let recorded = completed % record_every == 0 || completed == total;
        let t_now = if completed == total {
            tf
        } else {
            (completed as f64 * dt).min(tf)
        };
        observe(t_now, &y, recorded, runtime)?;
        if recorded {
            times.push(t_now);
            states.push(y.clone());
        }
        if let Some(bar) = bar.as_mut() {
            bar.advance(step_dt);
        }
    }
    if let Some(bar) = bar.as_mut() {
        bar.finish();
    }
    *times.last_mut().expect("initial time is present") = tf;
    Ok((times, states))
}
