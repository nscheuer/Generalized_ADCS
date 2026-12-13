use super::{normalize_q, project_wheel_momentum, NativeProgress, Runtime};

/// Reject a runtime whose orbit forces or thrust the split solver would drop.
///
/// The split solver advances the orbit with the two-body Keplerian step only.
/// Torque models are unaffected. With `ignore_thruster_force`, thrusters are
/// accepted: their torque acts on the attitude and their force is not applied.
pub(super) fn require_two_body_orbit(
    runtime: &Runtime,
    ignore_thruster_force: bool,
) -> Result<(), String> {
    let mut hint = "";
    let dropped = if runtime.zonals.iter().any(|v| *v != 0.0) {
        "zonal gravity terms"
    } else if runtime.drag_force {
        "a drag force"
    } else if runtime.srp_force {
        "an SRP force"
    } else if runtime.third_body {
        "a third-body force"
    } else if !ignore_thruster_force && runtime.thruster_thrust.iter().any(|v| *v != 0.0) {
        hint = ", or set Solver(ignore_thruster_force=True) to apply thruster torque only";
        "thruster thrust"
    } else {
        return Ok(());
    };
    Err(format!(
        "the split (Keplerian) solver flies a two-body orbit and cannot apply {dropped}; use a CoupledSolver{hint}"
    ))
}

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
        false,
        poll,
        |_, _, _, _, _| Ok(()),
    )
}

/// The observer gets the elapsed time, the state, whether the row is recorded,
/// and the whole number of `dt` steps completed (`None` on a `tf` remainder
/// step that ends off the step grid).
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
    ignore_thruster_force: bool,
    mut poll: impl FnMut() -> bool,
    mut observe: impl FnMut(f64, &[f64], bool, Option<usize>, &mut Runtime) -> Result<(), String>,
) -> Result<(Vec<f64>, Vec<Vec<f64>>), String> {
    require_two_body_orbit(runtime, ignore_thruster_force)?;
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
    observe(0.0, &y, true, Some(0), runtime)?;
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
        let step = (row < full).then_some(completed);
        observe(t_now, &y, recorded, step, runtime)?;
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
