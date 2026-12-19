use adcs_subsystem::state_layout::{BASE_SIZE, POSITION, VELOCITY};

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

/// Keplerian split-solver loop.
///
/// The observer gets the elapsed time, the state, whether the row is recorded,
/// and the whole number of `dt` steps completed (`None` on a `tf` remainder
/// step that ends off the step grid).
#[allow(clippy::too_many_arguments)]
pub(super) fn integrate_uncoupled_observed(
    y: Vec<f64>,
    jd: f64,
    dt: f64,
    tf: f64,
    runtime: &mut Runtime,
    reference_mode: i32,
    progress: bool,
    progress_chunk_steps: usize,
    record_every: usize,
    ignore_thruster_force: bool,
    poll: impl FnMut() -> bool,
    observe: impl FnMut(f64, &[f64], bool, Option<usize>, &mut Runtime) -> Result<(), String>,
) -> Result<(Vec<f64>, Vec<Vec<f64>>), String> {
    integrate_uncoupled_on_orbit(
        y,
        jd,
        dt,
        tf,
        runtime,
        reference_mode,
        progress,
        progress_chunk_steps,
        record_every,
        ignore_thruster_force,
        poll,
        observe,
        None,
    )
}

/// Reject orbit forces that SGP4 cannot apply.
///
/// SGP4 has its own WGS-72 J2-J4 gravity and B* drag; a drag force or
/// torque is the B* source and torque models are unaffected. With
/// `ignore_thruster_force`, thrusters are accepted as in
/// [`require_two_body_orbit`].
pub(super) fn require_sgp4_orbit(runtime: &Runtime, ignore_thruster_force: bool) -> Result<(), String> {
    let mut hint = "";
    let dropped = if runtime.zonals.iter().any(|v| *v != 0.0) {
        "zonal gravity terms"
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
        "SGP4 includes its own WGS-72 J2-J4 gravity and B* drag; it cannot apply {dropped}{hint}"
    ))
}

/// Split-solver loop; with `sgp4` the orbit is SGP4 at the absolute time of
/// every stage (initial orbit replaced by SGP4 at `jd`), otherwise Keplerian.
#[allow(clippy::too_many_arguments)]
pub(super) fn integrate_uncoupled_on_orbit(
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
    sgp4: Option<(&super::orbital_propagators::sgp4_orbital_propagator::Sgp4Record, f64)>,
) -> Result<(Vec<f64>, Vec<Vec<f64>>), String> {
    if sgp4.is_some() {
        require_sgp4_orbit(runtime, ignore_thruster_force)?;
    } else {
        require_two_body_orbit(runtime, ignore_thruster_force)?;
    }
    // The orbit advances with its independent Keplerian or SGP4 model.
    let orbit_after =
        |y: &[f64], elapsed: f64, h: f64, mu: f64| -> Result<([f64; 3], [f64; 3]), String> {
            match sgp4 {
                Some((record, residual_s)) => {
                    super::orbital_propagators::sgp4_orbital_propagator::sgp4_orbit_at(
                        record,
                        jd,
                        residual_s + elapsed + h,
                    )
                }
                None => {
                    super::orbital_propagators::keplerian_orbital_propagator::keplerian_step_native(
                        super::vec3(&y[POSITION..VELOCITY]),
                        super::vec3(&y[VELOCITY..BASE_SIZE]),
                        mu,
                        h,
                    )
                }
            }
        };
    let apply_reference = |state: &mut [f64], epoch: f64, elapsed: f64, runtime: &Runtime| {
        use super::attitude_propagators::reference_attitude_propagator::{
            set_reference, set_reference_with_rates,
        };
        if sgp4.is_none() {
            return set_reference(state, epoch, reference_mode, runtime);
        }
        // SGP4 velocity defines the tangent but can differ from dr/dt.
        // Differentiate both channels independently of solver dt.
        const H: f64 = 0.2;
        let (r0, v0) = orbit_after(state, elapsed, -H, runtime.mu)?;
        let (r1, v1) = orbit_after(state, elapsed, H, runtime.mu)?;
        set_reference_with_rates(
            state,
            epoch,
            reference_mode,
            runtime,
            std::array::from_fn(|i| (r1[i] - r0[i]) / (2.0 * H)),
            std::array::from_fn(|i| (v1[i] - v0[i]) / (2.0 * H)),
        )
    };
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
    if sgp4.is_some() {
        let (position, velocity) = orbit_after(&y, 0.0, 0.0, runtime.mu)?;
        y[POSITION..VELOCITY].copy_from_slice(&position);
        y[VELOCITY..BASE_SIZE].copy_from_slice(&velocity);
    }
    if !runtime.wheel_commands.is_empty() {
        project_wheel_momentum(&mut y, runtime)?;
    }
    if reference_mode >= 0 {
        apply_reference(&mut y, jd, 0.0, runtime)?;
    }
    super::check_integration_state(&y, runtime.radius, 0.0)?;
    let (full, remainder) = super::split_duration(tf, dt);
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
    let mut workspace = super::Rk4Workspace::new(y.len());
    for row in 0..total {
        if row % progress_chunk_steps.max(1) == 0 && !poll() {
            return Err("simulation interrupted".into());
        }
        let elapsed = row as f64 * dt;
        let step_dt = if row == full { remainder } else { dt };
        let epoch = jd + elapsed / 86400.0;
        runtime.body_disturbances.refresh(row as u64);
        if reference_mode < 0 {
            super::rk4_with_orbit(
                &mut y,
                epoch,
                step_dt,
                runtime,
                &mut workspace,
                |initial, offset| orbit_after(initial, elapsed, offset, runtime.mu).map(Some),
            )?;
        } else {
            let (position, velocity) = orbit_after(&y, elapsed, step_dt, runtime.mu)?;
            y[POSITION..VELOCITY].copy_from_slice(&position);
            y[VELOCITY..BASE_SIZE].copy_from_slice(&velocity);
        }
        let t_after = if row + 1 == total { tf } else { ((row + 1) as f64 * dt).min(tf) };
        super::check_integration_state(&y, runtime.radius, t_after)?;
        if reference_mode >= 0 {
            apply_reference(&mut y, epoch + step_dt / 86400.0, t_after, runtime)?;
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
            bar.advance_to(t_now);
        }
    }
    if let Some(bar) = bar.as_mut() {
        bar.finish();
    }
    *times.last_mut().expect("initial time is present") = tf;
    Ok((times, states))
}
