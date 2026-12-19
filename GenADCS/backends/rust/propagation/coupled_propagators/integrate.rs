#[path = "../../helpers/math/time/time_grid.rs"]
mod time_grid;
use self::time_grid::{split_duration, time_reached, GRID_RTOL};

struct NativeProgress {
    label: &'static str,
    total: Option<usize>,
    simulation_total: Option<f64>,
    simulation_elapsed: f64,
    main_dt: f64,
    steps: usize,
    chunk: usize,
    pending: usize,
    started: std::time::Instant,
    last_draw: std::time::Instant,
    width: usize,
    finished: bool,
}

/// Error reported by native integration, preserving errors from host-side polling hooks.
/// Error returned by native Rust coupled integrators.
#[derive(Debug)]
pub enum IntegrationError<E> {
    Native(String),
    Callback(E),
}

impl<E> From<String> for IntegrationError<E> {
    fn from(error: String) -> Self {
        Self::Native(error)
    }
}
/// Most DOP853 trial steps (accepted and rejected) one run may take. It matches
/// the Python and C++ backends.
pub const MAX_DOP853_TRIALS: usize = 2_147_483_647;

/// Fail unless every state component is finite and the position (components
/// 7..9) is at least `radius` from the body centre. `elapsed_s` is only
/// reported in the message.
pub fn check_integration_state(y: &[f64], radius: f64, elapsed_s: f64) -> Result<(), String> {
    if let Some(k) = y.iter().position(|v| !v.is_finite()) {
        return Err(format!(
            "non-finite state: the integration diverged (state component {k} is NaN or infinite at t = {elapsed_s} s)"
        ));
    }
    if y.len() >= VELOCITY
        && y[POSITION] * y[POSITION]
            + y[POSITION + 1] * y[POSITION + 1]
            + y[POSITION + 2] * y[POSITION + 2]
            < radius * radius
    {
        return Err(format!(
            "orbit is inside the central body: the position magnitude is below the body radius (t = {elapsed_s} s)"
        ));
    }
    Ok(())
}

impl NativeProgress {
    fn new(
        label: &'static str,
        total: Option<usize>,
        simulation_total: Option<f64>,
        main_dt: f64,
        chunk: usize,
    ) -> Self {
        let now = std::time::Instant::now();
        let bar = Self {
            label,
            total,
            simulation_total,
            simulation_elapsed: 0.,
            main_dt,
            steps: 0,
            chunk: chunk.max(1),
            pending: 0,
            started: now,
            last_draw: now,
            // Keep the complete status line within an 80-column terminal;
            // wrapped carriage-return updates appear as multiple progress lines.
            width: 8,
            finished: false,
        };
        bar.draw(false);
        bar
    }
    fn advance_to(&mut self, elapsed: f64) {
        self.simulation_elapsed = elapsed;
        self.steps = split_duration(elapsed, self.main_dt).0;
        self.pending += 1;
        if self.pending >= self.chunk {
            self.pending = 0;
            if self.last_draw.elapsed().as_millis() >= 100 {
                self.last_draw = std::time::Instant::now();
                self.draw(false);
            }
        }
    }
    fn finish(&mut self) {
        if !self.finished {
            if let Some(total) = self.total {
                self.steps = total;
            }
            self.draw(true);
            self.finished = true;
        }
    }
    fn draw(&self, done: bool) {
        let elapsed = self.started.elapsed().as_secs_f64();
        let rate = if elapsed > 0. {
            self.steps as f64 / elapsed
        } else {
            0.
        };
        if let Some(total) = self.total {
            let fraction = if total > 0 {
                self.steps as f64 / total as f64
            } else {
                1.
            };
            let filled = (fraction.clamp(0., 1.) * self.width as f64).round() as usize;
            write_progress(&format!(
                "\x1b[2K\r{}: [{}{}] {:>3.0}% ({}/{}) [{:.0} step/s]",
                self.label,
                "=".repeat(filled),
                " ".repeat(self.width - filled),
                100. * fraction,
                self.steps,
                total,
                rate
            ));
        } else if let Some(total) = self.simulation_total {
            let fraction = (self.simulation_elapsed / total).clamp(0., 1.);
            let filled = (fraction * self.width as f64).round() as usize;
            write_progress(&format!(
                "\x1b[2K\r{}: [{}{}] {:>3.0}% ({:.1}/{:.1} sim s, {} steps) [{:.0} step/s]",
                self.label,
                "=".repeat(filled),
                " ".repeat(self.width - filled),
                100. * fraction,
                self.simulation_elapsed,
                total,
                self.steps,
                rate
            ));
        }
        if done {
            write_progress("\n");
        }
    }
}
enum RuntimeRef<'a> {
    Shared(&'a Runtime),
    Mut(&'a mut Runtime),
}

impl<'a> RuntimeRef<'a> {
    fn as_ref(&self) -> &Runtime {
        match self {
            Self::Shared(r) => r,
            Self::Mut(r) => r,
        }
    }
}

/// Tick index of a schedule that ticks every `every` steps, when whole step
/// `step` is one of its ticks; `None` otherwise or when `every` is zero.
///
/// Ticks follow the integer step count. Elapsed time over the tick interval is
/// the tick count only to within an ulp, which exceeds 1e-9 past 2^23 ticks.
pub fn tick_index(step: Option<usize>, every: usize) -> Option<u64> {
    match step {
        Some(step) if every > 0 && step % every == 0 => Some((step / every) as u64),
        _ => None,
    }
}

/// Integrate an already constructed Rust runtime without entering Python.
pub fn integrate_rk4_native<E, F>(
    y: Vec<f64>,
    jd: f64,
    dt: f64,
    tf: f64,
    runtime: &Runtime,
    progress: bool,
    progress_chunk_steps: usize,
    record_every: usize,
    poll: F,
) -> Result<(Vec<f64>, Vec<Vec<f64>>), IntegrationError<E>>
where
    F: FnMut() -> Result<(), E>,
{
    integrate_rk4_core(
        y,
        jd,
        dt,
        tf,
        RuntimeRef::Shared(runtime),
        progress,
        progress_chunk_steps,
        record_every,
        poll,
        |_, _, _, _, _| Ok(false),
    )
}

/// Integrate RK4 in pure Rust with an in-loop per-step observer.
///
/// The observer gets the elapsed time, the state, whether the row is recorded,
/// and the whole number of `dt` steps completed (`None` on a `tf` remainder
/// step that ends off the step grid).
#[allow(clippy::too_many_arguments)]
pub fn integrate_rk4_observed<E, F, O>(
    y: Vec<f64>,
    jd: f64,
    dt: f64,
    tf: f64,
    runtime: &mut Runtime,
    progress: bool,
    progress_chunk_steps: usize,
    record_every: usize,
    poll: F,
    mut observe: O,
) -> Result<(Vec<f64>, Vec<Vec<f64>>), IntegrationError<E>>
where
    F: FnMut() -> Result<(), E>,
    O: FnMut(f64, &[f64], bool, Option<usize>, &mut Runtime) -> Result<bool, String>,
{
    integrate_rk4_core(
        y,
        jd,
        dt,
        tf,
        RuntimeRef::Mut(runtime),
        progress,
        progress_chunk_steps,
        record_every,
        poll,
        |t, state, recorded, step, rt| match rt {
            RuntimeRef::Mut(r) => observe(t, state, recorded, step, r),
            RuntimeRef::Shared(_) => Ok(false),
        },
    )
}

#[allow(clippy::too_many_arguments)]
fn integrate_rk4_core<E, F, O>(
    mut y: Vec<f64>,
    jd: f64,
    dt: f64,
    tf: f64,
    mut runtime: RuntimeRef<'_>,
    progress: bool,
    progress_chunk_steps: usize,
    record_every: usize,
    mut poll: F,
    mut observe: O,
) -> Result<(Vec<f64>, Vec<Vec<f64>>), IntegrationError<E>>
where
    F: FnMut() -> Result<(), E>,
    O: FnMut(f64, &[f64], bool, Option<usize>, &mut RuntimeRef<'_>) -> Result<bool, String>,
{
    runtime.as_ref().validate()?;
    if record_every == 0 {
        return Err(IntegrationError::Native(
            "record_every must be positive".to_owned(),
        ));
    }
    if !tf.is_finite() || tf < 0. {
        return Err(IntegrationError::Native(
            "tf must be finite and nonnegative seconds".to_owned(),
        ));
    }
    if !dt.is_finite() || dt <= 0. {
        return Err(IntegrationError::Native(
            "dt must be finite and positive seconds".to_owned(),
        ));
    }
    let expected = runtime.as_ref().state_len();
    if y.len() != expected {
        return Err(IntegrationError::Native(format!(
            "coupled state must contain {expected} values"
        )));
    }
    normalize_q(&mut y)?;
    if !runtime.as_ref().wheel_commands.is_empty() {
        project_wheel_momentum(&mut y, runtime.as_ref())?;
    }
    check_integration_state(&y, runtime.as_ref().radius, 0.)?;
    runtime.as_ref().body_disturbances.refresh(0);
    observe(0.0, &y, true, Some(0), &mut runtime).map_err(IntegrationError::Native)?;
    let mut times = vec![0.];
    let mut states = vec![y.clone()];
    let (full, remainder) = split_duration(tf, dt);
    let total_steps = full + usize::from(remainder > 0.);
    let mut bar = if progress {
        Some(NativeProgress::new(
            "Running Rust (native)",
            Some(total_steps),
            None,
            dt,
            progress_chunk_steps,
        ))
    } else {
        None
    };
    let mut workspace = Rk4Workspace::new(y.len());
    for i in 0..total_steps {
        if i % progress_chunk_steps.max(1) == 0 {
            poll().map_err(IntegrationError::Callback)?;
        }
        let elapsed = i as f64 * dt;
        let h = if i == full { remainder } else { dt };
        rk4_into(&mut y, jd + elapsed / 86400., h, runtime.as_ref(), &mut workspace)?;
        let recorded = (i + 1) % record_every == 0 || i + 1 == total_steps;
        let t_now = if i + 1 == total_steps {
            tf
        } else {
            ((i + 1) as f64 * dt).min(tf)
        };
        check_integration_state(&y, runtime.as_ref().radius, t_now)?;
        let step = (i < full).then_some(i + 1);
        if let Some(completed) = step {
            runtime.as_ref().body_disturbances.refresh(completed as u64);
        }
        observe(t_now, &y, recorded, step, &mut runtime).map_err(IntegrationError::Native)?;
        if recorded {
            times.push(t_now);
            states.push(y.clone());
        }
        if let Some(bar) = bar.as_mut() {
            bar.advance_to(t_now);
        }
    }
    *times.last_mut().unwrap() = tf;
    if let Some(bar) = bar.as_mut() {
        bar.finish();
    }
    Ok((times, states))
}

/// Adaptive DOP853 propagation using only Rust model and solver code.
pub fn integrate_dop853_native<E, F>(
    y: Vec<f64>,
    jd: f64,
    dt: f64,
    tf: f64,
    runtime: &Runtime,
    rtol: f64,
    atol: Vec<f64>,
    max_step: f64,
    min_step: f64,
    progress: bool,
    progress_chunk_steps: usize,
    record_every: usize,
    poll: F,
) -> Result<(Vec<f64>, Vec<Vec<f64>>), IntegrationError<E>>
where
    F: FnMut() -> Result<(), E>,
{
    integrate_dop853_core(
        y,
        jd,
        dt,
        tf,
        RuntimeRef::Shared(runtime),
        rtol,
        atol,
        max_step,
        min_step,
        progress,
        progress_chunk_steps,
        0,
        record_every,
        poll,
        |_, _, _, _, _| Ok(false),
    )
}

/// Adaptive DOP853 propagation in pure Rust with an in-loop per-step observer.
///
/// The observer gets the whole number of `dt` steps completed at each sample
/// stop, and `None` for steps between stops and for a final `tf` off the grid.
#[allow(clippy::too_many_arguments)]
pub fn integrate_dop853_observed<E, F, O>(
    y: Vec<f64>,
    jd: f64,
    dt: f64,
    tf: f64,
    runtime: &mut Runtime,
    rtol: f64,
    atol: Vec<f64>,
    max_step: f64,
    min_step: f64,
    progress: bool,
    progress_chunk_steps: usize,
    record_every: usize,
    poll: F,
    observe: O,
) -> Result<(Vec<f64>, Vec<Vec<f64>>), IntegrationError<E>>
where
    F: FnMut() -> Result<(), E>,
    O: FnMut(f64, &[f64], bool, Option<usize>, &mut Runtime) -> Result<bool, String>,
{
    integrate_dop853_scheduled(
        y, jd, dt, tf, runtime, rtol, atol, max_step, min_step, progress,
        progress_chunk_steps, record_every, record_every, poll, observe,
    )
}

/// Keep the observer clock independent of which rows the caller retains.
#[allow(clippy::too_many_arguments)]
pub(crate) fn integrate_dop853_scheduled<E, F, O>(
    y: Vec<f64>,
    jd: f64,
    dt: f64,
    tf: f64,
    runtime: &mut Runtime,
    rtol: f64,
    atol: Vec<f64>,
    max_step: f64,
    min_step: f64,
    progress: bool,
    progress_chunk_steps: usize,
    stop_every: usize,
    record_every: usize,
    poll: F,
    mut observe: O,
) -> Result<(Vec<f64>, Vec<Vec<f64>>), IntegrationError<E>>
where
    F: FnMut() -> Result<(), E>,
    O: FnMut(f64, &[f64], bool, Option<usize>, &mut Runtime) -> Result<bool, String>,
{
    integrate_dop853_core(
        y,
        jd,
        dt,
        tf,
        RuntimeRef::Mut(runtime),
        rtol,
        atol,
        max_step,
        min_step,
        progress,
        progress_chunk_steps,
        stop_every,
        record_every,
        poll,
        |t, state, recorded, step, rt| match rt {
            RuntimeRef::Mut(r) => observe(t, state, recorded, step, r),
            RuntimeRef::Shared(_) => Ok(false),
        },
    )
}

#[allow(clippy::too_many_arguments)]
fn integrate_dop853_core<E, F, O>(
    mut y: Vec<f64>,
    jd: f64,
    dt: f64,
    tf: f64,
    mut runtime: RuntimeRef<'_>,
    rtol: f64,
    mut atol: Vec<f64>,
    max_step: f64,
    min_step: f64,
    progress: bool,
    progress_chunk_steps: usize,
    stop_every: usize,
    record_every: usize,
    mut poll: F,
    mut observe: O,
) -> Result<(Vec<f64>, Vec<Vec<f64>>), IntegrationError<E>>
where
    F: FnMut() -> Result<(), E>,
    O: FnMut(f64, &[f64], bool, Option<usize>, &mut RuntimeRef<'_>) -> Result<bool, String>,
{
    runtime.as_ref().validate()?;
    if !tf.is_finite() || tf < 0. {
        return Err(IntegrationError::Native(
            "tf must be finite and nonnegative seconds".to_owned(),
        ));
    }
    if !dt.is_finite() || dt <= 0. {
        return Err(IntegrationError::Native(
            "dt must be finite and positive seconds".to_owned(),
        ));
    }
    if !rtol.is_finite() || rtol <= 0.0 {
        return Err(IntegrationError::Native(
            "rtol must be finite and positive".to_owned(),
        ));
    }
    if max_step.is_nan()
        || max_step <= 0.0
        || !min_step.is_finite()
        || min_step <= 0.0
        || min_step > max_step
    {
        return Err(IntegrationError::Native(
            "step limits must be positive and ordered; min_step must be finite".to_owned(),
        ));
    }
    let expected = runtime.as_ref().state_len();
    if y.len() != expected {
        return Err(IntegrationError::Native(format!(
            "coupled state must contain {expected} values"
        )));
    }
    normalize_q(&mut y)?;
    if !runtime.as_ref().wheel_commands.is_empty() {
        project_wheel_momentum(&mut y, runtime.as_ref())?;
    }
    if atol.len() == 1 {
        atol = vec![atol[0]; y.len()];
    }
    if atol.len() != y.len() || atol.iter().any(|value| !value.is_finite() || *value <= 0.0) {
        return Err(IntegrationError::Native(
            "atol length differs from state size".to_owned(),
        ));
    }
    check_integration_state(&y, runtime.as_ref().radius, 0.)?;
    runtime.as_ref().body_disturbances.refresh(0);
    observe(0.0, &y, true, Some(0), &mut runtime).map_err(IntegrationError::Native)?;
    let mut times = vec![0.];
    let mut states = vec![y.clone()];
    if tf == 0. {
        return Ok((times, states));
    }
    let mut t = 0.;
    let sample_interval = if stop_every == 0 {
        0.
    } else {
        dt * stop_every as f64
    };
    let mut dense = Dop853DenseOutput::default();
    let mut record_step = record_every;
    let mut next_record = record_step as f64 * dt;
    let mut sample_idx: usize = 1;
    let mut next_sample = sample_interval;
    // Noisy constant torques and leak forces are held over each plant step
    // dt, so steps stop at every multiple of dt and the draw is refreshed there.
    let hold = if runtime.as_ref().body_disturbances.factors.is_empty() {
        0.
    } else {
        dt
    };
    let mut hold_tick: u64 = 0;
    let mut next_hold = hold;
    let (full, remainder) = split_duration(tf, dt);
    let mut h = dt.min(max_step);
    let mut f = derivative_vec(&y, jd, runtime.as_ref())?;
    let mut workspace = Dop853Workspace::new(y.len());
    let mut trials = 0usize;
    let mut bar = if progress {
        Some(NativeProgress::new(
            "Running Rust (native)",
            Some(full + usize::from(remainder > 0.0)),
            None,
            dt,
            progress_chunk_steps,
        ))
    } else {
        None
    };
    while t < tf {
        if trials % progress_chunk_steps.max(1) == 0 {
            poll().map_err(IntegrationError::Callback)?;
        }
        trials += 1;
        if trials > MAX_DOP853_TRIALS {
            return Err(IntegrationError::Native(
                "DOP853 exceeded maximum trials".to_owned(),
            ));
        }
        let remaining = tf - t;
        let mut step = h.min(max_step).min(remaining);
        if sample_interval > 0. && next_sample < tf {
            step = step.min(next_sample - t);
        }
        if hold > 0. && next_hold < tf {
            step = step.min(next_hold - t);
        }
        let event_step = wheel_saturation_step(
            &mut y,
            &mut f,
            jd + t / 86400.,
            runtime.as_ref(),
            rtol,
            &atol,
        )?;
        let event_limited = event_step < step;
        step = step.min(event_step);
        let cut_short = step < h;
        if step <= 0. || t + step == t {
            return Err(IntegrationError::Native(
                "DOP853 step is too small to advance simulation time".to_owned(),
            ));
        }
        let boundary_limited = (sample_interval > 0.
            && next_sample < tf
            && next_sample - t <= min_step)
            || (hold > 0. && next_hold < tf && next_hold - t <= min_step);
        if step < min_step && remaining > min_step && !boundary_limited && !event_limited {
            return Err(IntegrationError::Native(
                "DOP853 reached min_step before satisfying tolerances".to_owned(),
            ));
        }
        let error = dop853_into(
            &y,
            &f,
            jd + t / 86400.,
            step,
            runtime.as_ref(),
            rtol,
            &atol,
            &mut workspace,
        )?;
        if !error.is_finite() {
            return Err(IntegrationError::Native(
                "DOP853 produced a nonfinite error estimate".to_owned(),
            ));
        }
        if error <= 1. {
            let hit_sample = sample_interval > 0.
                && ((t + step) - next_sample).abs() <= GRID_RTOL * (t + step).abs();
            let hit_hold = hold > 0.
                && ((t + step) - next_hold).abs() <= GRID_RTOL * (t + step).abs();
            let start = t;
            t = if hit_sample {
                next_sample
            } else if hit_hold {
                next_hold
            } else if !event_limited && step == dt {
                // Anchor only full ticks to the base clock. Preserve off-grid events.
                let tick = (start / dt).round();
                let end = (tick + 1.0) * dt;
                if start == tick * dt && end > start {
                    end
                } else {
                    start + step
                }
            } else {
                start + step
            };
            if time_reached(t, tf) {
                t = tf;
            }
            check_integration_state(&workspace.next, runtime.as_ref().radius, t)?;

            // Emit interior samples before any endpoint action can change
            // controls, sensor state or the current disturbance draw. None
            // signals that the observer must only record, never tick.
            if record_every != 0 && !time_reached(next_record, t) {
                dense.prepare(
                    &y,
                    jd + start / 86400.,
                    step,
                    runtime.as_ref(),
                    &mut workspace,
                )?;
                while !time_reached(next_record, t) {
                    let sample =
                        dense.sample(&y, (next_record - start) / step, runtime.as_ref())?;
                    check_integration_state(&sample, runtime.as_ref().radius, next_record)?;
                    if observe(next_record, &sample, true, None, &mut runtime)? {
                        return Err(IntegrationError::Native(
                            "DOP853 observer changed the plant at an interpolated row".to_owned(),
                        ));
                    }
                    times.push(next_record);
                    states.push(sample);
                    record_step += record_every;
                    next_record = record_step as f64 * dt;
                }
            }
            std::mem::swap(&mut y, &mut workspace.next);
            std::mem::swap(&mut f, &mut workspace.k[12]);
            // Preserve unrecorded physical ticks. At a coincident output, the
            // observer updates control first and records only once.
            let stop_step = hit_sample.then_some(sample_idx * stop_every);
            let hit_record = record_every != 0 && time_reached(t, next_record);
            let recorded = record_every == 0 || hit_record || t == tf;
            let time = if hit_record && t != tf {
                next_record
            } else {
                t
            };
            // Interior rows keep the old draw. An endpoint sensor uses the next one.
            if hit_hold {
                hold_tick += 1;
                next_hold = (hold_tick + 1) as f64 * hold;
                runtime.as_ref().body_disturbances.refresh(hold_tick);
            }
            let mutated = observe(time, &y, recorded, stop_step, &mut runtime)?;
            if (mutated || hit_hold) && t < tf {
                derivative_into(&y, jd + t / 86400., runtime.as_ref(), &mut f)?;
            }
            if recorded {
                times.push(time);
                states.push(y.clone());
            }
            if hit_record {
                record_step += record_every;
                next_record = record_step as f64 * dt;
            }
            if hit_sample {
                sample_idx += 1;
                next_sample = (sample_idx * stop_every) as f64 * dt;
            }
            if let Some(bar) = bar.as_mut() {
                bar.advance_to(t);
            }
            let factor = if error == 0. {
                10.
            } else {
                (0.9 * error.powf(-0.125)).clamp(0.2, 10.)
            };
            // A step cut short by a sample time or a saturation event does not
            // shrink the proposed step size.
            let proposed = max_step.min(step * factor);
            h = if cut_short { h.max(proposed) } else { proposed };
        } else {
            h = step * (0.9 * error.powf(-0.125)).max(0.2);
            if h < min_step && !boundary_limited {
                return Err(IntegrationError::Native(
                    "DOP853 reached min_step before satisfying tolerances".to_owned(),
                ));
            }
        }
    }
    if let Some(bar) = bar.as_mut() {
        bar.finish();
    }
    Ok((times, states))
}
