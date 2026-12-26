use numpy::{ndarray::Array2, IntoPyArray};
use pyo3::exceptions::{PyKeyboardInterrupt, PyValueError};
use pyo3::prelude::*;
use pyo3::IntoPyObjectExt;
use std::sync::atomic::{AtomicBool, Ordering};

use super::control_loop::ControlLoopContext;
use super::control_loop_py::{
    active_obc, attach_control_logs_to_pydict, build_control_loop_context,
};
use super::dynamics_py::{numbers, py_array};
use super::member_threads::run_members;
use super::progress_output_py::write_progress;
use super::sensor_sampling_py::{
    attach_orbit_estimator, build_sampler_and_runtime, run_estimators, sampler_to_pydict,
};
use super::simulation_sampling::SimulationSampler;
use super::{
    check_integration_state, dop853_vec, integrate_dop853_native, integrate_dop853_scheduled,
    integrate_rk4_native, integrate_rk4_observed, project_wheel_momentum, rk4_into, rk4_vec,
    tick_index, IntegrationError, Rk4Workspace, Runtime,
};

/// Cooperative Ctrl-C flag checked by native integration loops.
pub(super) static INTERRUPTED: AtomicBool = AtomicBool::new(false);

/// Set the cooperative Ctrl-C flag checked by native integration loops.
#[pyfunction]
pub(super) fn set_interrupted(value: bool) {
    INTERRUPTED.store(value, Ordering::Relaxed);
}

pub(super) fn check_interrupted() -> PyResult<()> {
    if INTERRUPTED.load(Ordering::Relaxed) {
        return Err(PyKeyboardInterrupt::new_err("simulation interrupted"));
    }
    Ok(())
}

fn integration_error(error: IntegrationError<PyErr>) -> PyErr {
    match error {
        IntegrationError::Native(message) => PyValueError::new_err(message),
        IntegrationError::Callback(error) => error,
    }
}

fn output(py: Python<'_>, times: Vec<f64>, states: Vec<Vec<f64>>) -> PyResult<Py<PyAny>> {
    let width = states.first().map_or(0, Vec::len);
    let array = Array2::from_shape_vec(
        (states.len(), width),
        states.into_iter().flatten().collect(),
    )
    .map_err(|error| PyValueError::new_err(error.to_string()))?;
    (times.into_pyarray(py), array.into_pyarray(py)).into_py_any(py)
}

/// Advance the coupled state by dt seconds from UTC Julian date jd.
#[pyfunction]
pub(super) fn rk4_step(
    py: Python<'_>,
    y: &Bound<'_, PyAny>,
    jd: f64,
    dt: f64,
    runtime: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    let y = numbers(py, y)?;
    let runtime = Runtime::from_py(py, runtime)?;
    // A single step holds the draw of step 0, like integrate over one step.
    runtime.body_disturbances.refresh(0);
    let result = rk4_vec(&y, jd, dt, &runtime).map_err(PyValueError::new_err)?;
    Ok(py_array(py, &result))
}

/// Try a step of h seconds from UTC Julian date jd. Return state, derivative and error norm.
#[pyfunction]
pub(super) fn dop853_attempt(
    py: Python<'_>,
    y: &Bound<'_, PyAny>,
    f: &Bound<'_, PyAny>,
    jd: f64,
    h: f64,
    runtime: &Bound<'_, PyAny>,
    rtol: f64,
    atol: &Bound<'_, PyAny>,
) -> PyResult<(Py<PyAny>, Py<PyAny>, f64)> {
    let y = numbers(py, y)?;
    let f = numbers(py, f)?;
    let atol = numbers(py, atol)?;
    if f.len() != y.len() || atol.len() != y.len() {
        return Err(PyValueError::new_err("DOP853 vector lengths differ"));
    }
    let runtime = Runtime::from_py(py, runtime)?;
    let (next, next_derivative, error) =
        dop853_vec(&y, &f, jd, h, &runtime, rtol, &atol).map_err(PyValueError::new_err)?;
    Ok((py_array(py, &next), py_array(py, &next_derivative), error))
}

/// Integrate by fixed RK4 steps of dt seconds from UTC Julian date jd to elapsed time tf (s).
#[pyfunction]
#[pyo3(signature=(y,jd,dt,tf,runtime,progress=false,progress_chunk_steps=500,record_every=1))]
pub(super) fn integrate_rk4(
    py: Python<'_>,
    y: &Bound<'_, PyAny>,
    jd: f64,
    dt: f64,
    tf: f64,
    runtime: &Bound<'_, PyAny>,
    progress: bool,
    progress_chunk_steps: usize,
    record_every: usize,
) -> PyResult<Py<PyAny>> {
    let y = numbers(py, y)?;
    let runtime = Runtime::from_py(py, runtime)?;
    let result = py.detach(move || {
        let mut poll = || -> PyResult<()> {
            check_interrupted()?;
            Python::attach(|py| py.check_signals())
        };
        integrate_rk4_native(
            y,
            jd,
            dt,
            tf,
            &runtime,
            progress,
            progress_chunk_steps,
            record_every,
            &mut poll,
        )
    });
    let (times, states) = result.map_err(integration_error)?;
    output(py, times, states)
}

/// Integrate with adaptive steps from UTC Julian date jd. All durations are in seconds.
#[pyfunction]
#[pyo3(signature=(y,jd,dt,tf,runtime,rtol,atol,max_step,min_step,progress=false,progress_chunk_steps=500,record_every=0))]
pub(super) fn integrate_dop853(
    py: Python<'_>,
    y: &Bound<'_, PyAny>,
    jd: f64,
    dt: f64,
    tf: f64,
    runtime: &Bound<'_, PyAny>,
    rtol: f64,
    atol: &Bound<'_, PyAny>,
    max_step: f64,
    min_step: f64,
    progress: bool,
    progress_chunk_steps: usize,
    record_every: usize,
) -> PyResult<Py<PyAny>> {
    let y = numbers(py, y)?;
    let atol = numbers(py, atol)?;
    let runtime = Runtime::from_py(py, runtime)?;
    let result = py.detach(move || {
        let mut poll = || -> PyResult<()> {
            check_interrupted()?;
            Python::attach(|py| py.check_signals())
        };
        integrate_dop853_native(
            y,
            jd,
            dt,
            tf,
            &runtime,
            rtol,
            atol,
            max_step,
            min_step,
            progress,
            progress_chunk_steps,
            record_every,
            &mut poll,
        )
    });
    let (times, states) = result.map_err(integration_error)?;
    output(py, times, states)
}

fn gcd(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

/// Emit the first-skipped-measurement warning recorded natively during the
/// loop, once Python is back in control.
pub(super) fn warn_first_skip(py: Python<'_>, first_skip: Option<(usize, f64)>) -> PyResult<()> {
    if let Some((sensor, time)) = first_skip {
        py.import("GenADCS.backends.shared.skipped_updates")?
            .call_method1("warn_first_skip", (sensor, time))?;
    }
    Ok(())
}

/// Run coupled orbit and attitude propagation from UTC Julian date for tf seconds.
#[pyfunction]
#[pyo3(signature=(y,jd,dt,tf,record_every,sensor_every,runtime,sensors,environment,seed=0,estimator=None,nees=false,adaptive=false,rtol=1e-9,atol=None,max_step=0.0,min_step=1e-6,progress=false,progress_chunk_steps=500,adcs=None,obc=None,ctrl_log_flags=0,mu=crate::earth_constants::EARTH_MU_M3_S2,model_runtime=None,model_adcs=None,estimator_models=None))]
pub(super) fn simulate_coupled(
    py: Python<'_>,
    y: &Bound<'_, PyAny>,
    jd: f64,
    dt: f64,
    tf: f64,
    record_every: usize,
    sensor_every: usize,
    runtime: &Bound<'_, PyAny>,
    sensors: &Bound<'_, PyAny>,
    environment: &Bound<'_, PyAny>,
    seed: u64,
    estimator: Option<&Bound<'_, PyAny>>,
    nees: bool,
    adaptive: bool,
    rtol: f64,
    atol: Option<&Bound<'_, PyAny>>,
    max_step: f64,
    min_step: f64,
    progress: bool,
    progress_chunk_steps: usize,
    adcs: Option<&Bound<'_, PyAny>>,
    obc: Option<&Bound<'_, PyAny>>,
    ctrl_log_flags: u32,
    mu: f64,
    model_runtime: Option<&Bound<'_, PyAny>>,
    model_adcs: Option<&Bound<'_, PyAny>>,
    estimator_models: Option<&Bound<'_, PyAny>>,
) -> PyResult<Py<PyAny>> {
    let y = numbers(py, y)?;
    let atol_vec = match atol {
        Some(a) => numbers(py, a)?,
        None => vec![1e-12],
    };
    let max_step = if max_step <= 0.0 { dt } else { max_step };
    let mut ephemerides = ephemeris_native::EphemerisCache::default();
    let runtime_py = runtime;
    let (mut sampler, mut runtime) = build_sampler_and_runtime(
        py,
        jd,
        runtime,
        sensors,
        environment,
        seed,
        estimator,
        nees,
        false,
        adcs,
        model_runtime,
        model_adcs,
        estimator_models,
        &mut ephemerides,
    )?;
    attach_orbit_estimator(py, &mut sampler, adcs)?;
    let sensor_interval = dt * sensor_every as f64;
    let obc_every: usize = active_obc(obc)?
        .and_then(|o| o.getattr("N").ok())
        .and_then(|v| v.extract::<usize>().ok())
        .unwrap_or(0);
    let obc_interval = dt * obc_every as f64;
    let mut ctrl_ctx = build_control_loop_context(
        py,
        &mut sampler,
        &runtime,
        adcs,
        obc,
        jd,
        sensor_interval,
        obc_interval,
        ctrl_log_flags,
        mu,
        runtime_py,
        estimator_models,
        &mut ephemerides,
        0,
    )?;
    let result = py.detach(move || {
        let mut poll = || -> PyResult<()> {
            check_interrupted()?;
            Python::attach(|py| py.check_signals())
        };
        let mut observe = |t: f64,
                           state: &[f64],
                           recorded: bool,
                           step: Option<usize>,
                           rt: &mut Runtime|
         -> Result<bool, String> {
            // Ticks follow the whole step count, never t over the tick interval.
            let t = step.map_or(t, |k| k as f64 * dt);
            let on_obc = tick_index(step, obc_every).is_some();
            let sensor_tick = tick_index(step, sensor_every);
            let on_sensor = sensor_tick.is_some();
            let mut mutated = false;
            if let Some(ctx) = ctrl_ctx.as_mut() {
                if on_obc || on_sensor {
                    ctx.step_state_machines(t, state, &mut sampler, rt, on_obc, on_sensor)?;
                    mutated = true;
                }
            }
            if let Some(tick) = sensor_tick {
                let requests = ctrl_ctx.as_ref().and_then(|ctx| ctx.requested_commands());
                sampler.sample_with_requests(state, t, tick, rt, requests)?;
                if let Some(ctx) = ctrl_ctx.as_mut() {
                    ctx.step_control(t, state, &sampler, rt)?;
                    mutated = true;
                }
            }
            if recorded {
                sampler.record(on_sensor);
                if let Some(ctx) = ctrl_ctx.as_mut() {
                    ctx.record(t, state)?;
                }
            }
            Ok(mutated)
        };
        // RK4 already observes every step. Adaptive propagation still has to
        // stop at ADCS and OBC ticks even when no output row is due.
        let traj = if adaptive {
            // Dense output handles recording, independently of the flight clocks.
            let stop_every = gcd(sensor_every, obc_every);
            integrate_dop853_scheduled(
                y,
                jd,
                dt,
                tf,
                &mut runtime,
                rtol,
                atol_vec,
                max_step,
                min_step,
                progress,
                progress_chunk_steps,
                stop_every,
                record_every,
                &mut poll,
                &mut observe,
            )
        } else {
            integrate_rk4_observed(
                y,
                jd,
                dt,
                tf,
                &mut runtime,
                progress,
                progress_chunk_steps,
                record_every,
                &mut poll,
                &mut observe,
            )
        };
        (traj, sampler, ctrl_ctx)
    });
    let (traj, sampler, ctrl_ctx) = result;
    // On failure, emit the skip warning best-effort so a warning-as-error
    // filter does not replace the integration error or KeyboardInterrupt.
    let (times, states) = match traj {
        Ok(pair) => {
            warn_first_skip(py, sampler.first_skip)?;
            pair
        }
        Err(error) => {
            let _ = warn_first_skip(py, sampler.first_skip);
            return Err(integration_error(error));
        }
    };
    let width = states.first().map_or(0, Vec::len);
    let array = Array2::from_shape_vec(
        (states.len(), width),
        states.into_iter().flatten().collect(),
    )
    .map_err(|error| PyValueError::new_err(error.to_string()))?;
    let samples_dict = sampler_to_pydict(py, sampler)?;
    if let Some(ctx) = ctrl_ctx.as_ref() {
        attach_control_logs_to_pydict(py, samples_dict.bind(py), ctx)?;
    }
    (times.into_pyarray(py), array.into_pyarray(py), samples_dict).into_py_any(py)
}

/// One satellite of a constellation, with everything its thread writes.
struct ConstellationMember {
    index: usize,
    state: Vec<f64>,
    runtime: Runtime,
    sampler: SimulationSampler,
    control: Option<ControlLoopContext>,
    workspace: Rk4Workspace,
    recorded: Vec<Vec<f64>>,
    sensor_every: usize,
    obc_every: usize,
}

/// Propagate multiple coupled states from the UTC epoch for tf seconds.
#[pyfunction]
#[pyo3(signature=(ys,jd,dt,tf,record_every,sensor_everys,runtimes,sensorss,environment,seeds,estimators,nees=false,progress=false,progress_chunk_steps=500,adcss=None,obcs=None,ctrl_log_flags=0,mu=crate::earth_constants::EARTH_MU_M3_S2,model_runtimes=None,model_adcss=None,threads=1))]
pub(super) fn simulate_constellation_coupled(
    py: Python<'_>,
    ys: Vec<Bound<'_, PyAny>>,
    jd: f64,
    dt: f64,
    tf: f64,
    record_every: usize,
    sensor_everys: Vec<usize>,
    runtimes: Vec<Bound<'_, PyAny>>,
    sensorss: Vec<Bound<'_, PyAny>>,
    environment: &Bound<'_, PyAny>,
    seeds: Vec<u64>,
    estimators: Vec<Option<Bound<'_, PyAny>>>,
    nees: bool,
    progress: bool,
    progress_chunk_steps: usize,
    adcss: Option<Vec<Option<Bound<'_, PyAny>>>>,
    obcs: Option<Vec<Option<Bound<'_, PyAny>>>>,
    ctrl_log_flags: u32,
    mu: f64,
    model_runtimes: Option<Vec<Option<Bound<'_, PyAny>>>>,
    model_adcss: Option<Vec<Option<Bound<'_, PyAny>>>>,
    threads: usize,
) -> PyResult<Py<PyAny>> {
    let n_sats = ys.len();
    if n_sats == 0 {
        return Err(PyValueError::new_err(
            "constellation must contain at least one satellite",
        ));
    }
    if runtimes.len() != n_sats
        || sensorss.len() != n_sats
        || seeds.len() != n_sats
        || estimators.len() != n_sats
        || sensor_everys.len() != n_sats
    {
        return Err(PyValueError::new_err(
            "constellation argument lengths must match",
        ));
    }
    if !dt.is_finite() || dt <= 0.0 || !tf.is_finite() || tf < 0.0 || record_every == 0 {
        return Err(PyValueError::new_err(
            "invalid constellation simulation interval",
        ));
    }

    let adcs_list = adcss.unwrap_or_else(|| vec![None; n_sats]);
    let obc_list = obcs.unwrap_or_else(|| vec![None; n_sats]);
    if adcs_list.len() != n_sats || obc_list.len() != n_sats {
        return Err(PyValueError::new_err("adcss/obcs lengths must match"));
    }
    let model_runtime_list = model_runtimes.unwrap_or_else(|| vec![None; n_sats]);
    let model_adcs_list = model_adcss.unwrap_or_else(|| vec![None; n_sats]);
    if model_runtime_list.len() != n_sats || model_adcs_list.len() != n_sats {
        return Err(PyValueError::new_err(
            "model_runtimes/model_adcss lengths must match",
        ));
    }

    let mut state_vecs = Vec::with_capacity(n_sats);
    let mut samplers = Vec::with_capacity(n_sats);
    let mut rt_vec = Vec::with_capacity(n_sats);
    let mut ctrl_ctxs = Vec::with_capacity(n_sats);
    let mut obc_everys = Vec::with_capacity(n_sats);
    let mut ephemerides = ephemeris_native::EphemerisCache::default();

    for i in 0..n_sats {
        let mut y = numbers(py, &ys[i])?;
        // One model per member: its controllers and its estimator assume it.
        let member_models: Option<Bound<'_, PyAny>> = match (
            model_runtime_list[i].as_ref().filter(|m| !m.is_none()),
            model_adcs_list[i].as_ref().filter(|m| !m.is_none()),
        ) {
            (Some(hardware), Some(model_adcs)) => {
                let entries = run_estimators(estimators[i].as_ref(), adcs_list[i].as_ref())?
                    .into_iter()
                    .map(|e| {
                        pyo3::types::PyTuple::new(py, [e, hardware.clone(), model_adcs.clone()])
                    })
                    .collect::<PyResult<Vec<_>>>()?;
                Some(pyo3::types::PyList::new(py, entries)?.into_any())
            }
            _ => None,
        };
        let (mut sampler, runtime) = build_sampler_and_runtime(
            py,
            jd,
            &runtimes[i],
            &sensorss[i],
            environment,
            seeds[i],
            estimators[i].as_ref(),
            nees,
            false,
            adcs_list[i].as_ref(),
            model_runtime_list[i].as_ref(),
            model_adcs_list[i].as_ref(),
            member_models.as_ref(),
            &mut ephemerides,
        )?;
        attach_orbit_estimator(py, &mut sampler, adcs_list[i].as_ref())?;
        runtime.validate().map_err(PyValueError::new_err)?;
        let expected = runtime.state_len();
        if y.len() != expected {
            return Err(PyValueError::new_err(format!(
                "coupled state must contain {expected} values"
            )));
        }
        if !runtime.wheel_commands.is_empty() {
            project_wheel_momentum(&mut y, &runtime).map_err(PyValueError::new_err)?;
        }
        check_integration_state(&y, runtime.radius, 0.0).map_err(PyValueError::new_err)?;
        let sensor_interval = dt * sensor_everys[i] as f64;
        let obc_every: usize = active_obc(obc_list[i].as_ref())?
            .and_then(|o| o.getattr("N").ok())
            .and_then(|v| v.extract::<usize>().ok())
            .unwrap_or(0);
        let obc_interval = dt * obc_every as f64;
        let ctrl_ctx = build_control_loop_context(
            py,
            &mut sampler,
            &runtime,
            adcs_list[i].as_ref(),
            obc_list[i].as_ref(),
            jd,
            sensor_interval,
            obc_interval,
            ctrl_log_flags,
            mu,
            &runtimes[i],
            member_models.as_ref(),
            &mut ephemerides,
            i,
        )?;
        state_vecs.push(y);
        samplers.push(sampler);
        rt_vec.push(runtime);
        ctrl_ctxs.push(ctrl_ctx);
        obc_everys.push(obc_every);
    }

    let (full, remainder) = super::split_duration(tf, dt);
    let total_steps = full + usize::from(remainder > 0.0);

    let (result, first_skips) = py.detach(
        #[allow(clippy::type_complexity)]
        move || -> (
            Result<_, IntegrationError<PyErr>>,
            Vec<Option<(usize, f64)>>,
        ) {
        let mut times = vec![0.0_f64];
        let mut recorded_states: Vec<Vec<Vec<f64>>> = (0..n_sats).map(|_| Vec::new()).collect();

        for s in 0..n_sats {
            let sensor_every = sensor_everys[s];
            let obc_every = obc_everys[s];
            let sensor_interval = dt * sensor_every as f64;
            let obc_interval = dt * obc_every as f64;
            rt_vec[s].body_disturbances.refresh(0);
            let on_obc = obc_every > 0;
            let on_sensor = sensor_every > 0;
            if let Some(ctx) = ctrl_ctxs[s].as_mut() {
                if on_obc || on_sensor {
                    if let Err(e) = ctx
                        .step_state_machines(0.0, &state_vecs[s], &mut samplers[s], &mut rt_vec[s], on_obc, on_sensor)
                        .map_err(IntegrationError::Native)
                    {
                        return (Err(e), samplers.iter().map(|s| s.first_skip).collect());
                    }
                }
            }
            if on_sensor {
                let requests = ctrl_ctxs[s].as_ref().and_then(|ctx| ctx.requested_commands());
                if let Err(e) = samplers[s]
                    .sample_with_requests(&state_vecs[s], 0.0, 0, &rt_vec[s], requests)
                    .map_err(|msg| IntegrationError::Native(format!("satellite {s}: {msg}")))
                {
                    return (Err(e), samplers.iter().map(|s| s.first_skip).collect());
                }
                if let Some(ctx) = ctrl_ctxs[s].as_mut() {
                    if let Err(e) = ctx
                        .step_control(0.0, &state_vecs[s], &samplers[s], &mut rt_vec[s])
                        .map_err(IntegrationError::Native)
                    {
                        return (Err(e), samplers.iter().map(|s| s.first_skip).collect());
                    }
                }
            }
            samplers[s].record(on_sensor);
            if let Some(ctx) = ctrl_ctxs[s].as_mut() {
                if let Err(e) = ctx
                    .record(0.0, &state_vecs[s])
                    .map_err(IntegrationError::Native)
                {
                    return (Err(e), samplers.iter().map(|s| s.first_skip).collect());
                }
            }
            recorded_states[s].push(state_vecs[s].clone());
            let _ = (sensor_interval, obc_interval);
        }

        for step in 1..=total_steps {
            if step % record_every == 0 || step == total_steps {
                times.push(if step == total_steps {
                    tf
                } else {
                    step as f64 * dt
                });
            }
        }
        // Members do not interact, so each one runs its whole span on one thread.
        let mut members: Vec<ConstellationMember> = Vec::with_capacity(n_sats);
        for (((state, runtime), (sampler, control)), (recorded, every)) in state_vecs
            .into_iter()
            .zip(rt_vec)
            .zip(samplers.into_iter().zip(ctrl_ctxs))
            .zip(
                recorded_states
                    .into_iter()
                    .zip(sensor_everys.into_iter().zip(obc_everys)),
            )
        {
            members.push(ConstellationMember {
                index: members.len(),
                workspace: Rk4Workspace::new(state.len()),
                state,
                runtime,
                sampler,
                control,
                recorded,
                sensor_every: every.0,
                obc_every: every.1,
            });
        }
        let advance = |m: &mut ConstellationMember, step: usize| -> Result<(), String> {
            let elapsed = step as f64 * dt;
            let h = if step == full { remainder } else { dt };
            let jd_step = jd + elapsed / 86_400.0;
            let t = if step < full { (step + 1) as f64 * dt } else { tf };
            let recorded = (step + 1).is_multiple_of(record_every) || step + 1 == total_steps;
            // Ticks follow the whole step count, never t over the tick interval.
            // The tf remainder step ends off the dt grid.
            let completed = (step < full).then_some(step + 1);

            rk4_into(&mut m.state, jd_step, h, &m.runtime, &mut m.workspace)?;
            check_integration_state(&m.state, m.runtime.radius, t)?;
            if let Some(n) = completed {
                m.runtime.body_disturbances.refresh(n as u64);
            }
            let on_obc = tick_index(completed, m.obc_every).is_some();
            let sensor_tick = tick_index(completed, m.sensor_every);
            let on_sensor = sensor_tick.is_some();
            if let Some(ctx) = m.control.as_mut() {
                if on_obc || on_sensor {
                    ctx.step_state_machines(
                        t,
                        &m.state,
                        &mut m.sampler,
                        &mut m.runtime,
                        on_obc,
                        on_sensor,
                    )?;
                }
            }
            if let Some(tick) = sensor_tick {
                let requests = m.control.as_ref().and_then(|ctx| ctx.requested_commands());
                m.sampler
                    .sample_with_requests(&m.state, t, tick, &m.runtime, requests)
                    .map_err(|msg| format!("satellite {}: {msg}", m.index))?;
                if let Some(ctx) = m.control.as_mut() {
                    ctx.step_control(t, &m.state, &m.sampler, &mut m.runtime)?;
                }
            }
            if recorded {
                m.sampler.record(on_sensor);
                if let Some(ctx) = m.control.as_mut() {
                    ctx.record(t, &m.state)?;
                }
                m.recorded.push(m.state.clone());
            }
            Ok(())
        };
        let started = std::time::Instant::now();
        let mut reported = 0usize;
        if let Err(e) = run_members(
            &mut members,
            total_steps,
            threads,
            advance,
            |member_steps| {
                check_interrupted()?;
                Python::attach(|py| py.check_signals())?;
                let completed = member_steps / n_sats;
                if progress
                    && completed != reported
                    && (completed - reported >= progress_chunk_steps || completed == total_steps)
                {
                    let secs = started.elapsed().as_secs_f64().max(1e-9);
                    write_progress(&format!(
                        "\rRunning Rust constellation ({} sats): {}/{} steps ({:.0} step/s)",
                        n_sats,
                        completed,
                        total_steps,
                        completed as f64 / secs
                    ));
                    reported = completed;
                }
                Ok(())
            },
        ) {
            return (Err(e), members.iter().map(|m| m.sampler.first_skip).collect());
        }
        if progress {
            write_progress("\n");
        }
        if let Some(last) = times.last_mut() {
            *last = tf;
        }
        (Ok((times, members)), Vec::new())
    });

    let (times, members) = match result {
        Ok(pair) => pair,
        Err(error) => {
            // Best-effort on failure so -W error cannot mask the real error.
            for first_skip in first_skips {
                let _ = warn_first_skip(py, first_skip);
            }
            return Err(integration_error(error));
        }
    };
    for member in &members {
        warn_first_skip(py, member.sampler.first_skip)?;
    }
    let out = pyo3::types::PyList::empty(py);
    for member in members {
        let states = member.recorded;
        let width = states.first().map_or(0, Vec::len);
        let array = Array2::from_shape_vec(
            (states.len(), width),
            states.into_iter().flatten().collect(),
        )
        .map_err(|error| PyValueError::new_err(error.to_string()))?;
        let samples_dict = sampler_to_pydict(py, member.sampler)?;
        if let Some(ctx) = member.control.as_ref() {
            attach_control_logs_to_pydict(py, samples_dict.bind(py), ctx)?;
        }
        out.append((
            times.clone().into_pyarray(py),
            array.into_pyarray(py),
            samples_dict,
        ))?;
    }
    out.into_py_any(py)
}
