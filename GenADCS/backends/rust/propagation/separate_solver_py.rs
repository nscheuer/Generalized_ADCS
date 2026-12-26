use numpy::{ndarray::Array2, IntoPyArray};
use pyo3::exceptions::{PyKeyboardInterrupt, PyValueError};
use pyo3::prelude::*;
use pyo3::IntoPyObjectExt;
use std::sync::atomic::Ordering;

use super::control_loop_py::{
    active_obc, attach_control_logs_to_pydict, build_control_loop_context,
};
use super::dynamics_py::numbers;
use super::propagators_py::warn_first_skip;
use super::sensor_sampling_py::{attach_orbit_estimator, build_sampler_and_runtime, sampler_to_pydict};
use super::separate_solver::{integrate_uncoupled_native, integrate_uncoupled_on_orbit};
use super::{tick_index, Runtime};

/// Propagate the orbit and the attitude separately from UTC Julian date jd for tf seconds in steps
/// of dt seconds. reference_mode -1 integrates the attitude with RK4; 0 (nadir), 1 (along-track) or
/// 2 (Sun pointing) prescribes it. Return elapsed times (s) and packed states.
#[pyfunction]
#[pyo3(signature=(y,jd,dt,tf,runtime,reference_mode=-1,progress=false,progress_chunk_steps=500,record_every=1))]
pub(super) fn integrate_uncoupled(
    py: Python<'_>,
    y: &Bound<'_, PyAny>,
    jd: f64,
    dt: f64,
    tf: f64,
    runtime: &Bound<'_, PyAny>,
    reference_mode: i32,
    progress: bool,
    progress_chunk_steps: usize,
    record_every: usize,
) -> PyResult<Py<PyAny>> {
    if progress_chunk_steps == 0 {
        return Err(PyValueError::new_err(
            "progress_chunk_steps must be positive",
        ));
    }
    let y = numbers(py, y)?;
    let ephemeris_path: Option<String> = if reference_mode == 2 {
        Some(runtime.getattr("ephemeris_path")?.extract()?)
    } else {
        None
    };
    let mut runtime = Runtime::from_py(py, runtime)?;
    if let Some(path) = ephemeris_path {
        if runtime.ephemeris.is_none() {
            runtime.ephemeris = Some(
                ephemeris_native::NativeEphemeris::from_path(std::path::Path::new(&path))
                    .map_err(PyValueError::new_err)?,
            );
        }
    }
    let (result, signal_error) = py.detach(move || {
        let mut signal_error = None;
        let result = integrate_uncoupled_native(
            y,
            jd,
            dt,
            tf,
            &mut runtime,
            reference_mode,
            progress,
            progress_chunk_steps,
            record_every,
            || {
                if super::propagators_py::INTERRUPTED.load(Ordering::Relaxed) {
                    signal_error = Some(PyKeyboardInterrupt::new_err("simulation interrupted"));
                    return false;
                }
                Python::attach(|py| match py.check_signals() {
                    Ok(()) => true,
                    Err(error) => {
                        signal_error = Some(error);
                        false
                    }
                })
            },
        );
        (result, signal_error)
    });
    if let Some(error) = signal_error {
        return Err(error);
    }
    let (times, states) = result.map_err(PyValueError::new_err)?;
    let width = states.first().map_or(0, Vec::len);
    let array = Array2::from_shape_vec(
        (states.len(), width),
        states.into_iter().flatten().collect(),
    )
    .map_err(|error| PyValueError::new_err(error.to_string()))?;
    Ok((times.into_pyarray(py), array.into_pyarray(py)).into_py_any(py)?)
}

/// Run separate orbit and attitude propagation from UTC Julian date for tf seconds.
#[pyfunction]
#[pyo3(signature=(y,jd,dt,tf,record_every,sensor_every,runtime,sensors,environment,seed=0,estimator=None,nees=false,reference_mode=-1,progress=false,progress_chunk_steps=500,adcs=None,obc=None,ctrl_log_flags=0,mu=crate::earth_constants::EARTH_MU_M3_S2,ignore_thruster_force=false,sgp4_tle=None,sgp4_residual_s=0.0,model_runtime=None,model_adcs=None,estimator_models=None))]
pub(super) fn simulate_uncoupled(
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
    reference_mode: i32,
    progress: bool,
    progress_chunk_steps: usize,
    adcs: Option<&Bound<'_, PyAny>>,
    obc: Option<&Bound<'_, PyAny>>,
    ctrl_log_flags: u32,
    mu: f64,
    ignore_thruster_force: bool,
    sgp4_tle: Option<(String, String)>,
    sgp4_residual_s: f64,
    model_runtime: Option<&Bound<'_, PyAny>>,
    model_adcs: Option<&Bound<'_, PyAny>>,
    estimator_models: Option<&Bound<'_, PyAny>>,
) -> PyResult<Py<PyAny>> {
    if progress_chunk_steps == 0 {
        return Err(PyValueError::new_err(
            "progress_chunk_steps must be positive",
        ));
    }
    let sgp4 = match sgp4_tle {
        Some((line1, line2)) => {
            let record = super::orbital_propagators::tle::tle_record(&line1, &line2, true)
                .map_err(PyValueError::new_err)?;
            super::orbital_propagators::sgp4_orbital_propagator::check_sgp4(record.init_error)
                .map_err(PyValueError::new_err)?;
            Some(record)
        }
        None => None,
    };
    let y = numbers(py, y)?;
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
        reference_mode == 2,
        adcs,
        model_runtime,
        model_adcs,
        estimator_models,
        &mut ephemerides,
    )?;
    attach_orbit_estimator(py, &mut sampler, adcs)?;
    sampler.ignore_thruster_force = ignore_thruster_force;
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
    let (result, sampler, ctrl_ctx, signal_error) = py.detach(move || {
        let mut signal_error = None;
        let mut observe =
            |t: f64,
             state: &[f64],
             recorded: bool,
             step: Option<usize>,
             rt: &mut Runtime|
             -> Result<(), String> {
                // Ticks follow the whole step count, never t over the tick interval.
                let t = step.map_or(t, |k| k as f64 * dt);
                let on_obc = tick_index(step, obc_every).is_some();
                let sensor_tick = tick_index(step, sensor_every);
                let on_sensor = sensor_tick.is_some();
                if let Some(ctx) = ctrl_ctx.as_mut() {
                    if on_obc || on_sensor {
                        ctx.step_state_machines(t, state, &mut sampler, rt, on_obc, on_sensor)?;
                    }
                }
                if let Some(tick) = sensor_tick {
                    let requests = ctrl_ctx.as_ref().and_then(|ctx| ctx.requested_commands());
                    sampler.sample_with_requests(state, t, tick, rt, requests)?;
                    if let Some(ctx) = ctrl_ctx.as_mut() {
                        ctx.step_control(t, state, &sampler, rt)?;
                    }
                }
                if recorded {
                    sampler.record(on_sensor);
                    if let Some(ctx) = ctrl_ctx.as_mut() {
                        ctx.record(t, state)?;
                    }
                }
                Ok(())
            };
        let result = integrate_uncoupled_on_orbit(
            y,
            jd,
            dt,
            tf,
            &mut runtime,
            reference_mode,
            progress,
            progress_chunk_steps,
            record_every,
            ignore_thruster_force,
            || {
                if super::propagators_py::INTERRUPTED.load(Ordering::Relaxed) {
                    signal_error = Some(PyKeyboardInterrupt::new_err("simulation interrupted"));
                    return false;
                }
                Python::attach(|py| match py.check_signals() {
                    Ok(()) => true,
                    Err(error) => {
                        signal_error = Some(error);
                        false
                    }
                })
            },
            &mut observe,
            sgp4.as_ref().map(|record| (record, sgp4_residual_s)),
        );
        (result, sampler, ctrl_ctx, signal_error)
    });
    // On failure or interruption, warn best-effort so -W error cannot mask
    // the original error or KeyboardInterrupt.
    if let Some(error) = signal_error {
        let _ = warn_first_skip(py, sampler.first_skip);
        return Err(error);
    }
    let (times, states) = match result {
        Ok(pair) => {
            warn_first_skip(py, sampler.first_skip)?;
            pair
        }
        Err(error) => {
            let _ = warn_first_skip(py, sampler.first_skip);
            return Err(PyValueError::new_err(error));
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
    Ok((times.into_pyarray(py), array.into_pyarray(py), samples_dict).into_py_any(py)?)
}

/// Propagate the orbit and the attitude separately from UTC Julian date jd for tf seconds in steps
/// of dt seconds. reference_mode -1 integrates the attitude with RK4; 0 (nadir), 1 (along-track) or
/// 2 (Sun pointing) prescribes it. Return elapsed times (s) and packed states.
#[pyfunction]
#[pyo3(signature=(y,jd,dt,tf,runtime,reference_mode=-1,progress=false,progress_chunk_steps=500,record_every=1))]
pub(super) fn integrate_separate(
    py: Python<'_>,
    y: &Bound<'_, PyAny>,
    jd: f64,
    dt: f64,
    tf: f64,
    runtime: &Bound<'_, PyAny>,
    reference_mode: i32,
    progress: bool,
    progress_chunk_steps: usize,
    record_every: usize,
) -> PyResult<Py<PyAny>> {
    integrate_uncoupled(
        py,
        y,
        jd,
        dt,
        tf,
        runtime,
        reference_mode,
        progress,
        progress_chunk_steps,
        record_every,
    )
}
