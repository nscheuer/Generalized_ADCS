use numpy::{IntoPyArray, PyReadonlyArray1, PyReadonlyArray2, ToPyArray};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};

/// Indices of the rows of `times` that end a whole step `k` with `k % every == 0`.
#[pyfunction]
pub fn recorded_rows(
    py: Python<'_>,
    times: PyReadonlyArray1<'_, f64>,
    dt: f64,
    every: usize,
) -> PyResult<PyObject> {
    let rows = crate::simulate::recorded_rows(&times.as_array().to_vec(), dt, every)
        .map_err(PyValueError::new_err)?;
    Ok(rows.into_pyarray(py).into_py(py))
}

#[pyfunction]
#[pyo3(signature=(satellite,environment,dynamics,state,solver,backend="Rust",resultsformat=None,seed=0,model_runtime=None,model_adcs=None,estimator_models=None))]
#[allow(clippy::too_many_arguments)]
pub fn simulate(
    py: Python<'_>,
    satellite: PyObject,
    environment: PyObject,
    dynamics: PyObject,
    mut state: PyObject,
    mut solver: PyObject,
    backend: &str,
    resultsformat: Option<PyObject>,
    seed: u64,
    model_runtime: Option<PyObject>,
    model_adcs: Option<PyObject>,
    estimator_models: Option<PyObject>,
) -> PyResult<PyObject> {
    // A model satellite's prepared hardware and ADCS for the controllers,
    // and the model each estimator owns (see simulate.py). No keyword is
    // passed on without a model.
    let model_kwargs = PyDict::new(py);
    if let Some(value) = model_runtime.filter(|v| !v.is_none(py)) {
        model_kwargs.set_item("model_runtime", value)?;
    }
    if let Some(value) = model_adcs.filter(|v| !v.is_none(py)) {
        model_kwargs.set_item("model_adcs", value)?;
    }
    if let Some(value) = estimator_models.filter(|v| !v.is_none(py)) {
        model_kwargs.set_item("estimator_models", value)?;
    }
    if !backend.eq_ignore_ascii_case("rust") {
        return Err(PyValueError::new_err("backend must be 'rust'"));
    }
    let solver_name = solver.as_ref(py).get_type().name()?;
    if solver_name == "Solver" && !solver.as_ref(py).getattr("coupled")?.is_none() {
        solver = solver.as_ref(py).getattr("coupled")?.into_py(py);
    }
    let solver_name = solver.as_ref(py).get_type().name()?;
    let is_coupled = !solver.is_none(py) && solver_name == "CoupledSolver";
    let is_split = !solver.is_none(py)
        && solver_name == "Solver"
        && !solver.as_ref(py).getattr("orbital")?.is_none()
        && !solver.as_ref(py).getattr("attitude")?.is_none();
    if !is_coupled && !is_split {
        return Err(PyTypeError::new_err(
            "solver must be a CoupledSolver or a split Solver",
        ));
    }
    let rust_states = py.import("GenADCS.backends.rust.state")?;
    if !state
        .as_ref(py)
        .is_instance(rust_states.getattr("State")?)?
    {
        state = rust_states
            .getattr("State")?
            .call_method1("from_python", (state,))?
            .into_py(py);
    }
    let solver_ref = solver.as_ref(py);
    let mode = if is_coupled { "coupled" } else { "split" };
    let tf: f64 = solver_ref.getattr("tf")?.extract()?;
    let mut format = match resultsformat {
        Some(value) => value,
        None => py
            .import("GenADCS.backends.shared.simulationresult.resultsformat")?
            .getattr("ResultsFormat")?
            .call0()?
            .into_py(py),
    };
    let adcs = satellite.as_ref(py).getattr("adcs")?;
    let sensor_n: usize = adcs.getattr("N")?.extract()?;
    if sensor_n == 0 {
        return Err(PyValueError::new_err("ADCSSubsystem.N must be positive"));
    }
    let estimator = adcs.getattr("estimator")?.into_py(py);
    if !estimator.is_none(py) {
        let flags = PyDict::new(py);
        for name in estimator.as_ref(py).getattr("record")?.iter()? {
            flags.set_item(name?, true)?;
        }
        format = py
            .import("dataclasses")?
            .getattr("replace")?
            .call((format,), Some(flags))?
            .into_py(py);
    }
    if adcs.hasattr("orbit_estimator")? && !adcs.getattr("orbit_estimator")?.is_none() {
        let flags = PyDict::new(py);
        for name in adcs.getattr("orbit_estimator")?.getattr("record")?.iter()? {
            flags.set_item(name?, true)?;
        }
        format = py
            .import("dataclasses")?
            .getattr("replace")?
            .call((format,), Some(flags))?
            .into_py(py);
    }
    let n: usize = format.as_ref(py).getattr("N")?.extract()?;
    let kwargs = PyDict::new(py);
    kwargs.set_item("progress", solver_ref.getattr("progress")?)?;
    kwargs.set_item(
        "progress_chunk_steps",
        solver_ref.getattr("progress_chunk_steps")?,
    )?;
    if n == 0 {
        return Err(PyValueError::new_err("ResultsFormat.N must be positive"));
    }
    let has_sensor = !adcs.getattr("sensors")?.is_none() && adcs.getattr("sensors")?.len()? > 0;
    let has_ctrl = adcs.hasattr("controller")? && !adcs.getattr("controller")?.is_none();
    let has_adcs_sm = adcs.hasattr("state_machine")? && !adcs.getattr("state_machine")?.is_none();
    let sat_ref = satellite.as_ref(py);
    let obc = if sat_ref.hasattr("obc")? {
        sat_ref.getattr("obc")?
    } else {
        py.None().into_ref(py)
    };
    // An OBC without a state machine has no modes and takes no part in the loop.
    let has_obc = !obc.is_none() && !obc.getattr("state_machine")?.is_none();
    let obc_n: usize = if has_obc && obc.hasattr("N")? {
        obc.getattr("N")?.extract::<usize>()?
    } else {
        0
    };
    let has_control_or_sm = has_ctrl || has_adcs_sm || has_obc;
    let gcd = |mut a: usize, mut b: usize| -> usize {
        while b != 0 {
            let r = a % b;
            a = b;
            b = r;
        }
        a
    };
    let mut stride = if has_sensor || !estimator.is_none(py) || has_ctrl || has_adcs_sm {
        gcd(n, sensor_n)
    } else {
        n
    };
    if obc_n > 0 {
        stride = gcd(stride, obc_n);
    }
    kwargs.set_item("record_every", stride)?;
    let environment_for_record = environment.clone_ref(py);
    let dynamics_for_record = dynamics.clone_ref(py);
    let satellite_for_record = satellite.clone_ref(py);
    let initial_orbit = state.as_ref(py).getattr("orbit")?;
    let epoch_jd: f64 = initial_orbit.getattr("julian_date")?.extract()?;
    let progress = solver_ref.getattr("progress")?;
    let progress_chunk_steps = solver_ref.getattr("progress_chunk_steps")?;
    let nees = format
        .as_ref(py)
        .getattr("normalized_estimation_error_squared")?;
    let coupled_mod = py.import("GenADCS.backends.rust.propagation.coupled_propagators._coupled")?;
    let prepared = py
        .import("GenADCS.backends.rust.propagation.coupled_propagators._coupled_dynamics")?
        .getattr("_prepare")?
        .call1((
            satellite_for_record.as_ref(py),
            environment_for_record.as_ref(py),
            dynamics_for_record.as_ref(py),
        ))?;
    let wheel_count: usize = prepared.getattr("wheel_commands")?.len()?;
    let initial = py
        .import("GenADCS.backends.rust.propagation.coupled_propagators._state_layout")?
        .getattr("pack_state")?
        .call1((state.as_ref(py), wheel_count))?;

    let fmt_ref = format.as_ref(py);
    let mut ctrl_log_flags: u32 = 0;
    for (attr, bit) in [
        ("goal_attitude", 1u32),
        ("goal_rate", 2u32),
        ("feedforward_torque", 4u32),
        ("feedforward_attitude", 8u32),
        ("feedforward_rate", 16u32),
        ("reference_torque", 32u32),
        ("commanded_wheel_torque", 64u32),
        ("commanded_magnetic_dipole", 128u32),
        ("mode_transitions", 256u32),
        ("thruster_enabled", 512u32),
    ] {
        if fmt_ref.hasattr(attr)? && fmt_ref.getattr(attr)?.extract::<bool>().unwrap_or(false) {
            ctrl_log_flags |= bit;
        }
    }
    let mu: f64 = prepared.getattr("mu")?.extract()?;
    let eff_sensor_every = if has_sensor || !estimator.is_none(py) || has_control_or_sm {
        sensor_n
    } else {
        0
    };

    // The split solver with ignore_thruster_force applies no thruster force.
    let thruster_force_applied: bool = mode == "coupled"
        || !(solver_ref.hasattr("ignore_thruster_force")?
            && solver_ref
                .getattr("ignore_thruster_force")?
                .extract::<bool>()
                .unwrap_or(false));
    let (dt, result): (f64, &PyAny) = if mode == "coupled" {
        let propagator = solver_ref.getattr("propagator")?;
        let prop_name = propagator.get_type().name()?;
        let adaptive = match prop_name {
            "CoupledDOP853Propagator" => true,
            "CoupledRK4Propagator" => false,
            _ => {
                return Err(PyTypeError::new_err(
                    "Rust coupled simulation requires CoupledRK4Propagator or CoupledDOP853Propagator",
                ))
            }
        };
        let dt: f64 = propagator.getattr("dt")?.extract()?;
        let (rtol, atol, max_step, min_step): (f64, PyObject, f64, f64) = if adaptive {
            let scalar_atol: bool = propagator.getattr("_scalar_atol")?.extract()?;
            let prop_atol = propagator.getattr("atol")?;
            let atol = if scalar_atol {
                py.import("numpy")?
                    .getattr("array")?
                    .call1(([prop_atol.get_item(0)?.extract::<f64>()?],),)?
                    .into_py(py)
            } else {
                prop_atol.into_py(py)
            };
            (
                propagator.getattr("rtol")?.extract()?,
                atol,
                propagator.getattr("max_step")?.extract()?,
                propagator.getattr("min_step")?.extract()?,
            )
        } else {
            (
                1e-9,
                py.import("numpy")?.getattr("array")?.call1(([1e-12_f64],))?.into_py(py),
                dt,
                1e-6,
            )
        };
        let args = PyTuple::new(
            py,
            [
                initial.into_py(py),
                epoch_jd.into_py(py),
                dt.into_py(py),
                tf.into_py(py),
                stride.into_py(py),
                eff_sensor_every.into_py(py),
                prepared.into_py(py),
                adcs.getattr("sensors")?.into_py(py),
                environment_for_record.clone_ref(py),
                seed.into_py(py),
                estimator.clone_ref(py),
                nees.into_py(py),
                adaptive.into_py(py),
                rtol.into_py(py),
                atol,
                max_step.into_py(py),
                min_step.into_py(py),
                progress.into_py(py),
                progress_chunk_steps.into_py(py),
                adcs.into_py(py),
                obc.into_py(py),
                ctrl_log_flags.into_py(py),
                mu.into_py(py),
            ],
        );
        let res = coupled_mod
            .getattr("simulate_coupled")?
            .call(args, Some(model_kwargs))?;
        (dt, res)
    } else {
        let orbital = solver_ref.getattr("orbital")?;
        let attitude = solver_ref.getattr("attitude")?;
        let orbital_propagator = orbital.getattr("propagator")?;
        let orbital_type = orbital_propagator.get_type().name()?;
        if orbital_type != "KeplerianOrbitalPropagator" && orbital_type != "SGP4OrbitalPropagator" {
            return Err(PyTypeError::new_err(
                "Rust split simulation requires KeplerianOrbitalPropagator or SGP4OrbitalPropagator",
            ));
        }
        // SGP4: fit or reuse the propagator's TLE (B* from a drag force or
        // torque if any) before the native loop. Keep the signed seconds lost
        // to Julian date rounding separate from the simulation clock.
        let mut sgp4_residual_s = 0.0_f64;
        let sgp4_tle: PyObject = if orbital_type == "SGP4OrbitalPropagator" {
            let has_drag = prepared.getattr("drag_force")?.is_true()?
                || prepared.getattr("drag_torque")?.is_true()?;
            let bstar: PyObject = if has_drag {
                coupled_mod
                    .getattr("average_bstar")?
                    .call1((
                        prepared.getattr("areas")?,
                        prepared.getattr("drag_coefficients")?,
                        prepared.getattr("mass")?,
                    ))?
                    .into_py(py)
            } else {
                py.None()
            };
            let (_, residual_s): (f64, f64) = py
                .import("GenADCS.backends.shared._sgp4_time")?
                .call_method1("start_epoch", (initial_orbit,))?
                .extract()?;
            sgp4_residual_s = residual_s;
            orbital_propagator.call_method1("bind", (initial_orbit, bstar))?;
            let lines: (String, String) = orbital_propagator.getattr("tle")?.extract()?;
            lines.into_py(py)
        } else {
            py.None()
        };
        let dt: f64 = orbital.getattr("dt")?.extract()?;
        let attitude_propagator = attitude.getattr("propagator")?;
        let attitude_type = attitude_propagator.get_type().name()?;
        let reference_mode: i32 = if attitude_type == "ReferenceAttitudePropagator" {
            let mode = attitude_propagator.getattr("mode")?;
            if let Ok(value) = mode.extract::<i32>() {
                value
            } else {
                match mode.extract::<String>()?.as_str() {
                    "nadir" | "nadir-pointing" => 0,
                    "along-track" => 1,
                    "sun" | "sun-pointing" => 2,
                    other => {
                        return Err(PyValueError::new_err(format!(
                            "unsupported reference attitude mode {other:?}"
                        )))
                    }
                }
            }
        } else if attitude_type == "RK4AttitudePropagator" {
            -1
        } else {
            return Err(PyTypeError::new_err(
                "Rust split simulation requires RK4AttitudePropagator or ReferenceAttitudePropagator",
            ));
        };
        let ignore_thruster_force: bool = if solver_ref.hasattr("ignore_thruster_force")? {
            solver_ref.getattr("ignore_thruster_force")?.extract()?
        } else {
            false
        };
        let args = PyTuple::new(
            py,
            [
                initial.into_py(py),
                epoch_jd.into_py(py),
                dt.into_py(py),
                tf.into_py(py),
                stride.into_py(py),
                eff_sensor_every.into_py(py),
                prepared.into_py(py),
                adcs.getattr("sensors")?.into_py(py),
                environment_for_record.clone_ref(py),
                seed.into_py(py),
                estimator.clone_ref(py),
                nees.into_py(py),
                reference_mode.into_py(py),
                progress.into_py(py),
                progress_chunk_steps.into_py(py),
                adcs.into_py(py),
                obc.into_py(py),
                ctrl_log_flags.into_py(py),
                mu.into_py(py),
                ignore_thruster_force.into_py(py),
                sgp4_tle,
                sgp4_residual_s.into_py(py),
            ],
        );
        let res = coupled_mod
            .getattr("simulate_uncoupled")?
            .call(args, Some(model_kwargs))?;
        (dt, res)
    };
    let trajectory = result.downcast::<PyTuple>().map_err(|_| {
        PyValueError::new_err("native simulation must return times, states, and samples")
    })?;
    if trajectory.len() != 3 {
        return Err(PyValueError::new_err(
            "native simulation must return times, states, and samples",
        ));
    }
    let times = trajectory.get_item(0)?.into_py(py);
    let vectors = trajectory.get_item(1)?;
    let samples = trajectory.get_item(2)?;
    let time_array: PyReadonlyArray1<'_, f64> = times.as_ref(py).extract()?;
    let state_array: PyReadonlyArray2<'_, f64> = vectors.extract()?;
    let time_values = time_array.as_array();
    let state_values = state_array.as_array();
    if time_values.is_empty()
        || state_values.nrows() != time_values.len()
        || state_values.ncols() < 13
        || time_values.iter().any(|t| !t.is_finite())
    {
        return Err(PyValueError::new_err(
            "trajectory arrays must be non-empty, rectangular and aligned",
        ));
    }
    let rows = crate::simulate::recorded_rows(&time_values.to_vec(), dt, n)
        .map_err(PyValueError::new_err)?;
    let row_indices = rows.to_pyarray(py);
    let all_rows = rows.len() == time_values.len();
    let sampled_times = if all_rows {
        times.as_ref(py)
    } else {
        times.as_ref(py).get_item(row_indices)?
    };
    let sampled_vectors = if all_rows {
        vectors
    } else {
        vectors.get_item(row_indices)?
    };
    let selected = PyDict::new(py);
    if has_sensor || !estimator.is_none(py) || has_control_or_sm {
        for (key, value) in samples.downcast::<PyDict>()? {
            selected.set_item(
                key,
                if all_rows {
                    value
                } else {
                    value.get_item(row_indices)?
                },
            )?;
        }
    } else {
        let empty = numpy::ndarray::Array2::<f64>::zeros((rows.len(), 0)).into_pyarray(py);
        for name in [
            "gyroscope",
            "magnetometer",
            "autonomous_star_tracker",
            "coarse_sun_sensor",
            "fine_sun_sensor",
            "fine_earth_sensor",
            "gnss",
            "accelerometer",
        ] {
            for suffix in ["clean", "reading"] {
                selected.set_item(format!("{name}_{suffix}"), empty)?;
            }
        }
    }
    // No estimator anywhere (neither a subsystem estimator nor a mode-selected
    // one) but a core estimate field requested: record NaN rows at the
    // standard MEKF widths, matching the C++ backend (whose sampler allocates
    // the estimate columns whenever one of the five core fields is present).
    // The samples dict already carries the estimate keys whenever the sampler
    // holds an estimate, so its absence is the exact signal. Without a core
    // field the keys stay absent and record() raises "requires an estimator".
    if !selected.contains("estimated_attitude")? {
        let wants = |name: &str| -> bool {
            fmt_ref
                .getattr(name)
                .ok()
                .and_then(|v| v.extract::<bool>().ok())
                .unwrap_or(false)
        };
        let core = [
            "estimated_attitude",
            "estimated_rate",
            "estimated_covariance",
            "estimated_attitude_covariance",
            "estimated_rate_covariance",
        ];
        if core.iter().any(|name| wants(name)) {
            let n_rows = if all_rows { time_values.len() } else { rows.len() };
            let mut n_fine = 0usize;
            let sensors = adcs.getattr("sensors")?;
            for sensor in sensors.iter()? {
                let name = sensor?.get_type().name()?;
                if name == "FineSunSensor" || name == "FineEarthSensor" {
                    n_fine += 1;
                }
            }
            let widths: [(&str, usize); 12] = [
                ("estimated_attitude", 4),
                ("estimated_rate", 3),
                ("estimated_covariance", 36),
                ("estimated_attitude_covariance", 9),
                ("estimated_rate_covariance", 9),
                ("measurement_innovation", 3),
                ("measurement_innovation_covariance", 9),
                ("normalized_innovation_squared", 1),
                ("normalized_estimation_error_squared", 1),
                ("measurement_residual", 3),
                ("kalman_gain", 18),
                ("expected_reading_missing", n_fine),
            ];
            for (name, width) in widths {
                if wants(name) {
                    let arr =
                        numpy::ndarray::Array2::<f64>::from_elem((n_rows, width), f64::NAN);
                    selected.set_item(name, arr.into_pyarray(py))?;
                }
            }
        }
    }
    let record_kwargs = PyDict::new(py);
    record_kwargs.set_item("seed", seed)?;
    record_kwargs.set_item("dt", dt)?;
    record_kwargs.set_item("thruster_force_applied", thruster_force_applied)?;
    let result = py
        .import("GenADCS.backends.shared.simulationresult.record")?
        .getattr("record_samples")?
        .call(
            (
                sampled_times,
                sampled_vectors,
                format,
                satellite_for_record,
                environment_for_record,
                dynamics_for_record,
                epoch_jd,
                backend,
                selected,
            ),
            Some(&record_kwargs),
        )?;
    Ok(result.into_py(py))
}
