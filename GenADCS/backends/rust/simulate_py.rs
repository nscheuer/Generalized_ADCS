use numpy::{IntoPyArray, PyReadonlyArray1, PyReadonlyArray2, ToPyArray};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};
use pyo3::IntoPyObjectExt;

/// Indices of the rows of `times_s` that end a whole step `k` with `k % every == 0`.
#[pyfunction]
pub fn recorded_rows(
    py: Python<'_>,
    times_s: PyReadonlyArray1<'_, f64>,
    dt: f64,
    every: usize,
) -> PyResult<Py<PyAny>> {
    let rows = crate::simulate::recorded_rows(&times_s.as_array().to_vec(), dt, every)
        .map_err(PyValueError::new_err)?;
    Ok(rows.into_pyarray(py).into_any().unbind())
}

/// The prepared model hardware and ADCS for the controllers, and the model each
/// estimator owns (see simulate.py). No keyword is passed on without a model.
fn model_kwargs<'py>(
    py: Python<'py>,
    model_runtime: Option<Py<PyAny>>,
    model_adcs: Option<Py<PyAny>>,
    estimator_models: Option<Py<PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let kwargs = PyDict::new(py);
    for (name, value) in [
        ("model_runtime", model_runtime),
        ("model_adcs", model_adcs),
        ("estimator_models", estimator_models),
    ] {
        if let Some(value) = value.filter(|v| !v.is_none(py)) {
            kwargs.set_item(name, value)?;
        }
    }
    Ok(kwargs)
}

/// The CoupledSolver or split Solver to run, and whether it is coupled.
fn select_solver(mut solver: Bound<'_, PyAny>) -> PyResult<(Bound<'_, PyAny>, bool)> {
    let solver_name = solver.get_type().name()?.extract::<String>()?;
    if solver_name == "Solver" && !solver.getattr("coupled")?.is_none() {
        solver = solver.getattr("coupled")?;
    }
    let solver_name = solver.get_type().name()?.extract::<String>()?;
    let is_coupled = !solver.is_none() && solver_name == "CoupledSolver";
    let is_split = !solver.is_none()
        && solver_name == "Solver"
        && !solver.getattr("orbital")?.is_none()
        && !solver.getattr("attitude")?.is_none();
    if !is_coupled && !is_split {
        return Err(PyTypeError::new_err(
            "solver must be a CoupledSolver or a split Solver",
        ));
    }
    Ok((solver, is_coupled))
}

/// The state as the Rust backend's State, converted when it is another one.
fn to_rust_state<'py>(py: Python<'py>, state: Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let class = py.import("GenADCS.backends.rust.state")?.getattr("State")?;
    if state.is_instance(&class)? {
        Ok(state)
    } else {
        class.call_method1("from_python", (state,))
    }
}

/// Turn on the result fields that `estimator` records.
fn add_estimator_record<'py>(
    py: Python<'py>,
    format: Bound<'py, PyAny>,
    estimator: &Bound<'_, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let flags = PyDict::new(py);
    for name in pyo3::types::PyIterator::from_object(&estimator.getattr("record")?)? {
        flags.set_item(name?, true)?;
    }
    py.import("dataclasses")?
        .getattr("replace")?
        .call((format,), Some(&flags))
}

/// The attribute `name`, when the object has it and it is not None.
fn optional_attr<'py>(
    object: &'py Bound<'py, PyAny>,
    name: &str,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    if !object.hasattr(name)? {
        return Ok(None);
    }
    Ok(Some(object.getattr(name)?).filter(|value| !value.is_none()))
}

/// Whether the loop samples the sensors: there are sensors or something that
/// acts on the samples.
fn takes_samples(
    flight: &Bound<'_, PyAny>,
    adcs: &Bound<'_, PyAny>,
    estimator: &Bound<'_, PyAny>,
    obc: Option<&Bound<'_, PyAny>>,
) -> PyResult<bool> {
    // The flight view carries _wheel_speed_config when wheel momentum is
    // measured; sampling must run even with no sensors/estimator/controller.
    let has_wheel_speed =
        flight.hasattr("_wheel_speed_config")? && !flight.getattr("_wheel_speed_config")?.is_none();
    let has_sensor = !adcs.getattr("sensors")?.is_none() && adcs.getattr("sensors")?.len()? > 0;
    let has_ctrl = optional_attr(adcs, "controller")?.is_some();
    let has_adcs_sm = optional_attr(adcs, "state_machine")?.is_some();
    // An OBC without a state machine has no modes and takes no part in the loop.
    let has_obc = match obc {
        Some(obc) => !obc.getattr("state_machine")?.is_none(),
        None => false,
    };
    Ok(has_wheel_speed || has_sensor || !estimator.is_none() || has_ctrl || has_adcs_sm || has_obc)
}

/// Inputs that the coupled and the split native loops share.
struct RunInputs<'py> {
    /// Module with the native loops.
    coupled_mod: Bound<'py, PyModule>,
    solver: Bound<'py, PyAny>,
    environment: Bound<'py, PyAny>,
    adcs: Bound<'py, PyAny>,
    estimator: Bound<'py, PyAny>,
    /// None when the satellite has no OBC.
    obc: Bound<'py, PyAny>,
    orbit: Bound<'py, PyAny>,
    /// Hardware and dynamics prepared for the native code.
    prepared: Bound<'py, PyAny>,
    initial: Bound<'py, PyAny>,
    epoch_jd: f64,
    tf: f64,
    /// Steps between recorded rows.
    record_every: usize,
    /// Steps between sensor samples, or 0 to take none.
    sensor_every: usize,
    seed: u64,
    nees: Bound<'py, PyAny>,
    progress: Bound<'py, PyAny>,
    progress_chunk_steps: Bound<'py, PyAny>,
    ctrl_log_flags: u32,
    mu: f64,
    model_kwargs: Bound<'py, PyDict>,
}

impl<'py> RunInputs<'py> {
    /// Call the native loop `name`. Its own arguments go between the shared
    /// ones (`solver_args`) and after them (`last_args`).
    fn call(
        &self,
        py: Python<'py>,
        name: &str,
        dt: f64,
        solver_args: Vec<Py<PyAny>>,
        last_args: Vec<Py<PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let mut args = vec![
            (&self.initial).into_py_any(py)?,
            self.epoch_jd.into_py_any(py)?,
            dt.into_py_any(py)?,
            self.tf.into_py_any(py)?,
            self.record_every.into_py_any(py)?,
            self.sensor_every.into_py_any(py)?,
            (&self.prepared).into_py_any(py)?,
            self.adcs.getattr("sensors")?.into_py_any(py)?,
            (&self.environment).into_py_any(py)?,
            self.seed.into_py_any(py)?,
            (&self.estimator).into_py_any(py)?,
            (&self.nees).into_py_any(py)?,
        ];
        args.extend(solver_args);
        args.extend([
            (&self.progress).into_py_any(py)?,
            (&self.progress_chunk_steps).into_py_any(py)?,
            (&self.adcs).into_py_any(py)?,
            (&self.obc).into_py_any(py)?,
            self.ctrl_log_flags.into_py_any(py)?,
            self.mu.into_py_any(py)?,
        ]);
        args.extend(last_args);
        self.coupled_mod
            .getattr(name)?
            .call(PyTuple::new(py, args)?, Some(&self.model_kwargs))
    }
}

/// Options shared by the two solver families. The native loop parses progress
/// settings, including callback objects, when it prepares its arguments.
#[derive(FromPyObject)]
struct SolverSettings<'py> {
    tf: f64,
    progress: Bound<'py, PyAny>,
    progress_chunk_steps: Bound<'py, PyAny>,
}

/// DOP853 only. RK4 propagators need none of these attributes.
#[derive(FromPyObject)]
struct AdaptiveSettings<'py> {
    #[pyo3(attribute("_scalar_atol"))]
    scalar_atol: bool,
    atol: Bound<'py, PyAny>,
    rtol: f64,
    max_step: f64,
    min_step: f64,
}

/// Run the coupled loop. Returns the step size and the native result.
fn run_coupled<'py>(
    py: Python<'py>,
    inputs: &RunInputs<'py>,
) -> PyResult<(f64, Bound<'py, PyAny>)> {
    let propagator = inputs.solver.getattr("propagator")?;
    let adaptive =
        match propagator.get_type().name()?.extract::<String>()? {
            name if name == "CoupledDOP853Propagator" => true,
            name if name == "CoupledRK4Propagator" => false,
            _ => return Err(PyTypeError::new_err(
                "Rust coupled simulation requires CoupledRK4Propagator or CoupledDOP853Propagator",
            )),
        };
    let dt: f64 = propagator.getattr("dt")?.extract()?;
    let array = |value: f64| py.import("numpy")?.getattr("array")?.call1(([value],));
    // RK4 ignores the tolerances and step limits.
    let (rtol, atol, max_step, min_step): (f64, Bound<'_, PyAny>, f64, f64) = if adaptive {
        let settings: AdaptiveSettings<'_> = propagator.extract()?;
        let atol = if settings.scalar_atol {
            array(settings.atol.get_item(0)?.extract::<f64>()?)?
        } else {
            settings.atol
        };
        (settings.rtol, atol, settings.max_step, settings.min_step)
    } else {
        (1e-9, array(1e-12)?, dt, 1e-6)
    };
    let solver_args = vec![
        adaptive.into_py_any(py)?,
        rtol.into_py_any(py)?,
        atol.into_py_any(py)?,
        max_step.into_py_any(py)?,
        min_step.into_py_any(py)?,
    ];
    let result = inputs.call(py, "simulate_coupled", dt, solver_args, Vec::new())?;
    Ok((dt, result))
}

/// Run the split loop. Returns the step size and the native result.
fn run_split<'py>(py: Python<'py>, inputs: &RunInputs<'py>) -> PyResult<(f64, Bound<'py, PyAny>)> {
    let orbital = inputs.solver.getattr("orbital")?;
    let attitude = inputs.solver.getattr("attitude")?;
    let orbital_propagator = orbital.getattr("propagator")?;
    let (sgp4_tle, sgp4_residual_s) = match orbital_propagator
        .get_type()
        .name()?
        .extract::<String>()?
        .as_str()
    {
        "KeplerianOrbitalPropagator" => (py.None(), 0.0),
        "SGP4OrbitalPropagator" => bind_sgp4(py, &orbital_propagator, inputs)?,
        _ => return Err(PyTypeError::new_err(
            "Rust split simulation requires KeplerianOrbitalPropagator or SGP4OrbitalPropagator",
        )),
    };
    let dt: f64 = orbital.getattr("dt")?.extract()?;
    let mode = reference_mode(&attitude.getattr("propagator")?)?;
    let ignore_thruster_force: bool = if inputs.solver.hasattr("ignore_thruster_force")? {
        inputs.solver.getattr("ignore_thruster_force")?.extract()?
    } else {
        false
    };
    let solver_args = vec![mode.into_py_any(py)?];
    let last_args = vec![
        ignore_thruster_force.into_py_any(py)?,
        sgp4_tle,
        sgp4_residual_s.into_py_any(py)?,
    ];
    let result = inputs.call(py, "simulate_uncoupled", dt, solver_args, last_args)?;
    Ok((dt, result))
}

/// Fit or reuse the propagator's TLE (B* from a drag force or torque if any)
/// before the native loop. Also returns the signed seconds lost to Julian date
/// rounding, which stay separate from the simulation clock.
fn bind_sgp4(
    py: Python<'_>,
    propagator: &Bound<'_, PyAny>,
    inputs: &RunInputs<'_>,
) -> PyResult<(Py<PyAny>, f64)> {
    let prepared = &inputs.prepared;
    // Sentman does not use the panel drag coefficients in the B* fit.
    let projected_force = prepared.getattr("drag_force")?.extract::<bool>()?
        && !prepared.getattr("sentman_force")?.extract::<bool>()?;
    let projected_torque = prepared.getattr("drag_torque")?.extract::<bool>()?
        && !prepared.getattr("sentman_torque")?.extract::<bool>()?;
    let bstar: Py<PyAny> = if projected_force || projected_torque {
        inputs
            .coupled_mod
            .getattr("average_bstar")?
            .call1((
                prepared.getattr("areas")?,
                prepared.getattr("drag_coefficients")?,
                prepared.getattr("mass")?,
            ))?
            .into_py_any(py)?
    } else {
        py.None()
    };
    let (_, residual_s): (f64, f64) = py
        .import("GenADCS.backends.shared._sgp4_time")?
        .call_method1("start_epoch", (&inputs.orbit,))?
        .extract()?;
    propagator.call_method1("bind", (&inputs.orbit, bstar))?;
    let lines: (String, String) = propagator.getattr("tle")?.extract()?;
    Ok((lines.into_py_any(py)?, residual_s))
}

/// Code of the attitude to follow, or -1 to integrate the attitude with RK4.
fn reference_mode(propagator: &Bound<'_, PyAny>) -> PyResult<i32> {
    match propagator.get_type().name()?.extract::<String>()?.as_str() {
        "RK4AttitudePropagator" => return Ok(-1),
        "ReferenceAttitudePropagator" => {}
        _ => return Err(PyTypeError::new_err(
            "Rust split simulation requires RK4AttitudePropagator or ReferenceAttitudePropagator",
        )),
    }
    let mode = propagator.getattr("mode")?;
    if let Ok(value) = mode.extract::<i32>() {
        return Ok(value);
    }
    match mode.extract::<String>()?.as_str() {
        "nadir" | "nadir-pointing" => Ok(0),
        "along-track" => Ok(1),
        "sun" | "sun-pointing" => Ok(2),
        other => Err(PyValueError::new_err(format!(
            "unsupported reference attitude mode {other:?}"
        ))),
    }
}

/// The rows of a native run that the result keeps.
struct RecordedRows<'py> {
    times: Bound<'py, PyAny>,
    vectors: Bound<'py, PyAny>,
    samples: Bound<'py, PyDict>,
}

/// Check the native result and keep every `record_every`-th step. The sensor
/// fields are empty when the loop took no samples.
fn select_rows<'py>(
    py: Python<'py>,
    result: Bound<'py, PyAny>,
    dt: f64,
    record_every: usize,
    sampled: bool,
) -> PyResult<RecordedRows<'py>> {
    let trajectory = result.cast_into::<PyTuple>().map_err(|_| {
        PyValueError::new_err("native simulation must return times, states, and samples")
    })?;
    if trajectory.len() != 3 {
        return Err(PyValueError::new_err(
            "native simulation must return times, states, and samples",
        ));
    }
    let times = trajectory.get_item(0)?;
    let vectors = trajectory.get_item(1)?;
    let samples = trajectory.get_item(2)?;
    let time_array: PyReadonlyArray1<'_, f64> = times.extract()?;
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
    let rows = crate::simulate::recorded_rows(&time_values.to_vec(), dt, record_every)
        .map_err(PyValueError::new_err)?;
    let row_indices = rows.to_pyarray(py);
    let all_rows = rows.len() == time_values.len();
    let select = |value: &Bound<'py, PyAny>| -> PyResult<Bound<'py, PyAny>> {
        if all_rows {
            Ok(value.clone())
        } else {
            value.get_item(&row_indices)
        }
    };
    let times = select(&times)?;
    let vectors = select(&vectors)?;
    let selected = PyDict::new(py);
    if sampled {
        for (key, value) in samples
            .cast::<PyDict>()
            .map_err(|_| PyValueError::new_err("native samples must be a dict"))?
            .iter()
        {
            selected.set_item(key, select(&value)?)?;
        }
    } else {
        let empty = numpy::ndarray::Array2::<f64>::zeros((rows.len(), 0)).into_pyarray(py);
        let fields = py.import("GenADCS.backends.shared.simulationresult.field_specs")?;
        for name in pyo3::types::PyIterator::from_object(&fields.getattr("SENSOR_FIELDS")?)? {
            selected.set_item(name?, &empty)?;
        }
    }
    Ok(RecordedRows {
        times,
        vectors,
        samples: selected,
    })
}

/// Integrate orbit and attitude of a satellite in the Rust backend and return the recorded
/// simulation result. state.orbit.julian_date is the initial Julian date (UTC) and the solver uses
/// elapsed seconds from it. seed is the 64-bit Philox key of the sensor noise. backend must be Rust
/// in any letter case.
///
/// model_runtime, model_adcs and estimator_models are the prepared hardware models that the
/// simulate function in simulate.py builds from model_satellite. Call that function, which also
/// validates the configuration.
#[pyfunction]
#[pyo3(signature=(satellite,environment,dynamics,state,solver,backend="Rust",resultsformat=None,seed=0,model_runtime=None,model_adcs=None,estimator_models=None))]
pub fn simulate(
    py: Python<'_>,
    satellite: Py<PyAny>,
    environment: Py<PyAny>,
    dynamics: Py<PyAny>,
    state: Py<PyAny>,
    solver: Py<PyAny>,
    backend: &str,
    resultsformat: Option<Py<PyAny>>,
    seed: u64,
    model_runtime: Option<Py<PyAny>>,
    model_adcs: Option<Py<PyAny>>,
    estimator_models: Option<Py<PyAny>>,
) -> PyResult<Py<PyAny>> {
    let model_kwargs = model_kwargs(py, model_runtime, model_adcs, estimator_models)?;
    if !backend.eq_ignore_ascii_case("rust") {
        return Err(PyValueError::new_err("backend must be 'rust'"));
    }
    let (solver, is_coupled) = select_solver(solver.into_bound(py))?;
    let state = to_rust_state(py, state.into_bound(py))?;
    let (satellite, environment) = (satellite.into_bound(py), environment.into_bound(py));
    let dynamics = dynamics.into_bound(py);
    let SolverSettings {
        tf,
        progress,
        progress_chunk_steps,
    } = solver.extract()?;
    let mut format = match resultsformat {
        Some(value) => value.into_bound(py),
        None => py
            .import("GenADCS.backends.shared.simulationresult.resultsformat")?
            .getattr("ResultsFormat")?
            .call0()?,
    };
    let adcs = satellite.getattr("adcs")?;
    let sensor_n: usize = adcs.getattr("N")?.extract()?;
    if sensor_n == 0 {
        return Err(PyValueError::new_err("ADCSSubsystem.N must be positive"));
    }
    let estimator = adcs.getattr("estimator")?;
    if !estimator.is_none() {
        format = add_estimator_record(py, format, &estimator)?;
    }
    if let Some(orbit_estimator) = optional_attr(&adcs, "orbit_estimator")? {
        format = add_estimator_record(py, format, &orbit_estimator)?;
    }
    let record_every: usize = format.getattr("N")?.extract()?;
    if record_every == 0 {
        return Err(PyValueError::new_err("ResultsFormat.N must be positive"));
    }
    let obc = optional_attr(&satellite, "obc")?;
    let sampled = takes_samples(&satellite, &adcs, &estimator, obc.as_ref())?;
    let orbit = state.getattr("orbit")?;
    let epoch_jd: f64 = orbit.getattr("julian_date")?.extract()?;
    let nees = format.getattr("normalized_estimation_error_squared")?;
    let prepared = py
        .import("GenADCS.backends.rust.propagation.coupled_propagators._coupled_dynamics")?
        .getattr("_prepare")?
        .call1((&satellite, &environment, &dynamics))?;
    let wheel_count: usize = prepared.getattr("wheel_commands")?.len()?;
    let initial = py
        .import("GenADCS.backends.rust.propagation.coupled_propagators._state_layout")?
        .getattr("pack_state")?
        .call1((state, wheel_count))?;
    let ctrl_log_flags: u32 = py
        .import("GenADCS.backends.shared.simulationresult.field_specs")?
        .getattr("rust_control_flags")?
        .call1((&format,))?
        .extract()?;
    // The split solver with ignore_thruster_force applies no thruster force.
    let thruster_force_applied: bool = is_coupled
        || !(solver.hasattr("ignore_thruster_force")?
            && solver
                .getattr("ignore_thruster_force")?
                .extract::<bool>()
                .unwrap_or(false));
    let mu: f64 = prepared.getattr("mu")?.extract()?;
    let inputs = RunInputs {
        coupled_mod: py.import("GenADCS.backends.rust.propagation.coupled_propagators._coupled")?,
        solver,
        environment,
        adcs,
        estimator,
        obc: obc.unwrap_or_else(|| py.None().into_bound(py)),
        orbit,
        prepared,
        initial,
        epoch_jd,
        tf,
        record_every,
        sensor_every: if sampled { sensor_n } else { 0 },
        seed,
        nees,
        progress,
        progress_chunk_steps,
        ctrl_log_flags,
        mu,
        model_kwargs,
    };
    let (dt, result) = if is_coupled {
        run_coupled(py, &inputs)?
    } else {
        run_split(py, &inputs)?
    };
    let recorded = select_rows(py, result, dt, record_every, sampled)?;
    let record_kwargs = PyDict::new(py);
    record_kwargs.set_item("seed", seed)?;
    record_kwargs.set_item("dt", dt)?;
    record_kwargs.set_item("thruster_force_applied", thruster_force_applied)?;
    let result = py
        .import("GenADCS.backends.shared.simulationresult.record")?
        .getattr("record_samples")?
        .call(
            (
                recorded.times,
                recorded.vectors,
                format,
                &satellite,
                &inputs.environment,
                &dynamics,
                epoch_jd,
                backend,
                recorded.samples,
            ),
            Some(&record_kwargs),
        )?;
    Ok(result.into_py_any(py)?)
}

#[cfg(test)]
mod tests {
    use super::takes_samples;
    use pyo3::prelude::*;
    use pyo3::types::{PyDict, PyDictMethods, PyList};
    use pyo3::IntoPyObjectExt;

    fn namespace(py: Python<'_>, kwargs: &[(&str, Py<PyAny>)]) -> Py<PyAny> {
        let dict = PyDict::new(py);
        for (key, value) in kwargs {
            dict.set_item(*key, value).unwrap();
        }
        py.import("types")
            .unwrap()
            .getattr("SimpleNamespace")
            .unwrap()
            .call((), Some(&dict))
            .unwrap()
            .unbind()
    }

    fn flight_with(wheel_speed_config: Option<&str>) -> (Py<PyAny>, Py<PyAny>) {
        Python::attach(|py| {
            let flight = match wheel_speed_config {
                Some(value) => namespace(
                    py,
                    &[("_wheel_speed_config", value.into_py_any(py).unwrap())],
                ),
                None => namespace(py, &[]),
            };
            let adcs = namespace(py, &[("sensors", PyList::empty(py).into_any().unbind())]);
            (flight, adcs)
        })
    }

    #[test]
    fn takes_samples_for_wheel_speed_only() {
        Python::attach(|py| {
            let (flight, adcs) = flight_with(Some("measured"));
            let (flight, adcs) = (flight.bind(py), adcs.bind(py));
            let estimator = py.None().into_bound(py);
            assert!(takes_samples(flight, adcs, &estimator, None).unwrap());
        })
    }

    #[test]
    fn takes_no_samples_without_sensors_or_wheel_speed() {
        Python::attach(|py| {
            let (flight, adcs) = flight_with(None);
            let (flight, adcs) = (flight.bind(py), adcs.bind(py));
            let estimator = py.None().into_bound(py);
            assert!(!takes_samples(flight, adcs, &estimator, None).unwrap());
        })
    }

    #[test]
    fn non_dict_samples_are_a_value_error() {
        use numpy::ndarray::Array2;
        use numpy::IntoPyArray;
        use pyo3::types::PyTuple;

        Python::attach(|py| {
            let times = numpy::PyArray1::from_vec(py, vec![0.0, 1.0]).into_any();
            let states = Array2::<f64>::zeros((2, 13)).into_pyarray(py).into_any();
            let result = PyTuple::new(py, [times, states, PyList::empty(py).into_any()])
                .unwrap()
                .into_any();
            let err = match super::select_rows(py, result, 1.0, 1, true) {
                Ok(_) => panic!("expected a ValueError for non-dict samples"),
                Err(err) => err,
            };
            assert!(err.is_instance_of::<pyo3::exceptions::PyValueError>(py));
            assert!(err.to_string().contains("native samples must be a dict"));
        })
    }
}
