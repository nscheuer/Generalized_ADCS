//! Batched native sensor evaluation and PyO3 helpers for in-loop SimulationSampler.
use super::process_model::{
    ProcessModel, Propagation, PropagationOptions, SaturationSettings, RESIDUAL_DIPOLE, SRP,
};
use super::{
    sensor_kernels as k,
    simulation_sampling::{
        advance_biases, earthshine, estimator_config, gate_moon, scaled_bias, EstimateState,
        ModelDisturbances, ModelSatellite, SensorSpec, SimulationSampler, StarGate,
        SENSOR_ACCELEROMETER, SENSOR_AUTONOMOUS_STAR_TRACKER, SENSOR_COARSE_SUN_SENSOR,
        SENSOR_FINE_EARTH_SENSOR, SENSOR_FINE_SUN_SENSOR, SENSOR_GNSS, SENSOR_GYROSCOPE,
        SENSOR_KIND_COUNT, SENSOR_MAGNETOMETER, SENSOR_NAMES, SENSOR_WIDTH,
    },
    Runtime,
};
use adcs_subsystem::state_layout::{BASE_SIZE, POSITION, QUATERNION, RATES, VELOCITY};
use numpy::{ndarray::Array2, IntoPyArray};
use pyo3::{exceptions::PyValueError, prelude::*, types::PyDict};

fn extract_augmented_runtime_state(
    py: Python<'_>,
    e: &Bound<'_, PyAny>,
    sensors: &Bound<'_, PyAny>,
    inertia_py: &Bound<'_, PyAny>,
) -> PyResult<super::augmented_attitude_mekf::AugmentedRuntimeState> {
    let q = array::<4>(py, e, "quaternion")?;
    let w = array::<3>(py, e, "rate")?;
    let cov_rows: Vec<Vec<f64>> = e.getattr("covariance")?.call_method0("tolist")?.extract()?;
    let n_total = cov_rows.len();
    let mut flat_cov = Vec::with_capacity(n_total * n_total);
    for row in &cov_rows {
        if row.len() != n_total {
            return Err(PyValueError::new_err("covariance must be square"));
        }
        flat_cov.extend_from_slice(row);
    }
    let a = array::<9>(py, e, "acceleration_psd")?;
    let acc_psd = std::array::from_fn(|i| std::array::from_fn(|j| a[3 * i + j]));
    let cfg_tuple = e.call_method1("build_augmented_config", (sensors, inertia_py))?;
    let aug_state: Vec<f64> = cfg_tuple.get_item(0)?.call_method0("tolist")?.extract()?;
    let aug_psd: Vec<f64> = cfg_tuple.get_item(1)?.call_method0("tolist")?.extract()?;
    let meta_vec: Vec<i64> = cfg_tuple.get_item(2)?.call_method0("tolist")?.extract()?;
    if meta_vec.len() != 8 {
        return Err(PyValueError::new_err("invalid aug_meta length"));
    }
    let aug_meta = super::augmented_attitude_mekf::AugmentedMeta {
        n_bias: meta_vec[0] as usize,
        estimate_inertia: meta_vec[1] == 1,
        idx_inertia: meta_vec[2] as usize,
        estimate_residual_dipole: meta_vec[3] == 1,
        idx_dipole: meta_vec[4] as usize,
        estimate_external_torque: meta_vec[5] == 1,
        idx_torque: meta_vec[6] as usize,
        n_aug: meta_vec[7] as usize,
    };
    let sbm_rows: Vec<Vec<isize>> = cfg_tuple.get_item(3)?.call_method0("tolist")?.extract()?;
    let sensor_bias_map: Vec<[isize; 2]> = sbm_rows.into_iter().map(|r| [r[0], r[1]]).collect();
    let nom_j_rows: Vec<Vec<f64>> = cfg_tuple.get_item(4)?.call_method0("tolist")?.extract()?;
    let nominal_inertia = std::array::from_fn(|i| std::array::from_fn(|j| nom_j_rows[i][j]));
    Ok(super::augmented_attitude_mekf::AugmentedRuntimeState {
        quaternion: q,
        rate: w,
        aug_state,
        covariance: flat_cov,
        n_total,
        acceleration_psd: acc_psd,
        aug_psd,
        aug_meta,
        sensor_bias_map,
        nominal_inertia,
    })
}

pub(super) fn saturation_for(estimator: Option<&Bound<'_, PyAny>>) -> PyResult<SaturationSettings> {
    let Some(e) = estimator.filter(|e| !e.is_none()) else {
        return Ok(SaturationSettings::default());
    };
    if !e.hasattr("saturation_policy")? {
        return Ok(SaturationSettings::default());
    }
    SaturationSettings::new(
        e.getattr("saturation_policy")?.extract()?,
        e.getattr("saturation_inflation")?.extract()?,
    )
    .map_err(PyValueError::new_err)
}

/// Read the propagation options from an estimator object.
fn extract_propagation_options(
    py: Python<'_>,
    e: &Bound<'_, PyAny>,
) -> PyResult<PropagationOptions> {
    let propagation: String = e.getattr("propagation")?.extract()?;
    let inertia_value = e.getattr("inertia")?;
    let inertia = if inertia_value.is_none() {
        None
    } else {
        let rows: Vec<Vec<f64>> = py
            .import("numpy")?
            .call_method1("asarray", (inertia_value, "float64"))?
            .call_method0("tolist")?
            .extract()?;
        if rows.len() != 3 || rows.iter().any(|r| r.len() != 3) {
            return Err(PyValueError::new_err("inertia must be a 3x3 matrix"));
        }
        Some(std::array::from_fn(|i| std::array::from_fn(|j| rows[i][j])))
    };
    let names: Vec<String> = e.getattr("disturbance_torques")?.extract()?;
    let noise_value = e.getattr("control_noise")?;
    let noise = if noise_value.is_none() {
        None
    } else {
        Some(
            py.import("numpy")?
                .call_method1("asarray", (noise_value, "float64"))?
                .call_method1("reshape", (-1,))?
                .call_method0("tolist")?
                .extract::<Vec<f64>>()?,
        )
    };
    PropagationOptions::new(&propagation, inertia, names, noise).map_err(PyValueError::new_err)
}

/// Build the filter's process model from the runtime, the options and
/// the actuators' noise. With the estimator's own `model` satellite the
/// inertia and the actuator geometry are the model's (`adcs` is then the
/// model's ADCS, whose actuators give the default control noise).
fn build_process_model(
    r: &Runtime,
    options: &PropagationOptions,
    wheel_impulse: bool,
    adcs: Option<&Bound<'_, PyAny>>,
    model: Option<&ModelSatellite>,
) -> PyResult<ProcessModel> {
    let noise = match &options.control_noise {
        Some(noise) => noise.clone(),
        None => {
            let mut noise = Vec::new();
            match adcs.filter(|a| !a.is_none()) {
                Some(adcs) => {
                    for name in ["reaction_wheels", "magnetorquers"] {
                        for actuator in adcs.getattr(name)?.try_iter()? {
                            noise.push(actuator?.getattr("noise")?.extract::<f64>()?);
                        }
                    }
                }
                None => noise.resize(r.wheel_axes.len() + r.mtq_axes.len(), 0.0),
            }
            noise
        }
    };
    let (inertia, wheel_axes, mut wheel_inertias, mtq_axes) = match model {
        Some(m) => (
            m.inertia,
            m.wheel_axes.clone(),
            m.wheel_inertias.clone(),
            m.mtq_axes.clone(),
        ),
        None => (
            r.inertia,
            r.wheel_axes.clone(),
            r.wheel_inertias.clone(),
            r.mtq_axes.clone(),
        ),
    };
    // The measured momentum change already includes rotor acceleration.
    if wheel_impulse {
        wheel_inertias.fill(0.0);
    }
    let d = model.map(|m| &m.disturbances);
    ProcessModel::new(
        options.flags(),
        options.inertia.unwrap_or(inertia),
        wheel_axes,
        wheel_inertias,
        mtq_axes,
        &noise,
        d.map_or(&r.normals, |m| &m.normals).clone(),
        d.map_or(&r.arms, |m| &m.arms).clone(),
        d.map_or(&r.areas, |m| &m.areas).clone(),
        d.map_or(&r.drag_coefficients, |m| &m.drag_coefficients)
            .clone(),
        d.map_or(&r.optical_coefficients, |m| &m.optical_coefficients)
            .clone(),
        d.and_then(|m| m.residual_dipole).unwrap_or(r.dipole),
        r.mu,
    )
    .map_err(PyValueError::new_err)
}

/// Return a filter's options and whether to use measured wheel impulse.
fn filter_options(
    py: Python<'_>,
    e: &Bound<'_, PyAny>,
) -> PyResult<Option<(PropagationOptions, bool)>> {
    match e.get_type().name()?.extract::<String>()?.as_str() {
        "AttitudeMEKF"
        | "AttitudeEKF"
        | "AttitudeSequentialUKF"
        | "AttitudeBatchedUKF"
        | "AttitudeSequentialSRUKF" => Ok(Some((extract_propagation_options(py, e)?, false))),
        "AugmentedAttitudeMEKF" | "AugmentedAttitudeUKF" | "AugmentedAttitudeSRUKF" => {
            let mut options = extract_propagation_options(py, e)?;
            let dipole = e.getattr("estimate_residual_dipole")?.is_truthy()?;
            let impulse = dipole
                || e.getattr("estimate_inertia")?.is_truthy()?
                || e.getattr("estimate_external_torque")?.is_truthy()?;
            if dipole && options.flags() & RESIDUAL_DIPOLE == 0 {
                options.disturbance_torques.push("residual_dipole".into());
            }
            Ok(Some((options, impulse)))
        }
        _ => Ok(None),
    }
}

/// The dynamics process model of one estimator object: its own propagation
/// mode, inertia, disturbance torques and control noise. `None` predicts at
/// constant rate.
pub(super) fn process_model_for(
    py: Python<'_>,
    e: &Bound<'_, PyAny>,
    r: &Runtime,
    adcs: Option<&Bound<'_, PyAny>>,
    model: Option<&ModelSatellite>,
) -> PyResult<Option<ProcessModel>> {
    match filter_options(py, e)? {
        Some((options, impulse)) if options.propagation == Propagation::Dynamics => Ok(Some(
            build_process_model(r, &options, impulse, adcs, model)?,
        )),
        _ => Ok(None),
    }
}

/// Load the ephemeris for estimator solar radiation pressure when needed.
fn load_process_environment(
    r: &mut Runtime,
    runtime_py: &Bound<'_, PyAny>,
    environment: &Bound<'_, PyAny>,
    options: &PropagationOptions,
) -> PyResult<()> {
    let flags = options.flags();
    if flags & SRP != 0 && r.ephemeris.is_none() {
        if environment.getattr("ephemeris")?.is_none() {
            return Err(PyValueError::new_err(
                "the srp disturbance torque requires environment.ephemeris=DE421()",
            ));
        }
        let path: String = runtime_py.getattr("ephemeris_path")?.extract()?;
        r.ephemeris = Some(
            ephemeris_native::NativeEphemeris::from_path(std::path::Path::new(&path))
                .map_err(PyValueError::new_err)?,
        );
    }
    Ok(())
}

/// The attitude estimator objects of a run: the subsystem's, then each ADCS
/// mode's (an object once).
pub(super) fn run_estimators<'py>(
    estimator: Option<&'py Bound<'py, PyAny>>,
    adcs: Option<&'py Bound<'py, PyAny>>,
) -> PyResult<Vec<Bound<'py, PyAny>>> {
    let mut all: Vec<Bound<'_, PyAny>> = Vec::new();
    if let Some(e) = estimator.filter(|e| !e.is_none()) {
        all.push(e.clone());
    }
    if let Some(adcs) = adcs.filter(|a| !a.is_none()) {
        if adcs.hasattr("state_machine")? {
            let machine = adcs.getattr("state_machine")?;
            if !machine.is_none() {
                for mode in machine.getattr("modes")?.try_iter()? {
                    let e = mode?.getattr("estimator")?;
                    if !e.is_none() && !all.iter().any(|known| known.as_ptr() == e.as_ptr()) {
                        all.push(e);
                    }
                }
            }
        }
    }
    Ok(all)
}

/// The plain record of each sensor. Python resolves classes and required
/// fields once, so the readers below take every field as given.
fn sensor_records<'py>(
    py: Python<'py>,
    sensors: &'py Bound<'py, PyAny>,
) -> PyResult<Vec<Bound<'py, PyAny>>> {
    py.import("GenADCS.backends.shared.sensor_records")?
        .getattr("lower_sensors")?
        .call1((sensors,))?
        .extract()
}

/// Copy one value per sensor output into the fixed-width storage.
fn fill(target: &mut [f64; 6], source: &Bound<'_, PyAny>) -> PyResult<()> {
    let values: Vec<f64> = source.extract()?;
    target[..values.len()].copy_from_slice(&values);
    Ok(())
}

/// Read one sensor record for the in-loop and post-hoc samplers.
fn sensor_spec(record: &Bound<'_, PyAny>, kind: usize, offset: usize) -> PyResult<SensorSpec> {
    let mut c = SensorSpec {
        kind,
        offset,
        enabled: record.getattr("enabled")?.extract()?,
        ori: [1., 0., 0., 0.],
        mis: [1., 0., 0., 0.],
        bias: [0.; 6],
        bias_drift: [0.; 6],
        bias_std: [0.; 6],
        bias_lower: [f64::NEG_INFINITY; 6],
        bias_upper: [f64::INFINITY; 6],
        bias_scale: [0.; 6],
        chol: [[0.; 6]; 6],
        normal: [0.; 3],
        fov: [0.; 2],
        saturation: f64::INFINITY,
        sensitivity: 0.,
        std: 0.,
        albedo: 0.,
        earth_radius: 0.,
    };
    // A star tracker applies no bias. For the others `bias` is the current
    // value, which is also what the estimator is told.
    if kind != SENSOR_AUTONOMOUS_STAR_TRACKER {
        let model = record.getattr("bias_model")?;
        let (lower, upper): (Bound<'_, PyAny>, Bound<'_, PyAny>) =
            model.getattr("bounds")?.extract()?;
        fill(&mut c.bias, &record.getattr("bias")?)?;
        fill(&mut c.bias_drift, &model.getattr("drift_rate")?)?;
        fill(&mut c.bias_std, &model.getattr("std_bias")?)?;
        fill(&mut c.bias_lower, &lower)?;
        fill(&mut c.bias_upper, &upper)?;
        fill(&mut c.bias_scale, &model.getattr("scale_factor_error")?)?;
    }
    if kind != SENSOR_GNSS {
        c.ori = record.getattr("orientation")?.extract()?;
        c.mis = record.getattr("misalignment")?.extract()?;
    }
    if kind == SENSOR_COARSE_SUN_SENSOR {
        c.normal = record.getattr("normal")?.extract()?;
        c.sensitivity = record.getattr("sensitivity")?.extract()?;
        c.std = record.getattr("noise_std")?.extract()?;
        c.albedo = record.getattr("albedo")?.extract()?;
        c.earth_radius = record.getattr("earth_radius")?.extract()?;
    } else {
        let rows: Vec<Bound<'_, PyAny>> = record.getattr("noise_cholesky")?.extract()?;
        for (target, row) in c.chol.iter_mut().zip(rows) {
            fill(target, &row)?;
        }
    }
    if [
        SENSOR_GYROSCOPE,
        SENSOR_MAGNETOMETER,
        SENSOR_COARSE_SUN_SENSOR,
        SENSOR_ACCELEROMETER,
    ]
    .contains(&kind)
    {
        c.saturation = record.getattr("saturation_value")?.extract()?;
    }
    if kind == SENSOR_AUTONOMOUS_STAR_TRACKER || kind == SENSOR_COARSE_SUN_SENSOR {
        c.fov[0] = record.getattr("fov_half_angle")?.extract()?;
    }
    if kind == SENSOR_AUTONOMOUS_STAR_TRACKER {
        c.fov[1] = record.getattr("earth_limb_margin")?.extract()?;
    }
    if kind == SENSOR_FINE_SUN_SENSOR || kind == SENSOR_FINE_EARTH_SENSOR {
        c.fov = record.getattr("fov_half_angles")?.extract()?;
    }
    Ok(c)
}

/// A star tracker's gates, or `None` when it uses none (the default).
fn star_gate(
    py: Python<'_>,
    record: &Bound<'_, PyAny>,
    environment: &Bound<'_, PyAny>,
) -> PyResult<Option<StarGate>> {
    let min_stars: usize = record.getattr("min_stars")?.extract()?;
    let moon: f64 = record.getattr("moon_exclusion_half_angle")?.extract()?;
    if min_stars == 0 && moon == 0.0 {
        return Ok(None);
    }
    let directions = if min_stars > 0 {
        let catalogue = if record
            .getattr("use_environment_catalogue")?
            .extract::<bool>()?
            && !environment.getattr("star_catalogue")?.is_none()
        {
            environment.getattr("star_catalogue")?
        } else {
            record.getattr("star_catalogue")?
        };
        star_catalogue_native::star_catalogue_from_py(py, &catalogue)?
            .directions()
            .to_vec()
    } else {
        Vec::new()
    };
    Ok(Some(StarGate {
        min_stars,
        star_fov_half_angle: record.getattr("star_fov_half_angle")?.extract()?,
        moon_exclusion_half_angle: moon,
        directions: std::sync::Arc::new(directions),
    }))
}

/// One entry per sensor: the gates of a star tracker, `None` for the others.
fn star_gates(
    py: Python<'_>,
    records: &[Bound<'_, PyAny>],
    specs: &[SensorSpec],
    environment: &Bound<'_, PyAny>,
) -> PyResult<Vec<Option<StarGate>>> {
    records
        .iter()
        .zip(specs)
        .map(|(record, spec)| {
            if spec.kind == SENSOR_AUTONOMOUS_STAR_TRACKER {
                star_gate(py, record, environment)
            } else {
                Ok(None)
            }
        })
        .collect()
}

/// The runtime state of an attitude estimator object. `sensors` are the ADCS
/// sensors (sensor bias blocks and QUEST weights) and `inertia_py` the
/// satellite inertia an augmented filter falls back on.
///
/// Build the Python list-of-lists form of a 3x3 inertia matrix.
fn inertia_list<'py>(
    py: Python<'py>,
    inertia: &[[f64; 3]; 3],
) -> PyResult<Bound<'py, pyo3::types::PyList>> {
    let rows: Vec<_> = inertia
        .iter()
        .map(|row| pyo3::types::PyList::new(py, row))
        .collect::<PyResult<_>>()?;
    pyo3::types::PyList::new(py, rows)
}

pub(super) fn estimate_state_from_py(
    py: Python<'_>,
    e: &Bound<'_, PyAny>,
    sensor_count: usize,
    sensors: &Bound<'_, PyAny>,
    inertia_py: &Bound<'_, PyAny>,
) -> PyResult<Option<EstimateState>> {
    Ok(match e.get_type().name()?.extract::<String>()?.as_str() {
        "AttitudeQUEST" | "AttitudeTRIAD" => {
            let name: String = e.get_type().name()?.extract()?;
            if name == "AttitudeQUEST" {
                let weights = optional_f64_vec(py, e, "weights")?;
                if let Some(ref w) = weights {
                    if w.len() != sensor_count {
                        return Err(PyValueError::new_err(format!(
                                "AttitudeQUEST weights in a simulation need one weight per ADCS sensor ({}), got {}",
                                sensor_count,
                                w.len()
                            )));
                    }
                }
                Some(EstimateState::Quest(
                    super::attitude_determination::AttitudeQUEST::new(weights, Vec::new())
                        .map_err(PyValueError::new_err)?,
                ))
            } else {
                Some(EstimateState::Triad(
                    super::base::AttitudeEstimator::new(
                        [1.0, 0.0, 0.0, 0.0],
                        [0.0; 3],
                        [[0.0; 6]; 6],
                        [[0.0; 3]; 3],
                        Vec::new(),
                    )
                    .map_err(PyValueError::new_err)?,
                ))
            }
        }
        "AttitudeREQUEST" => {
            let weights = optional_f64_vec(py, e, "weights")?;
            if let Some(ref w) = weights {
                if w.len() != sensor_count {
                    return Err(PyValueError::new_err(format!(
                            "AttitudeREQUEST weights in a simulation need one weight per ADCS sensor ({}), got {}",
                            sensor_count,
                            w.len()
                        )));
                }
            }
            let rho: f64 = e.getattr("rho")?.extract()?;
            Some(EstimateState::Request(
                super::attitude_determination::AttitudeREQUEST::new(rho, weights, Vec::new())
                    .map_err(PyValueError::new_err)?,
            ))
        }
        "AttitudeMEKF" => {
            let p = array::<36>(py, e, "covariance")?;
            let a = array::<9>(py, e, "acceleration_psd")?;
            Some(EstimateState::Mekf(
                super::base::AttitudeEstimator::new(
                    array(py, e, "quaternion")?,
                    array(py, e, "rate")?,
                    std::array::from_fn(|i| std::array::from_fn(|j| p[6 * i + j])),
                    std::array::from_fn(|i| std::array::from_fn(|j| a[3 * i + j])),
                    Vec::new(),
                )
                .map_err(PyValueError::new_err)?,
            ))
        }
        "AttitudeEKF" => {
            let p = array::<49>(py, e, "covariance")?;
            let a = array::<9>(py, e, "acceleration_psd")?;
            Some(EstimateState::Ekf(
                super::attitude_ekf::AttitudeEKF::new(
                    array(py, e, "quaternion")?,
                    array(py, e, "rate")?,
                    std::array::from_fn(|i| std::array::from_fn(|j| p[7 * i + j])),
                    std::array::from_fn(|i| std::array::from_fn(|j| a[3 * i + j])),
                    Vec::new(),
                )
                .map_err(PyValueError::new_err)?,
            ))
        }
        "AttitudeSequentialUKF" => {
            let p = array::<36>(py, e, "covariance")?;
            let a = array::<9>(py, e, "acceleration_psd")?;
            let base = super::base::AttitudeEstimator::new(
                array(py, e, "quaternion")?,
                array(py, e, "rate")?,
                std::array::from_fn(|i| std::array::from_fn(|j| p[6 * i + j])),
                std::array::from_fn(|i| std::array::from_fn(|j| a[3 * i + j])),
                Vec::new(),
            )
            .map_err(PyValueError::new_err)?;
            Some(EstimateState::Ukf(
                super::attitude_sequential_ukf::AttitudeSequentialUKF::new(
                    base,
                    e.getattr("alpha")?.extract()?,
                    e.getattr("beta")?.extract()?,
                    e.getattr("kappa")?.extract()?,
                )
                .map_err(PyValueError::new_err)?
                .with_fine_sensor_underweighting(
                    e.getattr("fine_sensor_underweighting")?.extract()?,
                )
                .with_fine_sensor_no_reading_update(
                    e.getattr("fine_sensor_no_reading_update")?.extract()?,
                ),
            ))
        }
        "AttitudeBatchedUKF" => {
            let p = array::<36>(py, e, "covariance")?;
            let a = array::<9>(py, e, "acceleration_psd")?;
            let base = super::base::AttitudeEstimator::new(
                array(py, e, "quaternion")?,
                array(py, e, "rate")?,
                std::array::from_fn(|i| std::array::from_fn(|j| p[6 * i + j])),
                std::array::from_fn(|i| std::array::from_fn(|j| a[3 * i + j])),
                Vec::new(),
            )
            .map_err(PyValueError::new_err)?;
            Some(EstimateState::BatchedUkf(
                super::attitude_batched_ukf::AttitudeBatchedUKF::new(
                    base,
                    e.getattr("alpha")?.extract()?,
                    e.getattr("beta")?.extract()?,
                    e.getattr("kappa")?.extract()?,
                )
                .map_err(PyValueError::new_err)?,
            ))
        }
        "AttitudeSequentialSRUKF" => {
            let p = array::<36>(py, e, "covariance")?;
            let a = array::<9>(py, e, "acceleration_psd")?;
            let base = super::base::AttitudeEstimator::new(
                array(py, e, "quaternion")?,
                array(py, e, "rate")?,
                std::array::from_fn(|i| std::array::from_fn(|j| p[6 * i + j])),
                std::array::from_fn(|i| std::array::from_fn(|j| a[3 * i + j])),
                Vec::new(),
            )
            .map_err(PyValueError::new_err)?;
            Some(EstimateState::Srukf(
                super::attitude_sequential_srukf::AttitudeSequentialSRUKF::new(
                    base,
                    e.getattr("alpha")?.extract()?,
                    e.getattr("beta")?.extract()?,
                    e.getattr("kappa")?.extract()?,
                )
                .map_err(PyValueError::new_err)?
                .with_fine_sensor_underweighting(
                    e.getattr("fine_sensor_underweighting")?.extract()?,
                )
                .with_fine_sensor_no_reading_update(
                    e.getattr("fine_sensor_no_reading_update")?.extract()?,
                ),
            ))
        }
        "AugmentedAttitudeMEKF" => Some(EstimateState::AugmentedMekf(
            extract_augmented_runtime_state(py, e, sensors, inertia_py)?,
        )),
        "AugmentedAttitudeUKF" => {
            let base = extract_augmented_runtime_state(py, e, sensors, inertia_py)?;
            Some(EstimateState::AugmentedUkf(
                super::augmented_attitude_ukf::AugmentedUkfRuntimeState {
                    base,
                    alpha: e.getattr("alpha")?.extract()?,
                    beta: e.getattr("beta")?.extract()?,
                    kappa: e.getattr("kappa")?.extract()?,
                    fine_sensor_underweighting: e
                        .getattr("fine_sensor_underweighting")?
                        .extract()?,
                },
            ))
        }
        "AugmentedAttitudeSRUKF" => {
            let base = extract_augmented_runtime_state(py, e, sensors, inertia_py)?;
            Some(EstimateState::AugmentedSrukf(
                super::augmented_attitude_srukf::AugmentedSrukfRuntimeState {
                    base,
                    alpha: e.getattr("alpha")?.extract()?,
                    beta: e.getattr("beta")?.extract()?,
                    kappa: e.getattr("kappa")?.extract()?,
                    fine_sensor_underweighting: e
                        .getattr("fine_sensor_underweighting")?
                        .extract()?,
                },
            ))
        }
        _ => return Err(PyValueError::new_err("unsupported Rust estimator")),
    })
}

/// Only load a separate model when sampling needs one and the dynamics
/// have no magnetic torque. Installing it in Runtime would also evaluate
/// the field at every integration stage, including between sensor ticks.
fn sampling_magnetic_model(
    runtime_py: &Bound<'_, PyAny>,
    runtime: &Runtime,
    has_magnetometer: bool,
    need_aug_mag: bool,
) -> PyResult<Option<magnetic_native::NativeMagneticField>> {
    use crate::runtime_codes::{MAGNETIC_CHAOS8, MAGNETIC_IGRF14, MAGNETIC_WMM};
    use magnetic_native::NativeMagneticField;

    if runtime.magnetic.is_some() || !(has_magnetometer || need_aug_mag) {
        return Ok(None);
    }
    let model = match runtime_py.getattr("magnetic_kind")?.extract::<i32>()? {
        MAGNETIC_IGRF14 => NativeMagneticField::igrf14(),
        MAGNETIC_CHAOS8 => {
            NativeMagneticField::chaos8(runtime_py.getattr("magnetic_include_static")?.extract()?)
        }
        MAGNETIC_WMM => NativeMagneticField::wmm(),
        _ if has_magnetometer => {
            return Err(PyValueError::new_err(
                "magnetometer requires a magnetic model",
            ));
        }
        _ => {
            return Err(PyValueError::new_err(
                "the residual_dipole disturbance torque requires a magnetic field model",
            ))
        }
    };
    model.map(Some).map_err(PyValueError::new_err)
}

/// Sensor specs of a sensor list and the reading width of each sensor kind.
fn sensor_specs(
    records: &[Bound<'_, PyAny>],
) -> PyResult<(Vec<SensorSpec>, [usize; SENSOR_KIND_COUNT])> {
    let mut counts = [0; SENSOR_KIND_COUNT];
    let mut specs = Vec::with_capacity(records.len());
    for record in records {
        let kind: usize = record.getattr("kind")?.extract()?;
        if kind >= SENSOR_KIND_COUNT {
            return Err(PyValueError::new_err("unknown sensor kind"));
        }
        specs.push(sensor_spec(record, kind, counts[kind])?);
        counts[kind] += SENSOR_WIDTH[kind];
    }
    Ok((specs, counts))
}

/// Read a model satellite from its prepared hardware and its ADCS.
pub(super) fn model_satellite(
    py: Python<'_>,
    model_runtime: &Bound<'_, PyAny>,
    model_adcs: &Bound<'_, PyAny>,
) -> PyResult<ModelSatellite> {
    let rows = |name: &str| -> PyResult<Vec<[f64; 3]>> {
        let values: Vec<Vec<f64>> = py
            .import("numpy")?
            .call_method1("asarray", (model_runtime.getattr(name)?, "float64"))?
            .call_method0("tolist")?
            .extract()?;
        values
            .into_iter()
            .map(|row| {
                <[f64; 3]>::try_from(row.as_slice())
                    .map_err(|_| PyValueError::new_err(format!("{name} rows must have 3 values")))
            })
            .collect()
    };
    let values = |name: &str| -> PyResult<Vec<f64>> {
        py.import("numpy")?
            .call_method1("asarray", (model_runtime.getattr(name)?, "float64"))?
            .call_method0("tolist")?
            .extract()
    };
    let inertia = rows("inertia")?;
    if inertia.len() != 3 {
        return Err(PyValueError::new_err("inertia must be a 3x3 matrix"));
    }
    let mut wheel_max_torque = Vec::new();
    for wheel in model_adcs.getattr("reaction_wheels")?.try_iter()? {
        wheel_max_torque.push(wheel?.getattr("max_torque")?.extract::<f64>()?);
    }
    Ok(ModelSatellite {
        specs: sensor_specs(&sensor_records(py, &model_adcs.getattr("sensors")?)?)?.0,
        inertia: [inertia[0], inertia[1], inertia[2]],
        wheel_axes: rows("wheel_axes")?,
        wheel_inertias: values("wheel_inertias")?,
        wheel_max_torque,
        wheel_max_momentum: values("wheel_max_momentum")?,
        mtq_axes: rows("mtq_axes")?,
        mtq_max_dipole: values("mtq_max_dipole")?,
        disturbances: ModelDisturbances {
            normals: rows("normals")?,
            arms: rows("arms")?,
            areas: values("areas")?,
            drag_coefficients: values("drag_coefficients")?,
            optical_coefficients: rows("optical_coefficients")?,
            residual_dipole: if model_runtime.hasattr("model_residual_dipole")? {
                model_runtime.getattr("model_residual_dipole")?.extract()?
            } else {
                None
            },
            thruster_axes: rows("thruster_axes")?,
            thruster_arms: rows("thruster_arms")?,
            thruster_thrust: values("thruster_thrust")?,
        },
    })
}

/// The model satellite one estimator owns: the `(estimator, model hardware,
/// model ADCS)` triple of `estimator_models` that names `e` by identity.
/// Returns the model and its ADCS; `None` when `e` assumes the plant.
pub(super) fn estimator_model_for<'py>(
    py: Python<'py>,
    e: &Bound<'_, PyAny>,
    estimator_models: Option<&'py Bound<'py, PyAny>>,
) -> PyResult<Option<(ModelSatellite, Bound<'py, PyAny>)>> {
    let Some(entries) = estimator_models.filter(|m| !m.is_none()) else {
        return Ok(None);
    };
    for entry in entries.try_iter()? {
        let (owner, hardware, adcs): (Bound<'py, PyAny>, Bound<'py, PyAny>, Bound<'py, PyAny>) =
            entry?.extract()?;
        if owner.is(e) && !hardware.is_none() {
            return Ok(Some((model_satellite(py, &hardware, &adcs)?, adcs)));
        }
    }
    Ok(None)
}

/// Build the in-loop sampler and the native runtime. `model_runtime` (a
/// model satellite's prepared hardware) and `model_adcs` are what the
/// controllers assume; `estimator_models` holds the model each estimator
/// owns. The plant sensors always sample the truth.
pub(super) fn build_sampler_and_runtime(
    py: Python<'_>,
    epoch: f64,
    runtime_py: &Bound<'_, PyAny>,
    sensors: &Bound<'_, PyAny>,
    environment: &Bound<'_, PyAny>,
    seed: u64,
    estimator: Option<&Bound<'_, PyAny>>,
    nees: bool,
    force_ephemeris: bool,
    adcs: Option<&Bound<'_, PyAny>>,
    model_runtime: Option<&Bound<'_, PyAny>>,
    model_adcs: Option<&Bound<'_, PyAny>>,
    estimator_models: Option<&Bound<'_, PyAny>>,
    ephemerides: &mut ephemeris_native::EphemerisCache,
) -> PyResult<(SimulationSampler, Runtime)> {
    let records = sensor_records(py, sensors)?;
    let (specs, counts) = sensor_specs(&records)?;
    let star_gates = star_gates(py, &records, &specs, environment)?;
    let controller_model = match (
        model_runtime.filter(|m| !m.is_none()),
        model_adcs.filter(|m| !m.is_none()),
    ) {
        (Some(hardware), Some(model_adcs)) => Some(model_satellite(py, hardware, model_adcs)?),
        (None, None) => None,
        _ => {
            return Err(PyValueError::new_err(
                "model_runtime and model_adcs must be given together",
            ))
        }
    };
    // The subsystem estimator's own model: its nominal inertia, its bias
    // states and its measurement models follow it.
    let subsystem_model = match estimator.filter(|e| !e.is_none()) {
        Some(e) => estimator_model_for(py, e, estimator_models)?,
        None => None,
    };
    let estimate = match estimator.filter(|e| !e.is_none()) {
        None => None,
        Some(e) => match subsystem_model.as_ref() {
            Some((model, entry_adcs)) => estimate_state_from_py(
                py,
                e,
                specs.len(),
                &entry_adcs.getattr("sensors")?,
                &inertia_list(py, &model.inertia)?.into_any(),
            )?,
            None => estimate_state_from_py(
                py,
                e,
                specs.len(),
                sensors,
                &runtime_py.getattr("inertia")?,
            )?,
        },
    };
    let mut r = Runtime::from_py_with_ephemerides(py, runtime_py, ephemerides)?;
    r.body_disturbances.seed = seed;
    let sun_needed = counts[SENSOR_AUTONOMOUS_STAR_TRACKER]
        + counts[SENSOR_COARSE_SUN_SENSOR]
        + counts[SENSOR_FINE_SUN_SENSOR]
        > 0;
    if sun_needed && environment.getattr("ephemeris")?.is_none() {
        return Err(PyValueError::new_err(
            "Sun and star tracker sensors require an ephemeris",
        ));
    }
    if (sun_needed || force_ephemeris) && r.ephemeris.is_none() {
        let path: String = runtime_py.getattr("ephemeris_path")?.extract()?;
        r.ephemeris = Some(
            ephemerides
                .load(std::path::Path::new(&path))
                .map_err(PyValueError::new_err)?,
        );
    }
    let mut need_aug_mag = estimate
        .as_ref()
        .and_then(|e| e.aug_meta())
        .is_some_and(|m| m.estimate_residual_dipole);
    // Every filter the run may use (the subsystem's and each mode's)
    // needs its disturbance-torque models loaded now; the subsystem
    // estimator's own model starts the run.
    for e in run_estimators(estimator, adcs)? {
        if let Some((options, _)) = filter_options(py, &e)? {
            if options.propagation == Propagation::Dynamics {
                // An estimator-only field must never activate plant magnetic torque.
                need_aug_mag |= options.flags() & RESIDUAL_DIPOLE != 0;
                load_process_environment(&mut r, runtime_py, environment, &options)?;
            }
        }
    }
    let process = match estimator.filter(|e| !e.is_none()) {
        Some(e) => match subsystem_model.as_ref() {
            Some((model, entry_adcs)) => {
                process_model_for(py, e, &r, Some(entry_adcs), Some(model))?
            }
            None => process_model_for(py, e, &r, adcs, None)?,
        },
        None => None,
    };
    let mut sampler =
        SimulationSampler::with_process(specs, counts, estimate, process, epoch, seed, nees);
    if runtime_py.hasattr("onboard_inputs")? {
        let inputs = runtime_py.getattr("onboard_inputs")?;
        if !inputs.is_none() {
            let ideal = |signal: &str| -> PyResult<bool> {
                Ok(inputs.getattr(signal)?.extract::<&str>()? == "ideal")
            };
            sampler.onboard = Some(super::simulation_sampling::OnboardInputs {
                ideal_attitude: ideal("attitude")?,
                ideal_rate: ideal("angular_rate")?,
                ideal_orbit: ideal("orbit")?,
                strict: inputs.getattr("on_missing")?.extract::<&str>()? == "raise",
                member: if runtime_py.hasattr("onboard_member")? {
                    runtime_py.getattr("onboard_member")?.extract()?
                } else {
                    0
                },
            });
        }
    }
    sampler.sampling_magnetic = sampling_magnetic_model(
        runtime_py,
        &r,
        counts[SENSOR_MAGNETOMETER] > 0,
        need_aug_mag,
    )?;
    sampler.star_gates = star_gates;
    if let Some(model) = controller_model {
        sampler
            .check_model(&model, &r)
            .map_err(PyValueError::new_err)?;
        sampler.controller_model = Some(model);
    }
    if let Some((model, _)) = subsystem_model {
        sampler
            .check_model(&model, &r)
            .map_err(PyValueError::new_err)?;
        sampler.set_estimator_model(Some(model));
    }
    sampler.set_saturation(saturation_for(estimator)?);
    Ok((sampler, r))
}

/// Read the ADCS object's optional orbit estimator (any backend's OrbitGNSS
/// or OrbitEKF, by type name and attributes) into the sampler.
pub(super) fn attach_orbit_estimator(
    py: Python<'_>,
    sampler: &mut SimulationSampler,
    adcs: Option<&Bound<'_, PyAny>>,
) -> PyResult<()> {
    let Some(adcs) = adcs.filter(|a| !a.is_none()) else {
        return Ok(());
    };
    if !adcs.hasattr("orbit_estimator")? {
        return Ok(());
    }
    let e = adcs.getattr("orbit_estimator")?;
    if e.is_none() {
        return Ok(());
    }
    let use_estimated = if adcs.hasattr("use_estimated_orbit")? {
        adcs.getattr("use_estimated_orbit")?.extract::<bool>()?
    } else {
        true
    };
    let record: Vec<String> = e
        .getattr("record")?
        .try_iter()?
        .map(|v| v?.extract::<String>())
        .collect::<PyResult<_>>()?;
    let frame: String = e.getattr("measurement_noise_frame")?.extract()?;
    let estimator = match e.get_type().name()?.extract::<String>()?.as_str() {
        "OrbitGNSS" => {
            adcs_subsystem::estimator::orbit_estimator::orbit_gnss::orbit_gnss(&frame, record)
        }
        "OrbitEKF" => {
            let p = array::<36>(py, &e, "covariance")?;
            let q = array::<36>(py, &e, "process_noise")?;
            adcs_subsystem::estimator::orbit_estimator::orbit_ekf::orbit_ekf(
                array(py, &e, "position")?,
                array(py, &e, "velocity")?,
                std::array::from_fn(|i| std::array::from_fn(|j| p[6 * i + j])),
                std::array::from_fn(|i| std::array::from_fn(|j| q[6 * i + j])),
                e.getattr("gravity_degree")?.extract()?,
                &frame,
                record,
            )
        }
        other => {
            return Err(PyValueError::new_err(format!(
                "unsupported Rust orbit estimator {other}"
            )))
        }
    }
    .map_err(PyValueError::new_err)?;
    sampler
        .set_orbit_estimator(estimator, use_estimated)
        .map_err(PyValueError::new_err)
}

/// Consume the completed histories once. Each sensor pair moves into NumPy,
/// while the packed orbit and attitude histories are split into independent fields.
pub(super) fn sampler_to_pydict(py: Python<'_>, sampler: SimulationSampler) -> PyResult<Py<PyAny>> {
    let result = PyDict::new(py);
    let rows = sampler.recorded_rows;
    let sensors = sampler
        .recorded_clean
        .into_iter()
        .zip(sampler.recorded_reading);
    for (k, (clean, reading)) in sensors.enumerate() {
        let cols = sampler.counts[k];
        let clean = Array2::from_shape_vec((rows, cols), clean)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let reading = Array2::from_shape_vec((rows, cols), reading)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        result.set_item(format!("{}_clean", SENSOR_NAMES[k]), clean.into_pyarray(py))?;
        result.set_item(
            format!("{}_reading", SENSOR_NAMES[k]),
            reading.into_pyarray(py),
        )?;
    }
    if let Some(orbit) = sampler.orbit {
        let width = adcs_subsystem::estimator::orbit_estimator::base::ORBIT_RECORD_WIDTH;
        let values = Array2::from_shape_vec((rows, width), orbit.recorded)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        for (name, start, end) in [
            ("estimated_position", 0, 3),
            ("estimated_velocity", 3, 6),
            ("estimated_orbit_covariance", 6, 42),
        ] {
            result.set_item(
                name,
                values
                    .slice(numpy::ndarray::s![.., start..end])
                    .to_owned()
                    .into_pyarray(py),
            )?;
        }
    }
    let layout = &sampler.layout;
    if layout.width > 0 {
        let e = Array2::from_shape_vec((rows, layout.width), sampler.recorded_estimates)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        // One layout for every estimator of the run (see RecordLayout).
        let slices: [(&str, usize, usize); 11] = [
            ("estimated_attitude", 0, 4),
            ("estimated_rate", 4, 7),
            (
                "estimated_covariance",
                layout.cov_start,
                layout.cov_start + layout.cov_width,
            ),
            ("measurement_innovation", 43, 46),
            ("measurement_innovation_covariance", 46, 55),
            ("normalized_innovation_squared", 55, 56),
            ("normalized_estimation_error_squared", 56, 57),
            ("measurement_residual", 57, 60),
            ("kalman_gain", 60, 78),
            ("estimated_attitude_covariance", 78, 87),
            ("estimated_rate_covariance", 87, 96),
        ];
        for (name, start, end) in slices {
            result.set_item(
                name,
                e.slice(numpy::ndarray::s![.., start..end])
                    .to_owned()
                    .into_pyarray(py),
            )?;
        }
        let expected = Array2::from_shape_vec(
            (rows, sampler.expected_width),
            sampler.recorded_expected_missing,
        )
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
        result.set_item("expected_reading_missing", expected.into_pyarray(py))?;
        let skipped = Array2::from_shape_vec((rows, sampler.specs.len()), sampler.recorded_skipped)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        result.set_item("skipped_measurements", skipped.into_pyarray(py))?;
        if let Some(m) = layout.aug_meta.as_ref() {
            let mut aug_slices: Vec<(&str, usize, usize)> = Vec::new();
            aug_slices.push(("estimated_sensor_biases", 96, 96 + m.n_bias));
            if m.estimate_inertia {
                aug_slices.push((
                    "estimated_inertia",
                    96 + m.idx_inertia,
                    96 + m.idx_inertia + 6,
                ));
            }
            if m.estimate_residual_dipole {
                aug_slices.push((
                    "estimated_residual_dipole",
                    96 + m.idx_dipole,
                    96 + m.idx_dipole + 3,
                ));
            }
            if m.estimate_external_torque {
                aug_slices.push((
                    "estimated_external_torque",
                    96 + m.idx_torque,
                    96 + m.idx_torque + 3,
                ));
            }
            for (name, start, end) in aug_slices {
                result.set_item(
                    name,
                    e.slice(numpy::ndarray::s![.., start..end])
                        .to_owned()
                        .into_pyarray(py),
                )?;
            }
        }
    }
    Ok(result.into())
}
fn array<const N: usize>(py: Python<'_>, s: &Bound<'_, PyAny>, name: &str) -> PyResult<[f64; N]> {
    let a: Vec<f64> = py
        .import("numpy")?
        .call_method1("asarray", (s.getattr(name)?,))?
        .call_method0("ravel")?
        .call_method0("tolist")?
        .extract()?;
    a.try_into()
        .map_err(|_| PyValueError::new_err(format!("{name} must contain {N} values")))
}
/// Read an optional variable-length float attribute (``None`` or a 1-D array).
fn optional_f64_vec(
    py: Python<'_>,
    s: &Bound<'_, PyAny>,
    name: &str,
) -> PyResult<Option<Vec<f64>>> {
    let attr = s.getattr(name)?;
    if attr.is_none() {
        return Ok(None);
    }
    let v: Vec<f64> = py
        .import("numpy")?
        .call_method1("asarray", (attr,))?
        .call_method0("ravel")?
        .call_method0("tolist")?
        .extract()?;
    Ok(Some(v))
}

/// Clean and noisy values of one sensor kind, one row per sample.
type SampleRows = (Array2<f64>, Array2<f64>);

/// Read and check the sample times and state rows.
fn read_trajectory(
    times: numpy::PyReadonlyArray1<'_, f64>,
    states: numpy::PyReadonlyArray2<'_, f64>,
    epoch: f64,
    interval: f64,
) -> PyResult<(Vec<f64>, Vec<Vec<f64>>)> {
    let times = times.as_array().to_vec();
    let states: Vec<Vec<f64>> = states
        .as_array()
        .rows()
        .into_iter()
        .map(|row| row.to_vec())
        .collect();
    if !epoch.is_finite()
        || times.iter().any(|x| !x.is_finite() || *x < 0.)
        || times.windows(2).any(|w| w[1] < w[0])
        || states.iter().flatten().any(|x| !x.is_finite())
    {
        return Err(PyValueError::new_err(
            "sensor trajectory must be finite and times nonnegative and ordered",
        ));
    }
    if !interval.is_finite()
        || interval <= 0.
        || times.len() != states.len()
        || states.iter().any(|x| x.len() < BASE_SIZE)
    {
        return Err(PyValueError::new_err(
            "invalid sensor trajectory or interval",
        ));
    }
    Ok((times, states))
}

/// The sensors of a trajectory run with their star gates and reading widths.
struct SensorSet {
    specs: Vec<SensorSpec>,
    star_gates: Vec<Option<StarGate>>,
    counts: [usize; SENSOR_KIND_COUNT],
}

impl SensorSet {
    /// Read every sensor, in order, and number its columns within its kind.
    fn from_py(
        py: Python<'_>,
        sensors: &Bound<'_, PyAny>,
        environment: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        let records = sensor_records(py, sensors)?;
        let (specs, counts) = sensor_specs(&records)?;
        let star_gates = star_gates(py, &records, &specs, environment)?;
        Ok(Self {
            specs,
            star_gates,
            counts,
        })
    }

    fn needs_sun(&self) -> bool {
        self.counts[SENSOR_AUTONOMOUS_STAR_TRACKER]
            + self.counts[SENSOR_COARSE_SUN_SENSOR]
            + self.counts[SENSOR_FINE_SUN_SENSOR]
            > 0
    }

    /// Empty rows of every sensor kind. A row without a reading stays NaN.
    fn allocate(&self, rows: usize) -> Vec<SampleRows> {
        let empty = |width| Array2::from_elem((rows, width), f64::NAN);
        self.counts.iter().map(|&n| (empty(n), empty(n))).collect()
    }
}

/// Load the ephemeris that Sun sensors and star trackers need.
fn load_sun_ephemeris(
    r: &mut Runtime,
    runtime: &Bound<'_, PyAny>,
    environment: &Bound<'_, PyAny>,
) -> PyResult<()> {
    if environment.getattr("ephemeris")?.is_none() {
        return Err(PyValueError::new_err(
            "Sun and star tracker sensors require an ephemeris",
        ));
    }
    if r.ephemeris.is_none() {
        let path: String = runtime.getattr("ephemeris_path")?.extract()?;
        r.ephemeris = Some(
            ephemeris_native::NativeEphemeris::from_path(std::path::Path::new(&path))
                .map_err(PyValueError::new_err)?,
        );
    }
    Ok(())
}

/// True state and environment at one sample, in SI units.
struct Truth<'a> {
    y: &'a [f64],
    q: [f64; 4],
    w: [f64; 3],
    pos: [f64; 3],
    vel: [f64; 3],
    /// Vectors from the spacecraft to the Earth, the Sun and the Moon.
    earth: [f64; 3],
    sun: [f64; 3],
    sun_dir: [f64; 3],
    moon: [f64; 3],
    /// Whether any part of the Sun is visible.
    visible: bool,
    field: [f64; 3],
    specific: [f64; 3],
}

/// The vector to the Sun, its unit vector and whether the Sun is visible.
fn sun_state(pos: [f64; 3], jd: f64, r: &Runtime) -> Result<([f64; 3], [f64; 3], bool), String> {
    let sp = super::scale3(
        r.ephemeris
            .as_ref()
            .unwrap()
            .position_km(
                0,
                magnetic_native::native_tdb_jd(jd).map_err(|e| e.to_string())?,
            )
            .map_err(|e| e.to_string())?,
        1000.,
    );
    let sun = super::sub3(sp, pos);
    let mut sun_dir = [0.; 3];
    let sun_norm = (sun[0] * sun[0] + sun[1] * sun[1] + sun[2] * sun[2]).sqrt();
    if sun_norm > 0. {
        let inv = 1. / sun_norm;
        sun_dir = [sun[0] * inv, sun[1] * inv, sun[2] * inv];
    }
    let visible =
        ephemeris_native::native_eclipse(pos, sp, r.radius, ephemeris_native::SUN_RADIUS_M).0 > 0.;
    Ok((sun, sun_dir, visible))
}

/// Acceleration without gravity, which is what an accelerometer senses.
fn specific_force(y: &[f64], pos: [f64; 3], jd: f64, r: &Runtime) -> Result<[f64; 3], String> {
    let d = super::derivative_vec(y, jd, r)?;
    let g = gravity_native::native_acceleration(pos, r.mu, r.radius, &r.zonals)
        .map_err(|e| e.to_string())?;
    Ok(super::sub3(
        super::vec3(&d[VELOCITY..]),
        super::add3(g, super::third_body_acceleration(pos, jd, r)?),
    ))
}

impl<'a> Truth<'a> {
    /// Evaluate only the environment that `sensors` need; the rest stays zero.
    fn at(
        y: &'a [f64],
        jd: f64,
        sensors: &SensorSet,
        r: &Runtime,
        magnetic: Option<&magnetic_native::NativeMagneticField>,
    ) -> Result<Self, String> {
        let pos = super::vec3(&y[POSITION..]);
        let (sun, sun_dir, visible) = if sensors.needs_sun() {
            sun_state(pos, jd, r)?
        } else {
            ([0.; 3], [0.; 3], false)
        };
        let moon = gate_moon(&sensors.star_gates, r, jd, pos)?;
        let field = if sensors.counts[SENSOR_MAGNETOMETER] > 0 {
            magnetic
                .ok_or_else(|| "magnetometer requires a magnetic model".to_owned())?
                .field_inertial_tesla(pos, jd)
                .map_err(|e| e.to_string())?
        } else {
            [0.; 3]
        };
        let specific = if sensors.counts[SENSOR_ACCELEROMETER] > 0 {
            specific_force(y, pos, jd, r)?
        } else {
            [0.; 3]
        };
        Ok(Self {
            y,
            q: [y[0], y[1], y[2], y[3]],
            w: super::vec3(&y[RATES..]),
            pos,
            vel: super::vec3(&y[VELOCITY..]),
            earth: pos.map(|x| -x),
            sun,
            sun_dir,
            moon,
            visible,
            field,
            specific,
        })
    }

    /// The direction a fine Sun (kind 4) or fine Earth sensor (kind 5) measures.
    fn fine_target(&self, kind: usize) -> [f64; 3] {
        if kind == SENSOR_FINE_SUN_SENSOR {
            self.sun
        } else {
            self.earth
        }
    }
}

/// Whether an enabled sensor gives a reading. An eclipse, a target outside the
/// field of view, a blinded star tracker or a closed star gate prevents one.
fn sensor_available(s: &SensorSpec, gate: Option<&StarGate>, truth: &Truth) -> bool {
    let available = match s.kind {
        SENSOR_AUTONOMOUS_STAR_TRACKER => s.tracker_available(truth.earth, truth.sun, truth.q),
        SENSOR_COARSE_SUN_SENSOR => truth.visible,
        SENSOR_FINE_SUN_SENSOR | SENSOR_FINE_EARTH_SENSOR => k::fine_direction_available(
            truth.fine_target(s.kind),
            truth.q,
            s.ori,
            s.mis,
            s.fov,
            true,
            s.kind == SENSOR_FINE_EARTH_SENSOR || truth.visible,
        ),
        SENSOR_GYROSCOPE | SENSOR_MAGNETOMETER | SENSOR_GNSS | SENSOR_ACCELEROMETER => true,
        // sensor_specs accepts only the kinds of the generated table.
        _ => unreachable!("unknown sensor kind"),
    };
    available
        && gate
            .iter()
            .all(|g| g.open(truth.q, s.ori, s.mis, truth.pos, truth.moon))
}

/// Bias and noise of one sensor at one sample. The clean value (`noisy` false
/// in the functions below) has neither.
struct SensorErrors {
    bias: [f64; 6],
    chol3: [[f64; 3]; 3],
    draw: Vec<f64>,
}

impl SensorErrors {
    /// Noise of sensor `index` at `tick` is Philox(seed; tick, index).
    fn new(s: &SensorSpec, truth: &Truth, seed: u64, tick: u64, index: usize) -> Self {
        Self {
            draw: philox_native::philox::standard_normals(seed, tick, index as u32, 6),
            chol3: std::array::from_fn(|i| std::array::from_fn(|j| s.chol[i][j])),
            bias: scaled_bias(
                s,
                truth.w,
                truth.q,
                truth.field,
                truth.specific,
                truth.sun_dir,
                truth.sun,
                truth.earth,
                truth.pos,
                truth.vel,
            ),
        }
    }

    fn bias3(&self) -> [f64; 3] {
        [self.bias[0], self.bias[1], self.bias[2]]
    }

    fn noise3(&self, noisy: bool) -> k::MeasurementNoise<[f64; 3]> {
        k::MeasurementNoise::when(noisy, [self.draw[0], self.draw[1], self.draw[2]])
    }
}

/// Body rate in the sensor frame.
fn measure_gyroscope(s: &SensorSpec, truth: &Truth, e: &SensorErrors, noisy: bool) -> [f64; 3] {
    k::rate_measurement(
        truth.w,
        s.ori,
        s.mis,
        e.bias3(),
        e.chol3,
        s.saturation,
        noisy,
        e.noise3(noisy),
    )
}

/// A magnetometer measures the field, an accelerometer the specific force.
fn measure_vector(
    s: &SensorSpec,
    inertial: [f64; 3],
    truth: &Truth,
    e: &SensorErrors,
    noisy: bool,
) -> [f64; 3] {
    k::vector_measurement(
        inertial,
        truth.q,
        s.ori,
        s.mis,
        e.bias3(),
        e.chol3,
        s.saturation,
        noisy,
        e.noise3(noisy),
    )
}

/// The attitude quaternion of the sensor frame.
fn measure_star_tracker(s: &SensorSpec, truth: &Truth, e: &SensorErrors, noisy: bool) -> [f64; 4] {
    k::star_tracker_measurement(truth.q, s.ori, s.mis, e.chol3, e.noise3(noisy))
}

/// Output of a coarse Sun sensor, with earthshine when it has an albedo.
fn measure_coarse_sun(s: &SensorSpec, truth: &Truth, e: &SensorErrors, noisy: bool) -> f64 {
    k::scalar_sun_measurement_with_earthshine_in_cone(
        truth.sun_dir,
        truth.q,
        s.ori,
        s.mis,
        s.normal,
        s.sensitivity,
        e.bias[0],
        s.std,
        s.saturation,
        noisy,
        k::MeasurementNoise::when(noisy, e.draw[0]),
        earthshine(s, truth.q, truth.sun, truth.pos),
        s.fov[0],
    )
}

/// The two angles of a fine Sun or fine Earth sensor.
fn measure_fine_direction(
    s: &SensorSpec,
    truth: &Truth,
    e: &SensorErrors,
    noisy: bool,
) -> [f64; 2] {
    k::fine_direction_measurement(
        truth.fine_target(s.kind),
        truth.q,
        s.ori,
        s.mis,
        [e.bias[0], e.bias[1]],
        [[s.chol[0][0], s.chol[0][1]], [s.chol[1][0], s.chol[1][1]]],
        noisy,
        k::MeasurementNoise::when(noisy, [e.draw[0], e.draw[1]]),
    )
}

/// Position, then velocity.
fn measure_gnss(s: &SensorSpec, truth: &Truth, e: &SensorErrors, noisy: bool) -> [f64; 6] {
    std::array::from_fn(|i| {
        let base = if i < 3 {
            truth.pos[i]
        } else {
            truth.vel[i - 3]
        };
        if noisy {
            base + e.bias[i] + (0..6).map(|j| s.chol[i][j] * e.draw[j]).sum::<f64>()
        } else {
            base
        }
    })
}

/// Write the clean and the noisy value of one sensor into `row`.
fn store_measurement(
    s: &SensorSpec,
    truth: &Truth,
    errors: &SensorErrors,
    output: &mut SampleRows,
    row: usize,
) {
    for (noisy, rows) in [(false, &mut output.0), (true, &mut output.1)] {
        let mut store = |values: &[f64]| {
            for (j, &v) in values.iter().enumerate() {
                rows[[row, s.offset + j]] = v;
            }
        };
        match s.kind {
            SENSOR_GYROSCOPE => store(&measure_gyroscope(s, truth, errors, noisy)),
            SENSOR_MAGNETOMETER => store(&measure_vector(s, truth.field, truth, errors, noisy)),
            SENSOR_AUTONOMOUS_STAR_TRACKER => store(&measure_star_tracker(s, truth, errors, noisy)),
            SENSOR_COARSE_SUN_SENSOR => store(&[measure_coarse_sun(s, truth, errors, noisy)]),
            SENSOR_FINE_SUN_SENSOR | SENSOR_FINE_EARTH_SENSOR => {
                store(&measure_fine_direction(s, truth, errors, noisy))
            }
            SENSOR_ACCELEROMETER => store(&measure_vector(s, truth.specific, truth, errors, noisy)),
            SENSOR_GNSS => store(&measure_gnss(s, truth, errors, noisy)),
            // sensor_specs accepts only the kinds of the generated table.
            _ => unreachable!("unknown sensor kind"),
        }
    }
}

/// Name, start and end of each group of columns in an estimate row.
type EstimateColumns = [(&'static str, usize, usize); 11];

/// An augmented filter puts its covariance after its other columns, an EKF has
/// a 7x7 covariance and the others have a 6x6 one.
fn estimate_columns(state: &EstimateState) -> EstimateColumns {
    let after_augmented = |aug: &super::augmented_attitude_mekf::AugmentedRuntimeState| {
        let start = 96 + aug.aug_state.len();
        (start, start + aug.n_total * aug.n_total)
    };
    let covariance = match state {
        EstimateState::Ekf(_) => (7, 56),
        EstimateState::AugmentedMekf(aug) => after_augmented(aug),
        EstimateState::AugmentedUkf(aug) => after_augmented(&aug.base),
        EstimateState::AugmentedSrukf(aug) => after_augmented(&aug.base),
        _ => (7, 43),
    };
    let d = if matches!(state, EstimateState::Ekf(_)) {
        56
    } else {
        43
    };
    [
        ("estimated_attitude", 0, 4),
        ("estimated_rate", 4, 7),
        ("estimated_covariance", covariance.0, covariance.1),
        ("measurement_innovation", d, d + 3),
        ("measurement_innovation_covariance", d + 3, d + 12),
        ("normalized_innovation_squared", d + 12, d + 13),
        ("normalized_estimation_error_squared", d + 13, d + 14),
        ("measurement_residual", d + 14, d + 17),
        ("kalman_gain", d + 17, d + 35),
        ("estimated_attitude_covariance", d + 35, d + 44),
        ("estimated_rate_covariance", d + 44, d + 53),
    ]
}

/// Quaternion, rate and covariance of a single-frame attitude solution.
fn store_determination(base: &super::base::AttitudeEstimator, out: &mut [f64]) {
    out[QUATERNION..RATES].copy_from_slice(&base.quaternion);
    out[RATES..POSITION].copy_from_slice(&base.rate);
    for i in 0..6 {
        out[7 + 6 * i..13 + 6 * i].copy_from_slice(&base.covariance[i]);
    }
}

/// An attitude estimator run on the sampled readings.
struct EstimatorRun {
    state: EstimateState,
    config: super::attitude_mekf::SensorConfig,
    nees: bool,
    /// Readings of all sensors at one sample, in sensor order.
    readings: Vec<f64>,
    previous_time: f64,
    batched_workspace: super::attitude_batched_ukf::BatchedWorkspace,
    /// Estimates and diagnostics, one row per sample, and their named columns.
    estimates: Array2<f64>,
    columns: EstimateColumns,
}

impl EstimatorRun {
    fn new(state: EstimateState, specs: &[SensorSpec], nees: bool, rows: usize) -> Self {
        let columns = estimate_columns(&state);
        let width = columns.iter().map(|column| column.2).max().unwrap_or(0);
        Self {
            state,
            config: estimator_config(specs),
            nees,
            readings: vec![f64::NAN; specs.iter().map(|s| SENSOR_WIDTH[s.kind]).sum()],
            previous_time: 0.,
            batched_workspace: Default::default(),
            estimates: Array2::from_elem((rows, width), f64::NAN),
            columns,
        }
    }

    /// Give the filter the readings and reference vectors of `row`, then step it.
    fn update(
        &mut self,
        time: f64,
        truth: &Truth,
        specs: &[SensorSpec],
        output: &[SampleRows],
        row: usize,
    ) -> Result<(), String> {
        self.readings.fill(f64::NAN);
        for (i, s) in specs.iter().enumerate() {
            self.config.reference[i] = match s.kind {
                SENSOR_MAGNETOMETER => truth.field,
                SENSOR_COARSE_SUN_SENSOR | SENSOR_FINE_SUN_SENSOR => truth.sun,
                SENSOR_FINE_EARTH_SENSOR => truth.earth,
                _ => [0.0; 3],
            };
            for j in 0..SENSOR_WIDTH[s.kind] {
                self.readings[self.config.offsets[i] + j] = output[s.kind].1[[row, s.offset + j]];
            }
        }
        let dt = time - self.previous_time;
        self.previous_time = time;
        self.step(dt, truth, row).map_err(str::to_owned)
    }

    /// Step the filter and store its diagnostics in `row`.
    fn step(&mut self, dt: f64, truth: &Truth, row: usize) -> Result<(), &'static str> {
        use super::attitude_determination::{step_determination, step_request};
        let (readings, config) = (&self.readings, &self.config);
        let (y, nees, visible) = (truth.y, self.nees, truth.visible);
        let (field, sun, earth) = (truth.field, truth.sun, truth.earth);
        let zero = [0.0; 3];
        let mut estimates = self.estimates.row_mut(row);
        let out = estimates.as_slice_mut().expect("rows are contiguous");
        let mut store = |values: &[f64]| out[..values.len()].copy_from_slice(values);
        match &mut self.state {
            EstimateState::Mekf(s) => store(&super::attitude_mekf::step_diagnostics(
                s, dt, readings, config, y, nees,
            )?),
            EstimateState::Ekf(s) => store(&super::attitude_ekf::step_diagnostics(
                s, dt, readings, config, y, nees,
            )?),
            EstimateState::Ukf(s) => store(&super::attitude_sequential_ukf::step_diagnostics_sun(
                s, dt, readings, config, y, nees, visible,
            )?),
            EstimateState::BatchedUkf(s) => store(
                &super::attitude_batched_ukf::step_diagnostics_with_workspace(
                    s,
                    dt,
                    readings,
                    config,
                    y,
                    nees,
                    None,
                    &mut self.batched_workspace,
                )?,
            ),
            EstimateState::Srukf(s) => {
                store(&super::attitude_sequential_srukf::step_diagnostics_sun(
                    s, dt, readings, config, y, nees, visible,
                )?)
            }
            EstimateState::AugmentedMekf(s) => {
                store(&super::augmented_attitude_mekf::step_diagnostics(
                    s, dt, readings, config, zero, zero, field,
                )?)
            }
            EstimateState::AugmentedUkf(s) => {
                store(&super::augmented_attitude_ukf::step_diagnostics(
                    s, dt, readings, config, zero, zero, field,
                )?)
            }
            EstimateState::AugmentedSrukf(s) => {
                store(&super::augmented_attitude_srukf::step_diagnostics(
                    s, dt, readings, config, zero, zero, field,
                )?)
            }
            EstimateState::Quest(s) => {
                // One weight per sensor, checked when the state was read; none
                // means 1.0 for every sensor.
                step_determination(
                    true,
                    &mut s.base.quaternion,
                    &mut s.base.rate,
                    &mut s.base.covariance,
                    readings,
                    config,
                    field,
                    sun,
                    earth,
                    s.weights.as_deref().unwrap_or(&[]),
                );
                store_determination(&s.base, out);
            }
            EstimateState::Triad(s) => {
                step_determination(
                    false,
                    &mut s.quaternion,
                    &mut s.rate,
                    &mut s.covariance,
                    readings,
                    config,
                    field,
                    sun,
                    earth,
                    &[],
                );
                store_determination(s, out);
            }
            EstimateState::Request(s) => {
                step_request(
                    &mut s.base.quaternion,
                    &mut s.base.rate,
                    &mut s.base.covariance,
                    &mut s.memory,
                    s.rho,
                    dt,
                    readings,
                    config,
                    field,
                    sun,
                    earth,
                    s.weights.as_deref().unwrap_or(&[]),
                );
                store_determination(&s.base, out);
                for i in 0..3 {
                    for j in 0..3 {
                        out[78 + 3 * i + j] = s.base.covariance[i][j];
                        out[87 + 3 * i + j] = s.base.covariance[3 + i][3 + j];
                    }
                }
            }
        }
        Ok(())
    }
}

/// Samples every sensor along a given trajectory, then runs the estimator.
struct TrajectorySampler {
    epoch: f64,
    interval: f64,
    seed: u64,
    sensors: SensorSet,
    runtime: Runtime,
    /// Field model of the magnetometers when the dynamics have none.
    sampling_magnetic: Option<magnetic_native::NativeMagneticField>,
    estimator: Option<EstimatorRun>,
    previous_time: Option<f64>,
}

impl TrajectorySampler {
    /// Sample each time on the interval grid; the other rows stay NaN.
    fn run(&mut self, times: &[f64], states: &[Vec<f64>]) -> Result<Vec<SampleRows>, String> {
        let mut output = self.sensors.allocate(times.len());
        for (row, (&time, y)) in times.iter().zip(states).enumerate() {
            let tick = (time / self.interval).round();
            if (time - tick * self.interval).abs() > super::GRID_RTOL * time.abs() {
                continue;
            }
            self.sample(y, time, tick as u64, &mut output, row)?;
        }
        Ok(output)
    }

    /// Sample all sensors at one time into `row`, then step the estimator.
    fn sample(
        &mut self,
        y: &[f64],
        time: f64,
        tick: u64,
        output: &mut [SampleRows],
        row: usize,
    ) -> Result<(), String> {
        self.advance_biases(time, tick)?;
        let jd = self.epoch + time / 86400.;
        let r = &self.runtime;
        let magnetic = r.magnetic.as_ref().or(self.sampling_magnetic.as_ref());
        let truth = Truth::at(y, jd, &self.sensors, r, magnetic)?;
        let specs = &self.sensors.specs;
        for (index, (s, gate)) in specs.iter().zip(&self.sensors.star_gates).enumerate() {
            if !s.enabled || !sensor_available(s, gate.as_ref(), &truth) {
                continue;
            }
            let errors = SensorErrors::new(s, &truth, self.seed, tick, index);
            store_measurement(s, &truth, &errors, &mut output[s.kind], row);
        }
        match self.estimator.as_mut() {
            Some(estimator) => estimator.update(time, &truth, specs, output, row),
            None => Ok(()),
        }
    }

    /// Truth bias models advance once per sample, as in SimulationSampler and
    /// the C++ sampler. The first sample keeps the initial bias.
    fn advance_biases(&mut self, time: f64, tick: u64) -> Result<(), String> {
        match self.previous_time {
            None => self.previous_time = Some(time),
            Some(previous) if time > previous => {
                advance_biases(&mut self.sensors.specs, self.seed, tick, time - previous)?;
                self.previous_time = Some(time);
            }
            Some(_) => {}
        }
        Ok(())
    }
}

/// The sampled readings and estimates as named arrays.
fn samples_to_pydict(
    py: Python<'_>,
    output: Vec<SampleRows>,
    estimator: Option<EstimatorRun>,
) -> PyResult<Py<PyAny>> {
    let result = PyDict::new(py);
    for (kind, (a, b)) in output.into_iter().enumerate() {
        result.set_item(format!("{}_clean", SENSOR_NAMES[kind]), a.into_pyarray(py))?;
        result.set_item(
            format!("{}_reading", SENSOR_NAMES[kind]),
            b.into_pyarray(py),
        )?;
    }
    if let Some(e) = estimator {
        for (name, start, end) in e.columns {
            result.set_item(
                name,
                e.estimates
                    .slice(numpy::ndarray::s![.., start..end])
                    .to_owned()
                    .into_pyarray(py),
            )?;
        }
    }
    Ok(result.into())
}

/// Sample states at elapsed times (s) from UTC Julian date epoch with interval in seconds.
#[pyfunction]
#[pyo3(signature=(times, states, epoch, interval, runtime, sensors, environment, seed=0, estimator=None, nees=false))]
pub fn sample_sensors(
    py: Python<'_>,
    times: numpy::PyReadonlyArray1<'_, f64>,
    states: numpy::PyReadonlyArray2<'_, f64>,
    epoch: f64,
    interval: f64,
    runtime: &Bound<'_, PyAny>,
    sensors: &Bound<'_, PyAny>,
    environment: &Bound<'_, PyAny>,
    seed: u64,
    estimator: Option<&Bound<'_, PyAny>>,
    nees: bool,
) -> PyResult<Py<PyAny>> {
    let (times, states) = read_trajectory(times, states, epoch, interval)?;
    let set = SensorSet::from_py(py, sensors, environment)?;
    // Keep post-hoc and in-loop sampling on the same estimator constructors.
    let estimate = match estimator.filter(|e| !e.is_none()) {
        None => None,
        Some(e) => {
            let inertia = runtime.getattr("inertia")?;
            estimate_state_from_py(py, e, set.specs.len(), sensors, &inertia)?
        }
    };
    let saturation = saturation_for(estimator)?;
    let estimator = estimate.map(|e| {
        let mut run = EstimatorRun::new(e, &set.specs, nees, times.len());
        super::simulation_sampling::set_saturation(&mut run.config, saturation);
        run
    });
    let mut r = Runtime::from_py(py, runtime)?;
    if set.needs_sun() {
        load_sun_ephemeris(&mut r, runtime, environment)?;
    }
    let sampling_magnetic =
        sampling_magnetic_model(runtime, &r, set.counts[SENSOR_MAGNETOMETER] > 0, false)?;
    let mut sampler = TrajectorySampler {
        epoch,
        interval,
        seed,
        sensors: set,
        runtime: r,
        sampling_magnetic,
        estimator,
        previous_time: None,
    };
    let (output, estimator) = py
        .detach(move || {
            let output = sampler.run(&times, &states)?;
            Ok((output, sampler.estimator))
        })
        .map_err(|e: String| PyValueError::new_err(e))?;
    samples_to_pydict(py, output, estimator)
}
