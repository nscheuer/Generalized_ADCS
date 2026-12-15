//! Batched native sensor evaluation and PyO3 helpers for in-loop SimulationSampler.
use super::{
    sensor_kernels as k,
    simulation_sampling::{
        advance_biases, earthshine, scaled_bias, EstimateState, ModelSatellite, SensorSpec,
        SimulationSampler, SENSOR_CLASSES, SENSOR_NAMES, SENSOR_WIDTH,
    },
    Runtime,
};
use super::process_model::{
    ProcessModel, Propagation, PropagationOptions, RESIDUAL_DIPOLE, SRP,
};
use numpy::{ndarray::Array2, IntoPyArray};
use pyo3::{exceptions::PyValueError, prelude::*, types::PyDict};

fn extract_augmented_runtime_state(
    py: Python<'_>,
    e: &PyAny,
    sensors: &PyAny,
    inertia_py: &PyAny,
) -> PyResult<super::augmented_attitude_mekf::AugmentedRuntimeState> {
    let q = array::<4>(py, e, "quaternion")?;
    let w = array::<3>(py, e, "rate")?;
    let cov_rows: Vec<Vec<f64>> = e
        .getattr("covariance")?
        .call_method0("tolist")?
        .extract()?;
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

/// Read the plain filters' propagation options from an estimator object.
fn extract_propagation_options(py: Python<'_>, e: &PyAny) -> PyResult<PropagationOptions> {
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

/// Build the plain filter's process model from the runtime, the options and
/// the actuators' noise. With the estimator's own `model` satellite the
/// inertia and the actuator geometry are the model's (`adcs` is then the
/// model's ADCS, whose actuators give the default control noise).
fn build_process_model(
    r: &Runtime,
    options: &PropagationOptions,
    adcs: Option<&PyAny>,
    model: Option<&ModelSatellite>,
) -> PyResult<ProcessModel> {
    let noise = match &options.control_noise {
        Some(noise) => noise.clone(),
        None => {
            let mut noise = Vec::new();
            match adcs.filter(|a| !a.is_none()) {
                Some(adcs) => {
                    for name in ["reaction_wheels", "magnetorquers"] {
                        for actuator in adcs.getattr(name)?.iter()? {
                            noise.push(actuator?.getattr("noise")?.extract::<f64>()?);
                        }
                    }
                }
                None => noise.resize(r.wheel_axes.len() + r.mtq_axes.len(), 0.0),
            }
            noise
        }
    };
    let (inertia, wheel_axes, wheel_inertias, mtq_axes) = match model {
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
    ProcessModel::new(
        options.flags(),
        options.inertia.unwrap_or(inertia),
        wheel_axes,
        wheel_inertias,
        mtq_axes,
        &noise,
        r.normals.clone(),
        r.arms.clone(),
        r.areas.clone(),
        r.drag_coefficients.clone(),
        r.optical_coefficients.clone(),
        r.dipole,
        r.mu,
    )
    .map_err(PyValueError::new_err)
}

/// The propagation options of a plain filter (EKF, MEKF and the UKF family);
/// `None` for the augmented filters and the determinations, which keep their
/// own model.
fn plain_options(py: Python<'_>, e: &PyAny) -> PyResult<Option<PropagationOptions>> {
    Ok(match e.get_type().name()? {
        "AttitudeMEKF" | "AttitudeEKF" | "AttitudeSequentialUKF" | "AttitudeBatchedUKF"
        | "AttitudeSequentialSRUKF" => Some(extract_propagation_options(py, e)?),
        _ => None,
    })
}

/// The dynamics process model of one estimator object: its own propagation
/// mode, inertia, disturbance torques and control noise. `None` predicts at
/// constant rate.
pub(super) fn process_model_for(
    py: Python<'_>,
    e: &PyAny,
    r: &Runtime,
    adcs: Option<&PyAny>,
    model: Option<&ModelSatellite>,
) -> PyResult<Option<ProcessModel>> {
    match plain_options(py, e)? {
        Some(options) if options.propagation == Propagation::Dynamics => {
            Ok(Some(build_process_model(r, &options, adcs, model)?))
        }
        _ => Ok(None),
    }
}

/// Load what an estimator's disturbance torques need (the ephemeris for the
/// Sun, a magnetic field for the residual dipole), or reject the estimator.
fn load_process_environment(
    r: &mut Runtime,
    runtime_py: &PyAny,
    environment: &PyAny,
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
    if flags & RESIDUAL_DIPOLE != 0 && r.magnetic.is_none() {
        r.magnetic = Some(match runtime_py.getattr("magnetic_kind")?.extract::<i32>()? {
            1 => magnetic_native::NativeMagneticField::igrf14().map_err(PyValueError::new_err)?,
            2 => magnetic_native::NativeMagneticField::chaos8(
                runtime_py.getattr("magnetic_include_static")?.extract()?,
            )
            .map_err(PyValueError::new_err)?,
            _ => {
                return Err(PyValueError::new_err(
                    "the residual_dipole disturbance torque requires a magnetic field model",
                ))
            }
        });
    }
    Ok(())
}

/// The attitude estimator objects of a run: the subsystem's, then each ADCS
/// mode's (an object once).
pub(super) fn run_estimators<'py>(
    estimator: Option<&'py PyAny>,
    adcs: Option<&'py PyAny>,
) -> PyResult<Vec<&'py PyAny>> {
    let mut all: Vec<&PyAny> = Vec::new();
    if let Some(e) = estimator.filter(|e| !e.is_none()) {
        all.push(e);
    }
    if let Some(adcs) = adcs.filter(|a| !a.is_none()) {
        if adcs.hasattr("state_machine")? {
            let machine = adcs.getattr("state_machine")?;
            if !machine.is_none() {
                for mode in machine.getattr("modes")?.iter()? {
                    let e = mode?.getattr("estimator")?;
                    if !e.is_none() && !all.iter().any(|known| known.is(e)) {
                        all.push(e);
                    }
                }
            }
        }
    }
    Ok(all)
}

/// Read one sensor's configuration for the in-loop and post-hoc samplers.
fn sensor_spec(py: Python<'_>, s: &PyAny, kind: usize, offset: usize) -> PyResult<SensorSpec> {
    let mut c = SensorSpec {
        kind,
        offset,
        enabled: s.getattr("enabled")?.extract()?,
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
        earth_radius: 6378137.0, // WGS84, as CoarseSunSensor
    };
    // The truth bias model, when the sensor has one; `bias` stays the
    // current value read below, which is also what the estimator is told.
    if kind != 2 && s.hasattr("bias_model")? {
        let model = s.getattr("bias_model")?;
        let (lower, upper): (&PyAny, &PyAny) = model.getattr("bounds")?.extract()?;
        let width = SENSOR_WIDTH[kind];
        for (target, source) in [
            (&mut c.bias_drift, model.getattr("drift_rate")?),
            (&mut c.bias_std, model.getattr("std_bias")?),
            (&mut c.bias_lower, lower),
            (&mut c.bias_upper, upper),
            (&mut c.bias_scale, model.getattr("scale_factor_error")?),
        ] {
            let values: Vec<f64> = py
                .import("numpy")?
                .call_method1("asarray", (source, "float64"))?
                .call_method0("ravel")?
                .call_method0("tolist")?
                .extract()?;
            if values.len() != width {
                return Err(PyValueError::new_err("invalid sensor bias model"));
            }
            target[..width].copy_from_slice(&values);
        }
    }
    if kind != 6 {
        c.ori = array(py, s, "orientation")?;
        c.mis = array(py, s, "misalignment")?;
    }
    if kind == 3 {
        c.normal = array(py, s, "normal")?;
        c.bias[0] = s.getattr("bias")?.extract()?;
        c.sensitivity = s.getattr("sensitivity")?.extract()?;
        c.std = s.getattr("noise_std")?.extract()?;
        // Earthshine is optional; sensors saved before it existed have none.
        if s.hasattr("albedo")? {
            c.albedo = s.getattr("albedo")?.extract()?;
            c.earth_radius = s.getattr("earth_radius")?.extract()?;
        }
    } else {
        let l: Vec<Vec<f64>> = s
            .getattr("noise_cholesky")?
            .call_method0("tolist")?
            .extract()?;
        let width = if kind == 2 { 3 } else { SENSOR_WIDTH[kind] };
        if l.len() != width || l.iter().any(|r| r.len() != width) {
            return Err(PyValueError::new_err("invalid sensor noise matrix"));
        }
        for i in 0..width {
            for j in 0..width {
                c.chol[i][j] = l[i][j];
            }
        }
        if kind != 2 {
            let b: Vec<f64> = s.getattr("bias")?.call_method0("tolist")?.extract()?;
            if b.len() != width {
                return Err(PyValueError::new_err("invalid sensor bias"));
            }
            c.bias[..width].copy_from_slice(&b);
        }
    }
    if [0, 1, 3, 7].contains(&kind) {
        c.saturation = s.getattr("saturation_value")?.extract()?;
    }
    if kind == 2 || kind == 3 {
        c.fov[0] = s.getattr("fov_half_angle")?.extract()?;
    }
    if kind == 2 {
        c.fov[1] = s.getattr("earth_limb_margin")?.extract()?;
    }
    if kind == 4 || kind == 5 {
        c.fov = array(py, s, "fov_half_angles")?;
    }
    Ok(c)
}

/// A star tracker's gates, or `None` when it uses none (the default).
fn star_gate(
    py: Python<'_>,
    s: &PyAny,
    environment: &PyAny,
) -> PyResult<Option<super::simulation_sampling::StarGate>> {
    let read = |name: &str| -> PyResult<f64> {
        Ok(if s.hasattr(name)? { s.getattr(name)?.extract()? } else { 0.0 })
    };
    let min_stars = read("min_stars")? as usize;
    let moon = read("moon_exclusion_half_angle")?;
    if min_stars == 0 && moon == 0.0 {
        return Ok(None);
    }
    let directions = if min_stars > 0 {
        let catalogue = if s.getattr("use_environment_catalogue")?.extract::<bool>()?
            && !environment.getattr("star_catalogue")?.is_none()
        {
            environment.getattr("star_catalogue")?
        } else {
            s.getattr("star_catalogue")?
        };
        star_catalogue_native::star_catalogue_from_py(py, catalogue)?
            .directions()
            .to_vec()
    } else {
        Vec::new()
    };
    Ok(Some(super::simulation_sampling::StarGate {
        min_stars,
        star_fov_half_angle: read("star_fov_half_angle")?,
        moon_exclusion_half_angle: moon,
        directions: std::sync::Arc::new(directions),
    }))
}

/// The runtime state of an attitude estimator object. `sensors` are the ADCS
/// sensors (sensor bias blocks and QUEST weights) and `inertia_py` the
/// satellite inertia an augmented filter falls back on.
pub(super) fn estimate_state_from_py(
    py: Python<'_>,
    e: &PyAny,
    sensor_count: usize,
    sensors: &PyAny,
    inertia_py: &PyAny,
) -> PyResult<Option<EstimateState>> {
    Ok(match e.get_type().name()? {
            "AttitudeQUEST" | "AttitudeTRIAD" => {
                let name = e.get_type().name()?;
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
                    .with_fine_sensor_underweighting(e.getattr("fine_sensor_underweighting")?.extract()?)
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
                    .with_fine_sensor_underweighting(e.getattr("fine_sensor_underweighting")?.extract()?)
                    .with_fine_sensor_no_reading_update(
                        e.getattr("fine_sensor_no_reading_update")?.extract()?,
                    ),
                ))
            }
            "AugmentedAttitudeMEKF" => Some(EstimateState::AugmentedMekf(
                extract_augmented_runtime_state(py, e, sensors, inertia_py)?,
            )),
            "AugmentedAttitudeUKF" => {
                let base = extract_augmented_runtime_state(
                    py,
                    e,
                    sensors,
                    inertia_py,
                )?;
                Some(EstimateState::AugmentedUkf(
                    super::augmented_attitude_ukf::AugmentedUkfRuntimeState {
                        base,
                        alpha: e.getattr("alpha")?.extract()?,
                        beta: e.getattr("beta")?.extract()?,
                        kappa: e.getattr("kappa")?.extract()?,
                    },
                ))
            }
            "AugmentedAttitudeSRUKF" => {
                let base = extract_augmented_runtime_state(
                    py,
                    e,
                    sensors,
                    inertia_py,
                )?;
                Some(EstimateState::AugmentedSrukf(
                    super::augmented_attitude_srukf::AugmentedSrukfRuntimeState {
                        base,
                        alpha: e.getattr("alpha")?.extract()?,
                        beta: e.getattr("beta")?.extract()?,
                        kappa: e.getattr("kappa")?.extract()?,
                    },
                ))
            }
            _ => return Err(PyValueError::new_err("unsupported Rust estimator")),
    })
}

/// Sensor specs of a sensor list and the reading width of each sensor kind.
fn sensor_specs(py: Python<'_>, sensors: &PyAny) -> PyResult<(Vec<SensorSpec>, [usize; 8])> {
    let mut counts = [0; 8];
    let mut specs = Vec::new();
    for item in sensors.iter()? {
        let s = item?;
        let name = s.get_type().name()?;
        let kind = SENSOR_CLASSES
            .iter()
            .position(|x| *x == name)
            .ok_or_else(|| PyValueError::new_err(format!("unsupported sensor {name}")))?;
        specs.push(sensor_spec(py, s, kind, counts[kind])?);
        counts[kind] += SENSOR_WIDTH[kind];
    }
    Ok((specs, counts))
}

/// Read a model satellite from its prepared hardware and its ADCS.
pub(super) fn model_satellite(
    py: Python<'_>,
    model_runtime: &PyAny,
    model_adcs: &PyAny,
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
    for wheel in model_adcs.getattr("reaction_wheels")?.iter()? {
        wheel_max_torque.push(wheel?.getattr("max_torque")?.extract::<f64>()?);
    }
    Ok(ModelSatellite {
        specs: sensor_specs(py, model_adcs.getattr("sensors")?)?.0,
        inertia: [inertia[0], inertia[1], inertia[2]],
        wheel_axes: rows("wheel_axes")?,
        wheel_inertias: values("wheel_inertias")?,
        wheel_max_torque,
        mtq_axes: rows("mtq_axes")?,
        mtq_max_dipole: values("mtq_max_dipole")?,
    })
}

/// The model satellite one estimator owns: the `(estimator, model hardware,
/// model ADCS)` triple of `estimator_models` that names `e` by identity.
/// Returns the model and its ADCS; `None` when `e` assumes the plant.
pub(super) fn estimator_model_for<'py>(
    py: Python<'py>,
    e: &PyAny,
    estimator_models: Option<&'py PyAny>,
) -> PyResult<Option<(ModelSatellite, &'py PyAny)>> {
    let Some(entries) = estimator_models.filter(|m| !m.is_none()) else {
        return Ok(None);
    };
    for entry in entries.iter()? {
        let (owner, hardware, adcs): (&PyAny, &PyAny, &PyAny) = entry?.extract()?;
        if owner.is(e) && !hardware.is_none() {
            return Ok(Some((model_satellite(py, hardware, adcs)?, adcs)));
        }
    }
    Ok(None)
}

/// Build the in-loop sampler and the native runtime. `model_runtime` (a
/// model satellite's prepared hardware) and `model_adcs` are what the
/// controllers assume; `estimator_models` holds the model each estimator
/// owns. The plant sensors always sample the truth.
#[allow(clippy::too_many_arguments)]
pub(super) fn build_sampler_and_runtime(
    py: Python<'_>,
    epoch: f64,
    runtime_py: &PyAny,
    sensors: &PyAny,
    environment: &PyAny,
    seed: u64,
    estimator: Option<&PyAny>,
    nees: bool,
    force_ephemeris: bool,
    adcs: Option<&PyAny>,
    model_runtime: Option<&PyAny>,
    model_adcs: Option<&PyAny>,
    estimator_models: Option<&PyAny>,
) -> PyResult<(SimulationSampler, Runtime)> {
    let (specs, counts) = sensor_specs(py, sensors)?;
    let mut star_gates = Vec::new();
    for (item, spec) in sensors.iter()?.zip(specs.iter()) {
        let s = item?;
        star_gates.push(if spec.kind == 2 { star_gate(py, s, environment)? } else { None });
    }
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
                entry_adcs.getattr("sensors")?,
                pyo3::types::PyList::new(
                    py,
                    model.inertia.iter().map(|row| pyo3::types::PyList::new(py, row)),
                ),
            )?,
            None => estimate_state_from_py(
                py,
                e,
                specs.len(),
                sensors,
                runtime_py.getattr("inertia")?,
            )?,
        },
    };
    let mut r = Runtime::from_py(py, runtime_py)?;
    r.body_disturbances.seed = seed;
    let sun_needed = counts[2] + counts[3] + counts[4] > 0;
    if sun_needed && environment.getattr("ephemeris")?.is_none() {
        return Err(PyValueError::new_err(
            "Sun and star tracker sensors require an ephemeris",
        ));
    }
    if (sun_needed || force_ephemeris) && r.ephemeris.is_none() {
        let path: String = runtime_py.getattr("ephemeris_path")?.extract()?;
        r.ephemeris = Some(
            ephemeris_native::NativeEphemeris::from_path(std::path::Path::new(&path))
                .map_err(PyValueError::new_err)?,
        );
    }
    let need_aug_mag = estimate
        .as_ref()
        .and_then(|e| e.aug_meta())
        .is_some_and(|m| m.estimate_residual_dipole);
    if (counts[1] > 0 || need_aug_mag) && r.magnetic.is_none() {
        let mag_kind = runtime_py.getattr("magnetic_kind")?.extract::<i32>()?;
        if mag_kind == 1 {
            r.magnetic = Some(
                magnetic_native::NativeMagneticField::igrf14().map_err(PyValueError::new_err)?,
            );
        } else if mag_kind == 2 {
            r.magnetic = Some(
                magnetic_native::NativeMagneticField::chaos8(
                    runtime_py.getattr("magnetic_include_static")?.extract()?,
                )
                .map_err(PyValueError::new_err)?,
            );
        } else if mag_kind == 3 {
            r.magnetic = Some(
                magnetic_native::NativeMagneticField::wmm().map_err(PyValueError::new_err)?,
            );
        } else if counts[1] > 0 {
            return Err(PyValueError::new_err(
                "magnetometer requires a magnetic model",
            ));
        }
    }
    // Every plain filter the run may use (the subsystem's and each mode's)
    // needs its disturbance-torque models loaded now; the subsystem
    // estimator's own model starts the run.
    for e in run_estimators(estimator, adcs)? {
        if let Some(options) = plain_options(py, e)? {
            if options.propagation == Propagation::Dynamics {
                load_process_environment(&mut r, runtime_py, environment, &options)?;
            }
        }
    }
    let process = match estimator.filter(|e| !e.is_none()) {
        Some(e) => match subsystem_model.as_ref() {
            Some((model, entry_adcs)) => {
                process_model_for(py, e, &r, Some(*entry_adcs), Some(model))?
            }
            None => process_model_for(py, e, &r, adcs, None)?,
        },
        None => None,
    };
    let mut sampler =
        SimulationSampler::with_process(specs, counts, estimate, process, epoch, seed, nees);
    sampler.star_gates = star_gates;
    if let Some(model) = controller_model {
        sampler.check_model(&model, &r).map_err(PyValueError::new_err)?;
        sampler.controller_model = Some(model);
    }
    if let Some((model, _)) = subsystem_model {
        sampler.check_model(&model, &r).map_err(PyValueError::new_err)?;
        sampler.set_estimator_model(Some(model));
    }
    Ok((sampler, r))
}

/// Read the ADCS object's optional orbit estimator (any backend's OrbitGNSS
/// or OrbitEKF, by type name and attributes) into the sampler.
pub(super) fn attach_orbit_estimator(
    py: Python<'_>,
    sampler: &mut SimulationSampler,
    adcs: Option<&PyAny>,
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
        .iter()?
        .map(|v| v?.extract::<String>())
        .collect::<PyResult<_>>()?;
    let frame: String = e.getattr("measurement_noise_frame")?.extract()?;
    let estimator = match e.get_type().name()? {
        "OrbitGNSS" => adcs_subsystem::estimator::orbit_estimator::orbit_gnss::orbit_gnss(&frame, record),
        "OrbitEKF" => {
            let p = array::<36>(py, e, "covariance")?;
            let q = array::<36>(py, e, "process_noise")?;
            adcs_subsystem::estimator::orbit_estimator::orbit_ekf::orbit_ekf(
                array(py, e, "position")?,
                array(py, e, "velocity")?,
                std::array::from_fn(|i| std::array::from_fn(|j| p[6 * i + j])),
                std::array::from_fn(|i| std::array::from_fn(|j| q[6 * i + j])),
                e.getattr("gravity_degree")?.extract()?,
                &frame,
                record,
            )
        }
        other => return Err(PyValueError::new_err(format!("unsupported Rust orbit estimator {other}"))),
    }
    .map_err(PyValueError::new_err)?;
    sampler
        .set_orbit_estimator(estimator, use_estimated)
        .map_err(PyValueError::new_err)
}

pub(super) fn sampler_to_pydict(py: Python<'_>, sampler: &SimulationSampler) -> PyResult<PyObject> {
    let result = PyDict::new(py);
    let rows = sampler.recorded_rows;
    for k in 0..8 {
        let cols = sampler.counts[k];
        let clean = Array2::from_shape_vec((rows, cols), sampler.recorded_clean[k].clone())
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let reading = Array2::from_shape_vec((rows, cols), sampler.recorded_reading[k].clone())
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        result.set_item(format!("{}_clean", SENSOR_NAMES[k]), clean.into_pyarray(py))?;
        result.set_item(
            format!("{}_reading", SENSOR_NAMES[k]),
            reading.into_pyarray(py),
        )?;
    }
    if let Some(orbit) = sampler.orbit.as_ref() {
        let width = adcs_subsystem::estimator::orbit_estimator::base::ORBIT_RECORD_WIDTH;
        let values = Array2::from_shape_vec((rows, width), orbit.recorded.clone())
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        for (name, start, end) in [
            ("estimated_position", 0, 3),
            ("estimated_velocity", 3, 6),
            ("estimated_orbit_covariance", 6, 42),
        ] {
            result.set_item(
                name,
                values.slice(numpy::ndarray::s![.., start..end]).to_owned().into_pyarray(py),
            )?;
        }
    }
    let layout = &sampler.layout;
    if layout.width > 0 {
        let e = Array2::from_shape_vec((rows, layout.width), sampler.recorded_estimates.clone())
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
            sampler.recorded_expected_missing.clone(),
        )
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
        result.set_item("expected_reading_missing", expected.into_pyarray(py))?;
        if let Some(m) = layout.aug_meta.as_ref() {
            let mut aug_slices: Vec<(&str, usize, usize)> = Vec::new();
            aug_slices.push(("estimated_sensor_biases", 96, 96 + m.n_bias));
            if m.estimate_inertia {
                aug_slices.push(("estimated_inertia", 96 + m.idx_inertia, 96 + m.idx_inertia + 6));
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
const NAMES: [&str; 8] = [
    "gyroscope",
    "magnetometer",
    "autonomous_star_tracker",
    "coarse_sun_sensor",
    "fine_sun_sensor",
    "fine_earth_sensor",
    "gnss",
    "accelerometer",
];
const CLASSES: [&str; 8] = [
    "Gyroscope",
    "Magnetometer",
    "AutonomousStarTracker",
    "CoarseSunSensor",
    "FineSunSensor",
    "FineEarthSensor",
    "GNSS",
    "Accelerometer",
];
const WIDTH: [usize; 8] = [3, 3, 4, 1, 2, 2, 6, 3];
fn array<const N: usize>(py: Python<'_>, s: &PyAny, name: &str) -> PyResult<[f64; N]> {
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
fn optional_f64_vec(py: Python<'_>, s: &PyAny, name: &str) -> PyResult<Option<Vec<f64>>> {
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
#[pyfunction]
#[pyo3(signature=(times, states, epoch, interval, runtime, sensors, environment, seed=0, estimator=None, nees=false))]
pub fn sample_sensors(
    py: Python<'_>,
    times: numpy::PyReadonlyArray1<'_, f64>,
    states: numpy::PyReadonlyArray2<'_, f64>,
    epoch: f64,
    interval: f64,
    runtime: &PyAny,
    sensors: &PyAny,
    environment: &PyAny,
    seed: u64,
    estimator: Option<&PyAny>,
    nees: bool,
) -> PyResult<PyObject> {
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
        || states.iter().any(|x| x.len() < 13)
    {
        return Err(PyValueError::new_err(
            "invalid sensor trajectory or interval",
        ));
    }
    let mut counts = [0; 8];
    let mut config = Vec::new();
    let mut star_gates = Vec::new();
    for item in sensors.iter()? {
        let s = item?;
        let name = s.get_type().name()?;
        let kind = CLASSES
            .iter()
            .position(|x| *x == name)
            .ok_or_else(|| PyValueError::new_err(format!("unsupported sensor {name}")))?;
        config.push(sensor_spec(py, s, kind, counts[kind])?);
        star_gates.push(if kind == 2 { star_gate(py, s, environment)? } else { None });
        counts[kind] += WIDTH[kind];
    }
    enum EstimateState {
        Mekf(super::base::AttitudeEstimator),
        Ekf(super::attitude_ekf::AttitudeEKF),
        Ukf(super::attitude_sequential_ukf::AttitudeSequentialUKF),
        BatchedUkf(super::attitude_batched_ukf::AttitudeBatchedUKF),
        Srukf(super::attitude_sequential_srukf::AttitudeSequentialSRUKF),
        Quest(super::attitude_determination::AttitudeQUEST),
        Triad(super::base::AttitudeEstimator),
        AugmentedMekf(super::augmented_attitude_mekf::AugmentedRuntimeState),
        AugmentedUkf(super::augmented_attitude_ukf::AugmentedUkfRuntimeState),
        AugmentedSrukf(super::augmented_attitude_srukf::AugmentedSrukfRuntimeState),
    }
    let mut estimate = match estimator.filter(|e| !e.is_none()) {
        None => None,
        Some(e) => match e.get_type().name()? {
            "AttitudeQUEST" | "AttitudeTRIAD" => {
                let name = e.get_type().name()?;
                if name == "AttitudeQUEST" {
                    let weights = optional_f64_vec(py, e, "weights")?;
                    if let Some(ref w) = weights {
                        if w.len() != config.len() {
                            return Err(PyValueError::new_err(format!(
                                "AttitudeQUEST weights in a simulation need one weight per ADCS sensor ({}), got {}",
                                config.len(),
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
                    .with_fine_sensor_underweighting(e.getattr("fine_sensor_underweighting")?.extract()?)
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
                    .with_fine_sensor_underweighting(e.getattr("fine_sensor_underweighting")?.extract()?)
                    .with_fine_sensor_no_reading_update(
                        e.getattr("fine_sensor_no_reading_update")?.extract()?,
                    ),
                ))
            }
            "AugmentedAttitudeMEKF" => Some(EstimateState::AugmentedMekf(
                extract_augmented_runtime_state(py, e, sensors, runtime.getattr("inertia")?)?,
            )),
            "AugmentedAttitudeUKF" => {
                let base = extract_augmented_runtime_state(
                    py,
                    e,
                    sensors,
                    runtime.getattr("inertia")?,
                )?;
                Some(EstimateState::AugmentedUkf(
                    super::augmented_attitude_ukf::AugmentedUkfRuntimeState {
                        base,
                        alpha: e.getattr("alpha")?.extract()?,
                        beta: e.getattr("beta")?.extract()?,
                        kappa: e.getattr("kappa")?.extract()?,
                    },
                ))
            }
            "AugmentedAttitudeSRUKF" => {
                let base = extract_augmented_runtime_state(
                    py,
                    e,
                    sensors,
                    runtime.getattr("inertia")?,
                )?;
                Some(EstimateState::AugmentedSrukf(
                    super::augmented_attitude_srukf::AugmentedSrukfRuntimeState {
                        base,
                        alpha: e.getattr("alpha")?.extract()?,
                        beta: e.getattr("beta")?.extract()?,
                        kappa: e.getattr("kappa")?.extract()?,
                    },
                ))
            }
            _ => return Err(PyValueError::new_err("unsupported Rust estimator")),
        },
    };
    let is_ekf = matches!(estimate, Some(EstimateState::Ekf(_)));
    let mut estimator_config = super::attitude_mekf::SensorConfig::default();
    let mut total = 0;
    for s in &config {
        estimator_config.code.push(s.kind as i64);
        estimator_config.orientation.push(s.ori);
        estimator_config.misalignment.push(s.mis);
        estimator_config.bias.push(s.bias);
        estimator_config.noise_cholesky.push(s.chol);
        estimator_config.normal.push(s.normal);
        estimator_config.fov.push(s.fov);
        estimator_config
            .scalars
            .push([s.saturation, s.sensitivity, s.std]);
        estimator_config.reference.push([0.0; 3]);
        estimator_config.enabled.push(s.enabled);
        estimator_config.offsets.push(total);
        total += WIDTH[s.kind];
    }
    let (est_width, cov_range) = match &estimate {
        Some(EstimateState::Ekf(_)) => (109, (7, 56)),
        Some(EstimateState::AugmentedMekf(aug)) => {
            let n_aug = aug.aug_state.len();
            let cov_start = 96 + n_aug;
            let cov_end = cov_start + aug.n_total * aug.n_total;
            (cov_end, (cov_start, cov_end))
        }
        Some(EstimateState::AugmentedUkf(aug)) => {
            let n_aug = aug.base.aug_state.len();
            let cov_start = 96 + n_aug;
            let cov_end = cov_start + aug.base.n_total * aug.base.n_total;
            (cov_end, (cov_start, cov_end))
        }
        Some(EstimateState::AugmentedSrukf(aug)) => {
            let n_aug = aug.base.aug_state.len();
            let cov_start = 96 + n_aug;
            let cov_end = cov_start + aug.base.n_total * aug.base.n_total;
            (cov_end, (cov_start, cov_end))
        }
        Some(_) => (96, (7, 43)),
        None => (0, (7, 43)),
    };
    let mut estimates = estimate
        .as_ref()
        .map(|_| Array2::from_elem((times.len(), est_width), f64::NAN));
    let mut previous = 0.;
    let mut r = Runtime::from_py(py, runtime)?;
    let sun_needed = counts[2] + counts[3] + counts[4] > 0;
    if sun_needed {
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
    }
    if counts[1] > 0 && r.magnetic.is_none() {
        r.magnetic = Some(match runtime.getattr("magnetic_kind")?.extract::<i32>()? {
            1 => magnetic_native::NativeMagneticField::igrf14().map_err(PyValueError::new_err)?,
            2 => magnetic_native::NativeMagneticField::chaos8(
                runtime.getattr("magnetic_include_static")?.extract()?,
            )
            .map_err(PyValueError::new_err)?,
            3 => magnetic_native::NativeMagneticField::wmm().map_err(PyValueError::new_err)?,
            _ => {
                return Err(PyValueError::new_err(
                    "magnetometer requires a magnetic model",
                ))
            }
        });
    }
    let (output, estimates) = py
        .allow_threads(move || -> Result<_, String> {
            let mut output: Vec<_> = counts
                .iter()
                .map(|&n| {
                    (
                        Array2::from_elem((times.len(), n), f64::NAN),
                        Array2::from_elem((times.len(), n), f64::NAN),
                    )
                })
                .collect();
            let mut bias_time: Option<f64> = None;
            for (row, (&time, y)) in times.iter().zip(&states).enumerate() {
                let tick = (time / interval).round();
                if (time - tick * interval).abs() > super::GRID_RTOL * time.abs() {
                    continue;
                }
                // Truth bias models advance once per sample, as in
                // SimulationSampler and the C++ sampler.
                match bias_time {
                    None => bias_time = Some(time),
                    Some(previous) if time > previous => {
                        advance_biases(&mut config, seed, tick as u64, time - previous)?;
                        bias_time = Some(time);
                    }
                    Some(_) => {}
                }
                let jd = epoch + time / 86400.;
                let q = [y[0], y[1], y[2], y[3]];
                let w = super::vec3(&y[4..]);
                let pos = super::vec3(&y[7..]);
                let vel = super::vec3(&y[10..]);
                let earth = pos.map(|x| -x);
                let mut sun = [0.; 3];
                let mut sun_dir = [0.; 3];
                let mut visible = false;
                if sun_needed {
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
                    sun = super::sub3(sp, pos);
                    let sun_norm = (sun[0] * sun[0] + sun[1] * sun[1] + sun[2] * sun[2]).sqrt();
                    if sun_norm > 0. {
                        let inv = 1. / sun_norm;
                        sun_dir = [sun[0] * inv, sun[1] * inv, sun[2] * inv];
                    }
                    visible =
                        ephemeris_native::native_eclipse(pos, sp, r.radius, ephemeris_native::SUN_RADIUS_M).0 > 0.;
                }
                let moon = super::simulation_sampling::gate_moon(&star_gates, &r, jd, pos)?;
                let field = if counts[1] > 0 {
                    r.magnetic
                        .as_ref()
                        .unwrap()
                        .field_inertial_tesla(pos, jd)
                        .map_err(|e| e.to_string())?
                } else {
                    [0.; 3]
                };
                let specific = if counts[7] > 0 {
                    let d = super::derivative_vec(y, jd, &r)?;
                    let g = gravity_native::native_acceleration(pos, r.mu, r.radius, &r.zonals)
                        .map_err(|e| e.to_string())?;
                    super::sub3(super::vec3(&d[10..]), g)
                } else {
                    [0.; 3]
                };
                for (index, s) in config.iter().enumerate() {
                    if !s.enabled {
                        continue;
                    }
                    let kind = s.kind;
                    let ori = s.ori;
                    let mis = s.mis;
                    if kind == 3 && !visible {
                        continue;
                    }
                    if kind == 4 || kind == 5 {
                        if !k::fine_direction_available(
                            if kind == 4 { sun } else { earth },
                            q,
                            ori,
                            mis,
                            s.fov,
                            true,
                            kind == 5 || visible,
                        ) {
                            continue;
                        }
                    }
                    if kind == 2 && !s.tracker_available(earth, sun, q) {
                        continue;
                    }
                    if let Some(Some(gate)) = star_gates.get(index) {
                        if !gate.open(q, ori, mis, pos, moon) {
                            continue;
                        }
                    }
                    let draw =
                        philox_native::philox::standard_normals(seed, tick as u64, index as u32, 6);
                    let l = std::array::from_fn(|i| std::array::from_fn(|j| s.chol[i][j]));
                    let bias = scaled_bias(s, w, q, field, specific, sun_dir, sun, earth, pos, vel);
                    let b = [bias[0], bias[1], bias[2]];
                    let z = Some([draw[0], draw[1], draw[2]]);
                    for noisy in [false, true] {
                        let value: Vec<f64> = match kind {
                            0 => k::rate_measurement(
                                w,
                                ori,
                                mis,
                                b,
                                l,
                                s.saturation,
                                noisy,
                                noisy,
                                z,
                            )
                            .to_vec(),
                            1 | 7 => k::vector_measurement(
                                if kind == 1 { field } else { specific },
                                q,
                                ori,
                                mis,
                                b,
                                l,
                                s.saturation,
                                noisy,
                                noisy,
                                z,
                            )
                            .to_vec(),
                            2 => k::star_tracker_measurement(q, ori, mis, l, noisy, z).to_vec(),
                            3 => vec![k::scalar_sun_measurement_with_earthshine(
                                sun_dir,
                                q,
                                ori,
                                mis,
                                s.normal,
                                s.sensitivity,
                                bias[0],
                                s.std,
                                s.saturation,
                                noisy,
                                noisy,
                                Some(draw[0]),
                                earthshine(s, q, sun, pos),
                            )],
                            4 | 5 => k::fine_direction_measurement(
                                if kind == 4 { sun } else { earth },
                                q,
                                ori,
                                mis,
                                [bias[0], bias[1]],
                                [[s.chol[0][0], s.chol[0][1]], [s.chol[1][0], s.chol[1][1]]],
                                noisy,
                                noisy,
                                Some([draw[0], draw[1]]),
                            )
                            .to_vec(),
                            _ => (0..6)
                                .map(|i| {
                                    let base = if i < 3 { pos[i] } else { vel[i - 3] };
                                    if noisy {
                                        base + bias[i]
                                            + (0..6).map(|j| s.chol[i][j] * draw[j]).sum::<f64>()
                                    } else {
                                        base
                                    }
                                })
                                .collect(),
                        };
                        let dest = if noisy {
                            &mut output[kind].1
                        } else {
                            &mut output[kind].0
                        };
                        for (j, v) in value.into_iter().enumerate() {
                            dest[[row, s.offset + j]] = v;
                        }
                    }
                }
                if let Some(e) = estimate.as_mut() {
                    let mut readings = vec![f64::NAN; total];
                    for (i, s) in config.iter().enumerate() {
                        estimator_config.reference[i] = match s.kind {
                            1 => field,
                            3 | 4 => sun,
                            5 => earth,
                            _ => [0.0; 3],
                        };
                        for j in 0..WIDTH[s.kind] {
                            readings[estimator_config.offsets[i] + j] =
                                output[s.kind].1[[row, s.offset + j]];
                        }
                    }
                    let dt = time - previous;
                    previous = time;
                    match e {
                        EstimateState::Mekf(mekf) => {
                            let values = super::attitude_mekf::step_diagnostics(
                                mekf,
                                dt,
                                &readings,
                                &estimator_config,
                                y,
                                nees,
                            )
                            .map_err(str::to_owned)?;
                            for (j, v) in values.into_iter().enumerate() {
                                estimates.as_mut().unwrap()[[row, j]] = v;
                            }
                        }
                        EstimateState::Ekf(ekf) => {
                            let values = super::attitude_ekf::step_diagnostics(
                                ekf,
                                dt,
                                &readings,
                                &estimator_config,
                                y,
                                nees,
                            )
                            .map_err(str::to_owned)?;
                            for (j, v) in values.into_iter().enumerate() {
                                estimates.as_mut().unwrap()[[row, j]] = v;
                            }
                        }
                        EstimateState::Ukf(ukf) => {
                            let values = super::attitude_sequential_ukf::step_diagnostics_sun(
                                ukf,
                                dt,
                                &readings,
                                &estimator_config,
                                y,
                                nees,
                                visible,
                            )
                            .map_err(str::to_owned)?;
                            for (j, v) in values.into_iter().enumerate() {
                                estimates.as_mut().unwrap()[[row, j]] = v;
                            }
                        }
                        EstimateState::BatchedUkf(batched_ukf) => {
                            let values = super::attitude_batched_ukf::step_diagnostics(
                                batched_ukf,
                                dt,
                                &readings,
                                &estimator_config,
                                y,
                                nees,
                            )
                            .map_err(str::to_owned)?;
                            for (j, v) in values.into_iter().enumerate() {
                                estimates.as_mut().unwrap()[[row, j]] = v;
                            }
                        }
                        EstimateState::Srukf(srukf) => {
                            let values = super::attitude_sequential_srukf::step_diagnostics_sun(
                                srukf,
                                dt,
                                &readings,
                                &estimator_config,
                                y,
                                nees,
                                visible,
                            )
                            .map_err(str::to_owned)?;
                            for (j, v) in values.into_iter().enumerate() {
                                estimates.as_mut().unwrap()[[row, j]] = v;
                            }
                        }
                        EstimateState::Quest(est) => {
                            // One weight per sensor, validated above; none
                            // means 1.0 for every sensor.
                            let det_weights: &[f64] = est.weights.as_deref().unwrap_or(&[]);
                            super::attitude_determination::step_determination(
                                true,
                                &mut est.base.quaternion,
                                &mut est.base.rate,
                                &mut est.base.covariance,
                                &readings,
                                &estimator_config,
                                field,
                                sun,
                                earth,
                                det_weights,
                            );
                            let out = estimates.as_mut().unwrap();
                            for j in 0..4 {
                                out[[row, j]] = est.base.quaternion[j];
                            }
                            for j in 0..3 {
                                out[[row, 4 + j]] = est.base.rate[j];
                            }
                            for i in 0..6 {
                                for j in 0..6 {
                                    out[[row, 7 + 6 * i + j]] = est.base.covariance[i][j];
                                }
                            }
                        }
                        EstimateState::Triad(base) => {
                            super::attitude_determination::step_determination(
                                false,
                                &mut base.quaternion,
                                &mut base.rate,
                                &mut base.covariance,
                                &readings,
                                &estimator_config,
                                field,
                                sun,
                                earth,
                                &[],
                            );
                            let out = estimates.as_mut().unwrap();
                            for j in 0..4 {
                                out[[row, j]] = base.quaternion[j];
                            }
                            for j in 0..3 {
                                out[[row, 4 + j]] = base.rate[j];
                            }
                            for i in 0..6 {
                                for j in 0..6 {
                                    out[[row, 7 + 6 * i + j]] = base.covariance[i][j];
                                }
                            }
                        }
                        EstimateState::AugmentedMekf(aug) => {
                            let values = super::augmented_attitude_mekf::step_diagnostics(
                                aug,
                                dt,
                                &readings,
                                &estimator_config,
                                [0.0; 3],
                                [0.0; 3],
                                field,
                            )
                            .map_err(str::to_owned)?;
                            for (j, v) in values.into_iter().enumerate() {
                                estimates.as_mut().unwrap()[[row, j]] = v;
                            }
                        }
                        EstimateState::AugmentedUkf(aug) => {
                            let values = super::augmented_attitude_ukf::step_diagnostics(
                                aug,
                                dt,
                                &readings,
                                &estimator_config,
                                [0.0; 3],
                                [0.0; 3],
                                field,
                            )
                            .map_err(str::to_owned)?;
                            for (j, v) in values.into_iter().enumerate() {
                                estimates.as_mut().unwrap()[[row, j]] = v;
                            }
                        }
                        EstimateState::AugmentedSrukf(aug) => {
                            let values = super::augmented_attitude_srukf::step_diagnostics(
                                aug,
                                dt,
                                &readings,
                                &estimator_config,
                                [0.0; 3],
                                [0.0; 3],
                                field,
                            )
                            .map_err(str::to_owned)?;
                            for (j, v) in values.into_iter().enumerate() {
                                estimates.as_mut().unwrap()[[row, j]] = v;
                            }
                        }
                    }
                }
            }
            Ok((output, estimates))
        })
        .map_err(PyValueError::new_err)?;
    let result = PyDict::new(py);
    for (kind, (a, b)) in output.into_iter().enumerate() {
        result.set_item(format!("{}_clean", NAMES[kind]), a.into_pyarray(py))?;
        result.set_item(format!("{}_reading", NAMES[kind]), b.into_pyarray(py))?;
    }
    if let Some(e) = estimates {
        let slices: [(&str, usize, usize); 11] = if is_ekf {
            [
                ("estimated_attitude", 0, 4),
                ("estimated_rate", 4, 7),
                ("estimated_covariance", 7, 56),
                ("measurement_innovation", 56, 59),
                ("measurement_innovation_covariance", 59, 68),
                ("normalized_innovation_squared", 68, 69),
                ("normalized_estimation_error_squared", 69, 70),
                ("measurement_residual", 70, 73),
                ("kalman_gain", 73, 91),
                ("estimated_attitude_covariance", 91, 100),
                ("estimated_rate_covariance", 100, 109),
            ]
        } else {
            [
                ("estimated_attitude", 0, 4),
                ("estimated_rate", 4, 7),
                ("estimated_covariance", cov_range.0, cov_range.1),
                ("measurement_innovation", 43, 46),
                ("measurement_innovation_covariance", 46, 55),
                ("normalized_innovation_squared", 55, 56),
                ("normalized_estimation_error_squared", 56, 57),
                ("measurement_residual", 57, 60),
                ("kalman_gain", 60, 78),
                ("estimated_attitude_covariance", 78, 87),
                ("estimated_rate_covariance", 87, 96),
            ]
        };
        for (name, start, end) in slices {
            result.set_item(
                name,
                e.slice(numpy::ndarray::s![.., start..end])
                    .to_owned()
                    .into_pyarray(py),
            )?;
        }
    }
    Ok(result.into())
}
