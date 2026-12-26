use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::pyclass_init::PyClassInitializer;
use pyo3::IntoPyObjectExt;

use super::attitude_mekf_py::{parse_sensor_config, reference_rows, warn_skipped};
use super::augmented_attitude_mekf::AUGMENTED_DIAGNOSTIC_FIELDS;
use super::augmented_attitude_mekf_py::{
    dyn_square_matrix, dyn_vector, flat_matrix, matrix, out, parse_acc_psd, parse_bias_map,
    parse_inertia_vec6, parse_meta, parse_psd_spec, vector,
};
use super::augmented_attitude_srukf::{self, AugmentedAttitudeSRUKF};
use super::base::{AttitudeEstimator, DIAGNOSTIC_FIELDS};
use super::base_py::quaternion;
use super::base_py::PyAttitudeEstimator;
use super::handoff::AugmentedEstimateHandoff;
use super::handoff_py;

/// Square-root unscented Kalman filter with optional augmented states for sensor biases, inertia,
/// residual magnetic dipole and external torque.
///
/// Create the filter. quaternion is the scalar-first Hamilton quaternion (w, x, y, z) from GCRF to
/// body axes, rate the body angular velocity in body axes (rad/s) and covariance the N x N error
/// covariance: attitude error (rad^2), rate error ((rad/s)^2), then the enabled blocks in the order
/// sensor biases, inertia (Jxx, Jyy, Jzz, Jxy, Jxz, Jyz in kg m^2), residual dipole (A m^2, body
/// axes) and external torque (N m, body axes). acceleration_psd is the white angular-acceleration
/// spectral density in rad^2/s^3; each block has an estimate switch, an initial value and a
/// random-walk spectral density in its squared unit per second. alpha, beta and kappa are the
/// parameters of the scaled unscented transform; kappa None means 3 minus the size of the error
/// state. fine_sensor_underweighting adds the second-order covariance of the fine Sun/Earth angles,
/// from the attitude rows of the sigma points, to their noise. record names the diagnostic fields
/// to record. propagation, inertia, disturbance_torques
/// and control_noise set the process model as in AttitudeEstimator.
///
#[doc = super::base_py::saturation_help!()]
#[pyclass(name = "AugmentedAttitudeSRUKF", extends = PyAttitudeEstimator)]
pub struct PyAugmentedAttitudeSRUKF {
    pub(crate) inner: AugmentedAttitudeSRUKF,
}

#[pymethods]
impl PyAugmentedAttitudeSRUKF {
    /// Configured initial estimate as an `AttitudeEstimate`; `sensors` names
    /// the sensor bias blocks of augmented filters.
    #[pyo3(signature=(sensors=None))]
    fn export_estimate(
        slf: PyRef<'_, Self>,
        py: Python<'_>,
        sensors: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        let info = handoff_py::sensor_info(sensors)?;
        let refs: Vec<(&str, bool)> = info.iter().map(|(n, b)| (n.as_str(), *b)).collect();
        let estimate = AugmentedEstimateHandoff::export_estimate(&slf.inner, &refs)
            .map_err(PyValueError::new_err)?;
        handoff_py::estimate_to_py(py, estimate)
    }

    /// `(estimator, report)`: a copy with the same settings started from
    /// `estimate` (copied, kept and dropped blocks in the report).
    #[pyo3(signature=(estimate, sensors=None))]
    fn import_estimate(
        slf: PyRef<'_, Self>,
        py: Python<'_>,
        estimate: &Bound<'_, PyAny>,
        sensors: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        let estimate = handoff_py::estimate_from_py(py, estimate)?;
        let info = handoff_py::sensor_info(sensors)?;
        let refs: Vec<(&str, bool)> = info.iter().map(|(n, b)| (n.as_str(), *b)).collect();
        let (inner, report) =
            AugmentedEstimateHandoff::import_estimate(&slf.inner, &estimate, &refs)
                .map_err(PyValueError::new_err)?;
        let base = AttitudeEstimator::new(
            inner.base.quaternion,
            inner.base.rate,
            [[0.0; 6]; 6],
            inner.base.acceleration_psd,
            Vec::new(),
        )
        .map_err(PyValueError::new_err)?
        .with_options(slf.as_ref().inner.options.clone());
        let init = PyClassInitializer::from(PyAttitudeEstimator { inner: base })
            .add_subclass(Self { inner });
        handoff_py::handoff_result(py, Py::new(py, init)?.into_py_any(py)?, report)
    }

    #[new]
    #[pyo3(signature=(
        quaternion,
        rate,
        covariance,
        acceleration_psd,
        *,
        sensor_bias_psd=None,
        initial_sensor_bias=None,
        estimate_inertia=false,
        initial_inertia=None,
        inertia_psd=None,
        estimate_residual_dipole=false,
        initial_residual_dipole=None,
        residual_dipole_psd=None,
        estimate_external_torque=false,
        initial_external_torque=None,
        external_torque_psd=None,
        propagation="dynamics",
        inertia=None,
        disturbance_torques=None,
        control_noise=None,
        saturation_policy="discard",
        saturation_inflation=None,
        alpha=1.0,
        beta=2.0,
        kappa=None,
        fine_sensor_underweighting=true,
        record=None
    ))]
    fn new(
        py: Python<'_>,
        quaternion: &Bound<'_, PyAny>,
        rate: &Bound<'_, PyAny>,
        covariance: &Bound<'_, PyAny>,
        acceleration_psd: &Bound<'_, PyAny>,
        sensor_bias_psd: Option<&Bound<'_, PyAny>>,
        initial_sensor_bias: Option<&Bound<'_, PyAny>>,
        estimate_inertia: bool,
        initial_inertia: Option<&Bound<'_, PyAny>>,
        inertia_psd: Option<&Bound<'_, PyAny>>,
        estimate_residual_dipole: bool,
        initial_residual_dipole: Option<&Bound<'_, PyAny>>,
        residual_dipole_psd: Option<&Bound<'_, PyAny>>,
        estimate_external_torque: bool,
        initial_external_torque: Option<&Bound<'_, PyAny>>,
        external_torque_psd: Option<&Bound<'_, PyAny>>,
        propagation: &str,
        inertia: Option<&Bound<'_, PyAny>>,
        disturbance_torques: Option<&Bound<'_, PyAny>>,
        control_noise: Option<&Bound<'_, PyAny>>,
        saturation_policy: &str,
        saturation_inflation: Option<f64>,
        alpha: f64,
        beta: f64,
        kappa: Option<f64>,
        fine_sensor_underweighting: bool,
        record: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<(Self, PyAttitudeEstimator)> {
        let q = vector(py, quaternion, "quaternion")?;
        let w = vector(py, rate, "rate")?;
        let cov = dyn_square_matrix(py, covariance, "covariance")?;
        // kappa=None means 3 - n: sigma points at sqrt(3) standard deviations for every n.
        let kappa = kappa.unwrap_or(3.0 - cov.len() as f64);
        let acc_psd = parse_acc_psd(py, acceleration_psd)?;
        let sb_psd = parse_psd_spec(py, sensor_bias_psd)?;
        let init_sb = match initial_sensor_bias {
            Some(v) if !v.is_none() => Some(dyn_vector(py, v, "initial_sensor_bias")?),
            _ => None,
        };
        let init_j = match initial_inertia {
            Some(v) if !v.is_none() => Some(parse_inertia_vec6(py, v)?),
            _ => None,
        };
        let j_psd = parse_psd_spec(py, inertia_psd)?;
        let init_d = match initial_residual_dipole {
            Some(v) if !v.is_none() => Some(vector::<3>(py, v, "initial_residual_dipole")?),
            _ => None,
        };
        let d_psd = parse_psd_spec(py, residual_dipole_psd)?;
        let init_t = match initial_external_torque {
            Some(v) if !v.is_none() => Some(vector::<3>(py, v, "initial_external_torque")?),
            _ => None,
        };
        let t_psd = parse_psd_spec(py, external_torque_psd)?;
        let mut options = super::base_py::propagation_options(
            py,
            propagation,
            inertia,
            disturbance_torques,
            control_noise,
        )?;
        options.saturation =
            super::process_model::SaturationSettings::new(saturation_policy, saturation_inflation)
                .map_err(PyValueError::new_err)?;
        if options.propagation == super::process_model::Propagation::ConstantRate
            && (estimate_inertia || estimate_residual_dipole || estimate_external_torque)
        {
            return Err(PyValueError::new_err(
                "estimating inertia, dipole or external torque requires dynamics propagation",
            ));
        }
        let rec = match record {
            Some(v) if !v.is_none() => v.extract::<Vec<String>>()?,
            _ => Vec::new(),
        };

        let inner = AugmentedAttitudeSRUKF::new(
            q,
            w,
            cov,
            acc_psd,
            sb_psd,
            init_sb,
            estimate_inertia,
            init_j,
            j_psd,
            estimate_residual_dipole,
            init_d,
            d_psd,
            estimate_external_torque,
            init_t,
            t_psd,
            options.inertia,
            alpha,
            beta,
            kappa,
            rec,
        )
        .map_err(PyValueError::new_err)?
        .with_fine_sensor_underweighting(fine_sensor_underweighting);

        let base = AttitudeEstimator::new(q, w, [[0.0; 6]; 6], acc_psd, Vec::new())
            .map_err(PyValueError::new_err)?
            .with_options(options);
        Ok((Self { inner }, PyAttitudeEstimator { inner: base }))
    }

    #[getter]
    fn quaternion(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        out(py, self.inner.base.quaternion.to_vec())
    }
    #[setter]
    fn set_quaternion(&mut self, py: Python<'_>, value: &Bound<'_, PyAny>) -> PyResult<()> {
        self.inner.base.quaternion = vector(py, value, "quaternion")?;
        Ok(())
    }

    #[getter]
    fn rate(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        out(py, self.inner.base.rate.to_vec())
    }
    #[setter]
    fn set_rate(&mut self, py: Python<'_>, value: &Bound<'_, PyAny>) -> PyResult<()> {
        self.inner.base.rate = vector(py, value, "rate")?;
        Ok(())
    }

    #[getter]
    fn covariance(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        out(py, self.inner.base.covariance.clone())
    }
    #[setter]
    fn set_covariance(&mut self, py: Python<'_>, value: &Bound<'_, PyAny>) -> PyResult<()> {
        self.inner.base.covariance = dyn_square_matrix(py, value, "covariance")?;
        Ok(())
    }

    #[getter]
    fn acceleration_psd(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        out(py, self.inner.base.acceleration_psd.to_vec())
    }
    #[setter]
    fn set_acceleration_psd(&mut self, py: Python<'_>, value: &Bound<'_, PyAny>) -> PyResult<()> {
        self.inner.base.acceleration_psd = parse_acc_psd(py, value)?;
        Ok(())
    }

    #[getter]
    fn record(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        Ok(py
            .import("builtins")?
            .getattr("frozenset")?
            .call1((self.inner.base.record.clone(),))?
            .into())
    }
    #[setter]
    fn set_record(&mut self, value: &Bound<'_, PyAny>) -> PyResult<()> {
        let rec: Vec<String> = value.extract()?;
        if rec.iter().any(|name| {
            !DIAGNOSTIC_FIELDS.contains(&name.as_str())
                && !AUGMENTED_DIAGNOSTIC_FIELDS.contains(&name.as_str())
        }) {
            return Err(PyValueError::new_err("unknown estimator diagnostic field"));
        }
        self.inner.base.record = rec;
        Ok(())
    }

    #[getter]
    fn alpha(&self) -> f64 {
        self.inner.alpha
    }
    #[getter]
    fn beta(&self) -> f64 {
        self.inner.beta
    }
    #[getter]
    fn kappa(&self) -> f64 {
        self.inner.kappa
    }
    #[getter]
    fn ukf_params(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        out(py, self.inner.ukf_params().to_vec())
    }
    #[getter]
    fn fine_sensor_underweighting(&self) -> bool {
        self.inner.fine_sensor_underweighting
    }

    #[getter]
    fn estimate_inertia(&self) -> bool {
        self.inner.base.estimate_inertia
    }
    #[getter]
    fn initial_inertia(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        out(py, self.inner.base.initial_inertia.to_vec())
    }
    #[getter]
    fn inertia_psd(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        out(py, self.inner.base.inertia_psd.to_vec())
    }
    #[getter]
    fn estimate_residual_dipole(&self) -> bool {
        self.inner.base.estimate_residual_dipole
    }
    #[getter]
    fn initial_residual_dipole(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        out(py, self.inner.base.initial_residual_dipole.to_vec())
    }
    #[getter]
    fn residual_dipole_psd(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        out(py, self.inner.base.residual_dipole_psd.to_vec())
    }
    #[getter]
    fn estimate_external_torque(&self) -> bool {
        self.inner.base.estimate_external_torque
    }
    #[getter]
    fn initial_external_torque(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        out(py, self.inner.base.initial_external_torque.to_vec())
    }
    #[getter]
    fn external_torque_psd(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        out(py, self.inner.base.external_torque_psd.to_vec())
    }
    #[getter]
    fn inertia(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        match self.inner.base.inertia {
            Some(m) => out(py, m.to_vec()),
            None => Ok(py.None()),
        }
    }
    #[getter]
    fn sensor_bias_psd(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        super::augmented_attitude_mekf_py::psd_spec_to_py(py, &self.inner.base.sensor_bias_psd)
    }
    #[getter]
    fn initial_sensor_bias(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        match &self.inner.base.initial_sensor_bias {
            Some(v) => out(py, v.clone()),
            None => Ok(py.None()),
        }
    }

    /// Return (quaternion, rate, covariance, acceleration_psd) of the configured initial estimate,
    /// with the N x N covariance, for one simulation run.
    fn prepare(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let values = [
            out(py, self.inner.base.quaternion.to_vec())?,
            out(py, self.inner.base.rate.to_vec())?,
            out(py, self.inner.base.covariance.clone())?,
            out(py, self.inner.base.acceleration_psd.to_vec())?,
        ];
        Ok(pyo3::types::PyTuple::new(py, values)?.into_any().unbind())
    }

    /// Return (aug_state, aug_psd, aug_meta, sensor_bias_map, nominal_inertia) for the given sensor
    /// list. aug_state holds the initial augmented states and aug_psd their random-walk spectral
    /// densities, aug_meta the layout of the blocks and sensor_bias_map the first bias state and
    /// bias width of each sensor (-1 without bias states). nominal_inertia in kg m^2 is the inertia
    /// of the estimator if set, else satellite_inertia, else the identity.
    #[pyo3(signature=(sensors=None, satellite_inertia=None))]
    fn build_augmented_config(
        &self,
        py: Python<'_>,
        sensors: Option<&Bound<'_, PyAny>>,
        satellite_inertia: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        let mut sensor_info: Vec<(String, bool)> = Vec::new();
        if let Some(seq) = sensors.filter(|s| !s.is_none()) {
            for item in seq.try_iter()? {
                let s = item?;
                let cls_name = s.get_type().name()?.extract::<String>()?;
                let est_bias = if s.hasattr("estimate_bias")? {
                    s.getattr("estimate_bias")?
                        .extract::<bool>()
                        .unwrap_or(false)
                } else {
                    false
                };
                sensor_info.push((cls_name, est_bias));
            }
        }
        let sensor_refs: Vec<(&str, bool)> = sensor_info
            .iter()
            .map(|(name, eb)| (name.as_str(), *eb))
            .collect();
        let sat_j = match satellite_inertia {
            Some(v) if !v.is_none() => Some(matrix::<3, 3>(py, v, "satellite_inertia")?),
            _ => None,
        };
        let (aug_state, aug_psd, aug_meta, sensor_bias_map, nom_inertia) = self
            .inner
            .build_augmented_config(&sensor_refs, sat_j)
            .map_err(PyValueError::new_err)?;

        let sbm_rows: Vec<Vec<i64>> = sensor_bias_map
            .iter()
            .map(|r| vec![r[0] as i64, r[1] as i64])
            .collect();
        let meta_arr = py
            .import("numpy")?
            .call_method1("asarray", (aug_meta.as_i64_array().to_vec(), "int64"))?
            .into_py_any(py)?;
        let sbm_arr = if sbm_rows.is_empty() {
            py.import("numpy")?
                .call_method1("empty", ((0usize, 2usize), "int64"))?
                .into_py_any(py)?
        } else {
            py.import("numpy")?
                .call_method1("asarray", (sbm_rows, "int64"))?
                .into_py_any(py)?
        };
        let values = [
            out(py, aug_state)?,
            out(py, aug_psd)?,
            meta_arr,
            sbm_arr,
            out(py, nom_inertia.to_vec())?,
        ];
        Ok(pyo3::types::PyTuple::new(py, values)?.into_any().unbind())
    }
}

/// Propagate an augmented UKF state over dt seconds through its sigma points in square-root form
/// and return (q, w, aug_state, p) with the full covariance p. q is the scalar-first quaternion
/// from GCRF to body axes, w the body rate in body axes (rad/s), aug_state the augmented states
/// with random-walk spectral densities aug_psd and layout aug_meta, and p the covariance of the
/// attitude error, the rate error and aug_state. The rate follows the rigid-body equations with
/// nominal_inertia (kg m^2), applied_torque (N m, body axes), wheel_momentum (N m s, body axes) and
/// the inertial magnetic field mag_field_i (tesla) when inertia, residual dipole or external torque
/// is estimated; otherwise it is held constant. kappa None means 3 minus the size of the error
/// state.
#[pyfunction]
#[pyo3(signature=(q, w, aug_state, p, acceleration_psd, aug_psd, aug_meta, nominal_inertia, applied_torque, wheel_momentum, mag_field_i, dt, alpha=1.0, beta=2.0, kappa=None))]
fn predict_augmented_srukf(
    py: Python<'_>,
    q: &Bound<'_, PyAny>,
    w: &Bound<'_, PyAny>,
    aug_state: &Bound<'_, PyAny>,
    p: &Bound<'_, PyAny>,
    acceleration_psd: &Bound<'_, PyAny>,
    aug_psd: &Bound<'_, PyAny>,
    aug_meta: &Bound<'_, PyAny>,
    nominal_inertia: &Bound<'_, PyAny>,
    applied_torque: &Bound<'_, PyAny>,
    wheel_momentum: &Bound<'_, PyAny>,
    mag_field_i: &Bound<'_, PyAny>,
    dt: f64,
    alpha: f64,
    beta: f64,
    kappa: Option<f64>,
) -> PyResult<Py<PyAny>> {
    let q_v = quaternion(py, q)?;
    let w_v = vector::<3>(py, w, "w")?;
    let aug_v = dyn_vector(py, aug_state, "aug_state")?;
    let (p_flat, n_total) = flat_matrix(py, p, "p")?;
    let kappa = kappa.unwrap_or(3.0 - n_total as f64);
    let acc_v = parse_acc_psd(py, acceleration_psd)?;
    let apsd_v = dyn_vector(py, aug_psd, "aug_psd")?;
    let meta = parse_meta(py, aug_meta, aug_v.len(), n_total, apsd_v.len())?;
    let nom_j = matrix::<3, 3>(py, nominal_inertia, "nominal_inertia")?;
    let app_t = vector::<3>(py, applied_torque, "applied_torque")?;
    let wh_h = vector::<3>(py, wheel_momentum, "wheel_momentum")?;
    let mag_i = vector::<3>(py, mag_field_i, "mag_field_i")?;

    let (qn, wn, an, pn) = augmented_attitude_srukf::predict_augmented_srukf(
        q_v, w_v, &aug_v, &p_flat, n_total, acc_v, &apsd_v, &meta, nom_j, app_t, wh_h, mag_i, dt,
        alpha, beta, kappa,
    )
    .map_err(PyValueError::new_err)?;

    let p_rows: Vec<Vec<f64>> = pn.chunks(n_total).map(|c| c.to_vec()).collect();
    let tuple = [
        out(py, qn.to_vec())?,
        out(py, wn.to_vec())?,
        out(py, an)?,
        out(py, p_rows)?,
    ];
    Ok(pyo3::types::PyTuple::new(py, tuple)?.into_any().unbind())
}

/// Predict an augmented UKF state over dt seconds as predict_augmented_srukf, then apply each valid
/// reading in sensor order in square-root form, and return (q, w, aug_state, p). sensor_bias_map
/// gives the first bias state and bias width of each sensor, readings is the flat reading vector,
/// sensor_config the sensor configuration arrays of the Python backend and references an array of
/// shape (3, 3) whose rows are the inertial magnetic field (tesla), the vector to the Sun and the
/// vector to the Earth centre. A fourth row, as attitude_references of the Python backend returns,
/// is accepted and not read. kappa None means 3 minus the size of the error state.
/// fine_sensor_underweighting is the estimator option of that name.
#[pyfunction]
#[pyo3(signature=(q, w, aug_state, p, acceleration_psd, aug_psd, aug_meta, sensor_bias_map, nominal_inertia, applied_torque, wheel_momentum, dt, readings, sensor_config, references=None, alpha=1.0, beta=2.0, kappa=None, fine_sensor_underweighting=true))]
fn step_augmented_srukf(
    py: Python<'_>,
    q: &Bound<'_, PyAny>,
    w: &Bound<'_, PyAny>,
    aug_state: &Bound<'_, PyAny>,
    p: &Bound<'_, PyAny>,
    acceleration_psd: &Bound<'_, PyAny>,
    aug_psd: &Bound<'_, PyAny>,
    aug_meta: &Bound<'_, PyAny>,
    sensor_bias_map: &Bound<'_, PyAny>,
    nominal_inertia: &Bound<'_, PyAny>,
    applied_torque: &Bound<'_, PyAny>,
    wheel_momentum: &Bound<'_, PyAny>,
    dt: f64,
    readings: &Bound<'_, PyAny>,
    sensor_config: &Bound<'_, PyAny>,
    references: Option<&Bound<'_, PyAny>>,
    alpha: f64,
    beta: f64,
    kappa: Option<f64>,
    fine_sensor_underweighting: bool,
) -> PyResult<Py<PyAny>> {
    let q_v = quaternion(py, q)?;
    let w_v = vector::<3>(py, w, "w")?;
    let aug_v = dyn_vector(py, aug_state, "aug_state")?;
    let (p_flat, n_total) = flat_matrix(py, p, "p")?;
    let kappa = kappa.unwrap_or(3.0 - n_total as f64);
    let acc_v = parse_acc_psd(py, acceleration_psd)?;
    let apsd_v = dyn_vector(py, aug_psd, "aug_psd")?;
    let meta = parse_meta(py, aug_meta, aug_v.len(), n_total, apsd_v.len())?;
    let nom_j = matrix::<3, 3>(py, nominal_inertia, "nominal_inertia")?;
    let app_t = vector::<3>(py, applied_torque, "applied_torque")?;
    let wh_h = vector::<3>(py, wheel_momentum, "wheel_momentum")?;
    let reading: Vec<f64> = py
        .import("numpy")?
        .call_method1("asarray", (readings, "float64"))?
        .call_method0("ravel")?
        .extract()?;
    let cfg = parse_sensor_config(py, sensor_config, references)?;
    let sbm = parse_bias_map(py, sensor_bias_map, &cfg.code, meta.n_bias)?;
    // Row 0 of `references` is the inertial magnetic field, as in the Python kernel.
    let mag_i = match references {
        Some(refs) if !refs.is_none() => reference_rows(py, refs)?[0],
        _ => [f64::NAN; 3],
    };

    let (qn, wn, an, pn) = augmented_attitude_srukf::step_augmented_srukf_with_underweighting(
        q_v,
        w_v,
        &aug_v,
        &p_flat,
        n_total,
        acc_v,
        &apsd_v,
        &meta,
        &sbm,
        nom_j,
        app_t,
        wh_h,
        mag_i,
        dt,
        &reading,
        &cfg,
        alpha,
        beta,
        kappa,
        fine_sensor_underweighting,
    )
    .map_err(PyValueError::new_err)?;
    warn_skipped(py, &cfg)?;

    let p_rows: Vec<Vec<f64>> = pn.chunks(n_total).map(|c| c.to_vec()).collect();
    let tuple = [
        out(py, qn.to_vec())?,
        out(py, wn.to_vec())?,
        out(py, an)?,
        out(py, p_rows)?,
    ];
    Ok(pyo3::types::PyTuple::new(py, tuple)?.into_any().unbind())
}

pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyAugmentedAttitudeSRUKF>()?;
    module.add_function(wrap_pyfunction!(predict_augmented_srukf, module)?)?;
    module.add_function(wrap_pyfunction!(step_augmented_srukf, module)?)?;
    Ok(())
}
