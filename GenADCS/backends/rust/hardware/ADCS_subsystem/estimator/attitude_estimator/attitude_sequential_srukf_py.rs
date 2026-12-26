use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::pyclass_init::PyClassInitializer;
use pyo3::IntoPyObjectExt;

use super::attitude_mekf_py::{parse_sensor_config, warn_skipped};
use super::attitude_sequential_srukf::{self, AttitudeSequentialSRUKF};
use super::base::{AttitudeEstimator, Mat3, Mat6};
use super::base_py::quaternion;
use super::base_py::PyAttitudeEstimator;
use super::handoff::EstimateHandoff;
use super::handoff_py;

fn vector<const N: usize>(
    py: Python<'_>,
    value: &Bound<'_, PyAny>,
    label: &str,
) -> PyResult<[f64; N]> {
    let arr = py
        .import("numpy")?
        .call_method1("asarray", (value, "float64"))?;
    let shape: Vec<usize> = arr.getattr("shape")?.extract()?;
    if shape != [N] {
        return Err(PyValueError::new_err(format!(
            "{label} must have shape ({N},)"
        )));
    }
    arr.call_method0("tolist")?
        .extract::<Vec<f64>>()?
        .try_into()
        .map_err(|_| PyValueError::new_err(format!("{label} must have shape ({N},)")))
}

fn matrix<const R: usize, const C: usize>(
    py: Python<'_>,
    value: &Bound<'_, PyAny>,
    label: &str,
) -> PyResult<[[f64; C]; R]> {
    let arr = py
        .import("numpy")?
        .call_method1("asarray", (value, "float64"))?;
    let shape: Vec<usize> = arr.getattr("shape")?.extract()?;
    if shape != [R, C] {
        return Err(PyValueError::new_err(format!(
            "{label} must have shape ({R}, {C})"
        )));
    }
    let rows: Vec<Vec<f64>> = arr.call_method0("tolist")?.extract()?;
    Ok(std::array::from_fn(|i| std::array::from_fn(|j| rows[i][j])))
}

fn out<'py>(py: Python<'py>, value: impl IntoPyObject<'py, Target = PyAny>) -> PyResult<Py<PyAny>> {
    Ok(py
        .import("numpy")?
        .call_method1("asarray", (value,))?
        .into())
}

fn tuple3(py: Python<'_>, q: [f64; 4], w: [f64; 3], p: Mat6) -> PyResult<Py<PyAny>> {
    let a = out(py, q.to_vec())?;
    let b = out(py, w.to_vec())?;
    let c = out(py, p.to_vec())?;
    Ok(pyo3::types::PyTuple::new(py, [a, b, c])?
        .into_any()
        .unbind())
}

fn parse_psd(py: Python<'_>, acceleration_psd: &Bound<'_, PyAny>) -> PyResult<Mat3> {
    let arr = py
        .import("numpy")?
        .call_method1("asarray", (acceleration_psd, "float64"))?;
    if arr.getattr("ndim")?.extract::<usize>()? == 0 {
        let x: f64 = arr.extract()?;
        Ok([[x, 0.0, 0.0], [0.0, x, 0.0], [0.0, 0.0, x]])
    } else {
        matrix::<3, 3>(py, acceleration_psd, "acceleration_psd")
    }
}

/// Multiplicative square-root unscented Kalman filter for attitude and body rate that applies one
/// sensor at a time.
///
/// Create the filter. quaternion is the scalar-first Hamilton quaternion (w, x, y, z) from GCRF to
/// body axes, rate the body angular velocity in body axes (rad/s), covariance the 6 x 6 covariance
/// of the body-frame attitude error (rad^2) and the rate error ((rad/s)^2), and acceleration_psd
/// the white angular-acceleration spectral density in rad^2/s^3 (a scalar or a 3 x 3 matrix).
/// alpha, beta and kappa are the parameters of the scaled unscented transform.
/// fine_sensor_underweighting adds the second-order covariance to the noise of fine Sun and fine
/// Earth updates, and fine_sensor_no_reading_update uses a missing fine Sun or fine Earth reading
/// as a non-detection update. record names the diagnostic fields to record. propagation, inertia,
/// disturbance_torques and control_noise set the process model as in AttitudeEstimator.
///
#[doc = super::base_py::saturation_help!()]
#[pyclass(name = "AttitudeSequentialSRUKF", extends = PyAttitudeEstimator)]
pub struct PyAttitudeSequentialSRUKF {
    pub(crate) inner: AttitudeSequentialSRUKF,
}

#[pymethods]
impl PyAttitudeSequentialSRUKF {
    /// Configured initial estimate as an `AttitudeEstimate`; `sensors` names
    /// the sensor bias blocks of augmented filters.
    #[pyo3(signature=(sensors=None))]
    fn export_estimate(
        slf: PyRef<'_, Self>,
        py: Python<'_>,
        sensors: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        let _ = sensors;
        let mut inner = slf.inner.clone();
        inner.base = slf.as_ref().inner.clone();
        handoff_py::estimate_to_py(py, inner.export_estimate())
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
        let _ = sensors;
        let mut inner = slf.inner.clone();
        inner.base = slf.as_ref().inner.clone();
        let report = inner
            .import_estimate(&estimate)
            .map_err(PyValueError::new_err)?;
        let init = PyClassInitializer::from(PyAttitudeEstimator {
            inner: inner.base.clone(),
        })
        .add_subclass(Self { inner });
        handoff_py::handoff_result(py, Py::new(py, init)?.into_py_any(py)?, report)
    }

    #[classattr]
    const COVARIANCE_SIZE: usize = AttitudeSequentialSRUKF::COVARIANCE_SIZE;

    #[new]
    #[pyo3(signature=(quaternion, rate, covariance, acceleration_psd, alpha=1.0, beta=2.0, kappa=0.0, fine_sensor_underweighting=true, fine_sensor_no_reading_update=false, record=None, propagation="dynamics", inertia=None, disturbance_torques=None, control_noise=None, saturation_policy="discard", saturation_inflation=None))]
    fn new(
        py: Python<'_>,
        quaternion: &Bound<'_, PyAny>,
        rate: &Bound<'_, PyAny>,
        covariance: &Bound<'_, PyAny>,
        acceleration_psd: &Bound<'_, PyAny>,
        alpha: f64,
        beta: f64,
        kappa: f64,
        fine_sensor_underweighting: bool,
        fine_sensor_no_reading_update: bool,
        record: Option<&Bound<'_, PyAny>>,
        propagation: &str,
        inertia: Option<&Bound<'_, PyAny>>,
        disturbance_torques: Option<&Bound<'_, PyAny>>,
        control_noise: Option<&Bound<'_, PyAny>>,
        saturation_policy: &str,
        saturation_inflation: Option<f64>,
    ) -> PyResult<(Self, PyAttitudeEstimator)> {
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
        let q = vector(py, quaternion, "quaternion")?;
        let w = vector(py, rate, "rate")?;
        let p = matrix::<6, 6>(py, covariance, "covariance")?;
        let a = parse_psd(py, acceleration_psd)?;
        let record = match record {
            Some(value) => value.extract::<Vec<String>>()?,
            None => Vec::new(),
        };
        let base = AttitudeEstimator::new(q, w, p, a, record)
            .map_err(PyValueError::new_err)?
            .with_options(options);
        let inner = AttitudeSequentialSRUKF::new(base.clone(), alpha, beta, kappa)
            .map(|filter| {
                filter
                    .with_fine_sensor_underweighting(fine_sensor_underweighting)
                    .with_fine_sensor_no_reading_update(fine_sensor_no_reading_update)
            })
            .map_err(PyValueError::new_err)?;
        Ok((Self { inner }, PyAttitudeEstimator { inner: base }))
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
    fn fine_sensor_underweighting(&self) -> bool {
        self.inner.fine_sensor_underweighting
    }

    #[getter]
    fn fine_sensor_no_reading_update(&self) -> bool {
        self.inner.fine_sensor_no_reading_update
    }

    #[getter]
    fn ukf_params(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        out(py, self.inner.ukf_params().to_vec())
    }
}

/// Propagate a UKF state over dt seconds through its sigma points in square-root form at constant
/// body rate and return (q, w, p) with the full covariance p. q is the scalar-first quaternion from
/// GCRF to body axes, w the body rate in body axes (rad/s), p the 6 x 6 covariance of the
/// body-frame attitude error (rad^2) and the rate error, and acceleration_psd the 3 x 3 white
/// angular-acceleration spectral density in rad^2/s^3. alpha, beta and kappa are the parameters of
/// the scaled unscented transform.
#[pyfunction]
#[pyo3(signature=(q, w, p, acceleration_psd, dt, alpha=1.0, beta=2.0, kappa=0.0))]
fn srukf_predict(
    py: Python<'_>,
    q: &Bound<'_, PyAny>,
    w: &Bound<'_, PyAny>,
    p: &Bound<'_, PyAny>,
    acceleration_psd: &Bound<'_, PyAny>,
    dt: f64,
    alpha: f64,
    beta: f64,
    kappa: f64,
) -> PyResult<Py<PyAny>> {
    let state = attitude_sequential_srukf::predict(
        quaternion(py, q)?,
        vector(py, w, "rate")?,
        matrix::<6, 6>(py, p, "covariance")?,
        parse_psd(py, acceleration_psd)?,
        dt,
        alpha,
        beta,
        kappa,
    )
    .map_err(PyValueError::new_err)?;
    tuple3(py, state.0, state.1, state.2)
}

/// One filter step. With `no_reading_update` a silent fine Sun or fine Earth
/// sensor is used as "target outside the field of view"; `sun_lit` defaults
/// to false, which turns off the update of the fine Sun sensor only.
#[pyfunction]
#[pyo3(signature=(q, w, p, acceleration_psd, dt, readings, sensor_config, references=None, alpha=1.0, beta=2.0, kappa=0.0, fine_sensor_underweighting=true, no_reading_update=false, sun_lit=false))]
fn srukf_step(
    py: Python<'_>,
    q: &Bound<'_, PyAny>,
    w: &Bound<'_, PyAny>,
    p: &Bound<'_, PyAny>,
    acceleration_psd: &Bound<'_, PyAny>,
    dt: f64,
    readings: &Bound<'_, PyAny>,
    sensor_config: &Bound<'_, PyAny>,
    references: Option<&Bound<'_, PyAny>>,
    alpha: f64,
    beta: f64,
    kappa: f64,
    fine_sensor_underweighting: bool,
    no_reading_update: bool,
    sun_lit: bool,
) -> PyResult<Py<PyAny>> {
    let reading: Vec<f64> = py
        .import("numpy")?
        .call_method1("asarray", (readings, "float64"))?
        .call_method0("ravel")?
        .extract()?;
    let config = parse_sensor_config(py, sensor_config, references)?;
    let state = attitude_sequential_srukf::step_with_switches(
        quaternion(py, q)?,
        vector(py, w, "rate")?,
        matrix::<6, 6>(py, p, "covariance")?,
        parse_psd(py, acceleration_psd)?,
        dt,
        &reading,
        &config,
        alpha,
        beta,
        kappa,
        fine_sensor_underweighting,
        no_reading_update,
        sun_lit,
    )
    .map_err(PyValueError::new_err)?;
    warn_skipped(py, &config)?;
    tuple3(py, state.0, state.1, state.2)
}

pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyAttitudeSequentialSRUKF>()?;
    module.add_function(wrap_pyfunction!(srukf_predict, module)?)?;
    module.add_function(wrap_pyfunction!(srukf_step, module)?)?;
    Ok(())
}
