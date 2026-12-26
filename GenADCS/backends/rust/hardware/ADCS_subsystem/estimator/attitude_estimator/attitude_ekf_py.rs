use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::pyclass_init::PyClassInitializer;
use pyo3::IntoPyObjectExt;

use super::attitude_ekf::{self, AttitudeEKF, Mat7};
use super::attitude_mekf_py::{parse_sensor_config, warn_skipped};
use super::base::{AttitudeEstimator, Mat3};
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

fn tuple3(py: Python<'_>, q: [f64; 4], w: [f64; 3], p: Mat7) -> PyResult<Py<PyAny>> {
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

/// Extended Kalman filter on the full state of quaternion (scalar first) and body rate, with a 7 x
/// 7 covariance.
///
/// Create the filter. quaternion is the scalar-first Hamilton quaternion (w, x, y, z) from GCRF to
/// body axes, rate the body angular velocity in body axes (rad/s), covariance the 7 x 7 covariance
/// of the quaternion components and the rate, and acceleration_psd the white angular-acceleration
/// spectral density in rad^2/s^3 (a scalar or a 3 x 3 matrix). record names the diagnostic fields
/// to record. propagation, inertia, disturbance_torques and control_noise set the process model as
/// in AttitudeEstimator.
///
#[doc = super::base_py::saturation_help!()]
#[pyclass(name = "AttitudeEKF", extends = PyAttitudeEstimator)]
pub struct PyAttitudeEKF {
    pub(crate) inner: AttitudeEKF,
}

#[pymethods]
impl PyAttitudeEKF {
    /// Configured initial estimate as an `AttitudeEstimate`; `sensors` names
    /// the sensor bias blocks of augmented filters.
    #[pyo3(signature=(sensors=None))]
    fn export_estimate(
        slf: PyRef<'_, Self>,
        py: Python<'_>,
        sensors: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        let _ = sensors;
        handoff_py::estimate_to_py(py, slf.inner.export_estimate())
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
        let report = inner
            .import_estimate(&estimate)
            .map_err(PyValueError::new_err)?;
        let base = AttitudeEstimator::new(
            inner.quaternion,
            inner.rate,
            [[0.0; 6]; 6],
            inner.acceleration_psd,
            inner.record.clone(),
        )
        .map_err(PyValueError::new_err)?
        // The copy keeps the propagation options of the source.
        .with_options(inner.options.clone());
        let init = PyClassInitializer::from(PyAttitudeEstimator { inner: base })
            .add_subclass(Self { inner });
        handoff_py::handoff_result(py, Py::new(py, init)?.into_py_any(py)?, report)
    }

    #[new]
    #[pyo3(signature=(quaternion, rate, covariance, acceleration_psd, record=None, propagation="dynamics", inertia=None, disturbance_torques=None, control_noise=None, saturation_policy="discard", saturation_inflation=None))]
    fn new(
        py: Python<'_>,
        quaternion: &Bound<'_, PyAny>,
        rate: &Bound<'_, PyAny>,
        covariance: &Bound<'_, PyAny>,
        acceleration_psd: &Bound<'_, PyAny>,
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
        let p = matrix::<7, 7>(py, covariance, "covariance")?;
        let a = parse_psd(py, acceleration_psd)?;
        let record = match record {
            Some(value) => value.extract::<Vec<String>>()?,
            None => Vec::new(),
        };
        let inner = AttitudeEKF::new(q, w, p, a, record.clone())
            .map_err(PyValueError::new_err)?
            .with_options(options.clone());
        let base = AttitudeEstimator::new(q, w, [[0.0; 6]; 6], a, record)
            .map_err(PyValueError::new_err)?
            .with_options(options);
        Ok((Self { inner }, PyAttitudeEstimator { inner: base }))
    }

    #[getter]
    fn quaternion(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        out(py, self.inner.quaternion.to_vec())
    }
    #[setter]
    fn set_quaternion(&mut self, py: Python<'_>, value: &Bound<'_, PyAny>) -> PyResult<()> {
        self.inner.quaternion = vector(py, value, "quaternion")?;
        Ok(())
    }
    #[getter]
    fn rate(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        out(py, self.inner.rate.to_vec())
    }
    #[setter]
    fn set_rate(&mut self, py: Python<'_>, value: &Bound<'_, PyAny>) -> PyResult<()> {
        self.inner.rate = vector(py, value, "rate")?;
        Ok(())
    }
    #[getter]
    fn covariance(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        out(py, self.inner.covariance.to_vec())
    }
    #[setter]
    fn set_covariance(&mut self, py: Python<'_>, value: &Bound<'_, PyAny>) -> PyResult<()> {
        self.inner.covariance = matrix::<7, 7>(py, value, "covariance")?;
        Ok(())
    }
    #[getter]
    fn acceleration_psd(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        out(py, self.inner.acceleration_psd.to_vec())
    }
    #[setter]
    fn set_acceleration_psd(&mut self, py: Python<'_>, value: &Bound<'_, PyAny>) -> PyResult<()> {
        self.inner.acceleration_psd = parse_psd(py, value)?;
        Ok(())
    }
    #[getter]
    fn record(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        Ok(py
            .import("builtins")?
            .getattr("frozenset")?
            .call1((self.inner.record.clone(),))?
            .into())
    }
    #[setter]
    fn set_record(&mut self, value: &Bound<'_, PyAny>) -> PyResult<()> {
        self.inner.record = value.extract::<Vec<String>>()?;
        Ok(())
    }
    /// Return (quaternion, rate, covariance, acceleration_psd) of the configured initial estimate,
    /// with the 7 x 7 covariance, as independent arrays for one simulation run.
    fn prepare(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let (q, w, p, a) = self.inner.prepare();
        let values = [
            out(py, q.to_vec())?,
            out(py, w.to_vec())?,
            out(py, p.to_vec())?,
            out(py, a.to_vec())?,
        ];
        Ok(pyo3::types::PyTuple::new(py, values)?.into_any().unbind())
    }
}

/// Mean and exact 7 x 7 transition of the constant-rate EKF prediction over dt seconds: the
/// propagated scalar-first quaternion (GCRF to body) and the derivative of the propagated
/// (quaternion, rate) with respect to the prior ones, for body rate `rate` in rad/s.
#[pyfunction]
fn ekf_constant_rate_transition(
    py: Python<'_>,
    quaternion: &Bound<'_, PyAny>,
    rate: &Bound<'_, PyAny>,
    dt: f64,
) -> PyResult<Py<PyAny>> {
    let (q, f) = attitude_ekf::constant_rate_transition(
        vector(py, quaternion, "quaternion")?,
        vector(py, rate, "rate")?,
        dt,
    );
    let values = [out(py, q.to_vec())?, out(py, f.to_vec())?];
    Ok(pyo3::types::PyTuple::new(py, values)?.into_any().unbind())
}

/// Propagate an EKF state over dt seconds at constant body rate and return (q, w, p). q is the
/// scalar-first quaternion from GCRF to body axes, w the body rate in body axes (rad/s), p the 7 x
/// 7 covariance of the quaternion components and the rate, and acceleration_psd the 3 x 3 white
/// angular-acceleration spectral density in rad^2/s^3.
#[pyfunction]
fn ekf_predict(
    py: Python<'_>,
    q: &Bound<'_, PyAny>,
    w: &Bound<'_, PyAny>,
    p: &Bound<'_, PyAny>,
    acceleration_psd: &Bound<'_, PyAny>,
    dt: f64,
) -> PyResult<Py<PyAny>> {
    let state = attitude_ekf::predict(
        quaternion(py, q)?,
        vector(py, w, "rate")?,
        matrix::<7, 7>(py, p, "covariance")?,
        parse_psd(py, acceleration_psd)?,
        dt,
    )
    .map_err(PyValueError::new_err)?;
    tuple3(py, state.0, state.1, state.2)
}

/// Apply one Kalman correction to an EKF state and return (q, w, p). residual is the 3-vector
/// measurement residual, h its 3 x 7 Jacobian with respect to the quaternion and the rate and
/// covariance the 3 x 3 measurement noise covariance. The update uses the Joseph form and
/// normalizes the quaternion.
#[pyfunction]
fn ekf_correct(
    py: Python<'_>,
    q: &Bound<'_, PyAny>,
    w: &Bound<'_, PyAny>,
    p: &Bound<'_, PyAny>,
    residual: &Bound<'_, PyAny>,
    h: &Bound<'_, PyAny>,
    covariance: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    let state = attitude_ekf::correct(
        quaternion(py, q)?,
        vector(py, w, "rate")?,
        matrix::<7, 7>(py, p, "covariance")?,
        vector(py, residual, "residual")?,
        matrix::<3, 7>(py, h, "measurement matrix")?,
        matrix::<3, 3>(py, covariance, "measurement covariance")?,
    )
    .map_err(PyValueError::new_err)?;
    tuple3(py, state.0, state.1, state.2)
}

/// Correct an EKF state with a gyroscope reading and return (q, w, p). measured_rate is the rate in
/// sensor axes (rad/s), mounting the 3 x 3 rotation matrix from body to sensor axes and covariance
/// the 3 x 3 rate noise covariance in sensor axes.
#[pyfunction]
fn ekf_correct_gyro(
    py: Python<'_>,
    q: &Bound<'_, PyAny>,
    w: &Bound<'_, PyAny>,
    p: &Bound<'_, PyAny>,
    measured_rate: &Bound<'_, PyAny>,
    mounting: &Bound<'_, PyAny>,
    covariance: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    let state = attitude_ekf::correct_gyro(
        quaternion(py, q)?,
        vector(py, w, "rate")?,
        matrix::<7, 7>(py, p, "covariance")?,
        vector(py, measured_rate, "measured_rate")?,
        matrix::<3, 3>(py, mounting, "mounting")?,
        matrix::<3, 3>(py, covariance, "measurement covariance")?,
    )
    .map_err(PyValueError::new_err)?;
    tuple3(py, state.0, state.1, state.2)
}

/// Correct an EKF state with a star tracker reading and return (q, w, p). measured_quaternion is
/// the scalar-first quaternion from GCRF to sensor axes, mounting_quaternion the scalar-first
/// quaternion from body to sensor axes and covariance the 3 x 3 rotation-vector noise covariance in
/// sensor axes (rad^2).
#[pyfunction]
fn ekf_correct_star_tracker(
    py: Python<'_>,
    q: &Bound<'_, PyAny>,
    w: &Bound<'_, PyAny>,
    p: &Bound<'_, PyAny>,
    measured_quaternion: &Bound<'_, PyAny>,
    mounting_quaternion: &Bound<'_, PyAny>,
    covariance: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    let state = attitude_ekf::correct_star_tracker(
        quaternion(py, q)?,
        vector(py, w, "rate")?,
        matrix::<7, 7>(py, p, "covariance")?,
        vector(py, measured_quaternion, "measured quaternion")?,
        vector(py, mounting_quaternion, "mounting quaternion")?,
        matrix::<3, 3>(py, covariance, "measurement covariance")?,
    )
    .map_err(PyValueError::new_err)?;
    tuple3(py, state.0, state.1, state.2)
}

/// Predict an EKF state over dt seconds at constant body rate, then apply each valid reading in
/// sensor order, and return (q, w, p). readings is the flat reading vector, sensor_config the
/// sensor configuration arrays of the Python backend and references an array of shape (3, 3) whose
/// rows are the inertial magnetic field (tesla), the vector to the Sun and the vector to the Earth
/// centre. A fourth row, as attitude_references of the Python backend returns, is accepted and not
/// read. A non-finite reading is skipped; a finite reading that cannot be used raises a warning.
#[pyfunction]
#[pyo3(signature=(q, w, p, acceleration_psd, dt, readings, sensor_config, references=None))]
fn ekf_step(
    py: Python<'_>,
    q: &Bound<'_, PyAny>,
    w: &Bound<'_, PyAny>,
    p: &Bound<'_, PyAny>,
    acceleration_psd: &Bound<'_, PyAny>,
    dt: f64,
    readings: &Bound<'_, PyAny>,
    sensor_config: &Bound<'_, PyAny>,
    references: Option<&Bound<'_, PyAny>>,
) -> PyResult<Py<PyAny>> {
    let reading: Vec<f64> = py
        .import("numpy")?
        .call_method1("asarray", (readings, "float64"))?
        .call_method0("ravel")?
        .extract()?;
    let config = parse_sensor_config(py, sensor_config, references)?;
    let state = attitude_ekf::step(
        quaternion(py, q)?,
        vector(py, w, "rate")?,
        matrix::<7, 7>(py, p, "covariance")?,
        parse_psd(py, acceleration_psd)?,
        dt,
        &reading,
        &config,
    )
    .map_err(PyValueError::new_err)?;
    warn_skipped(py, &config)?;
    tuple3(py, state.0, state.1, state.2)
}

/// Star-tracker residual `Log(z (M q)*)` of the EKF.
#[pyfunction]
fn ekf_tracker_residual(
    py: Python<'_>,
    quaternion: &Bound<'_, PyAny>,
    measured: &Bound<'_, PyAny>,
    mounting_quaternion: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    let mount: [f64; 4] = vector(py, mounting_quaternion, "mounting quaternion")?;
    let residual = attitude_ekf::tracker_residual(
        vector(py, quaternion, "quaternion")?,
        vector(py, measured, "measured quaternion")?,
        math_native::qnormalize_unchecked(mount),
    );
    out(py, residual.to_vec())
}

/// `H = -d residual / d q` of `ekf_tracker_residual` in the raw components.
#[pyfunction]
fn ekf_tracker_jacobian(
    py: Python<'_>,
    quaternion: &Bound<'_, PyAny>,
    residual: &Bound<'_, PyAny>,
    mounting_quaternion: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    let mount: [f64; 4] = vector(py, mounting_quaternion, "mounting quaternion")?;
    let h = attitude_ekf::tracker_jacobian(
        vector(py, quaternion, "quaternion")?,
        vector(py, residual, "residual")?,
        math_native::qnormalize_unchecked(mount),
    );
    out(py, h.to_vec())
}

pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyAttitudeEKF>()?;
    module.add_function(wrap_pyfunction!(ekf_predict, module)?)?;
    module.add_function(wrap_pyfunction!(ekf_constant_rate_transition, module)?)?;
    module.add_function(wrap_pyfunction!(ekf_correct, module)?)?;
    module.add_function(wrap_pyfunction!(ekf_correct_gyro, module)?)?;
    module.add_function(wrap_pyfunction!(ekf_correct_star_tracker, module)?)?;
    module.add_function(wrap_pyfunction!(ekf_step, module)?)?;
    module.add_function(wrap_pyfunction!(ekf_tracker_residual, module)?)?;
    module.add_function(wrap_pyfunction!(ekf_tracker_jacobian, module)?)?;
    Ok(())
}
