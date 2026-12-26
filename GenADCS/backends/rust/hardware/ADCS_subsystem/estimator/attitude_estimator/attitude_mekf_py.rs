use std::cell::Cell;

use crate::runtime_codes::{
    SENSOR_COARSE_SUN_SENSOR, SENSOR_FINE_EARTH_SENSOR, SENSOR_FINE_SUN_SENSOR, SENSOR_MAGNETOMETER,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::pyclass_init::PyClassInitializer;
use pyo3::IntoPyObjectExt;

use super::attitude_mekf::{self, AttitudeMEKF, SensorConfig};
use super::base::{AttitudeEstimator, Mat3, Mat6};
use super::base_py::quaternion;
use super::base_py::PyAttitudeEstimator;
use super::direction_correction;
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
/// The three rows of `references` that the filters read: the inertial magnetic
/// field, the vector to the Sun and the vector to the Earth centre. A fourth
/// row, the illumination that `attitude_references` of the Python backend
/// appends, is accepted and not read, as in the Python kernels.
pub(crate) fn reference_rows(py: Python<'_>, value: &Bound<'_, PyAny>) -> PyResult<[[f64; 3]; 3]> {
    let arr = py
        .import("numpy")?
        .call_method1("asarray", (value, "float64"))?;
    let shape: Vec<usize> = arr.getattr("shape")?.extract()?;
    if shape != [3, 3] && shape != [4, 3] {
        return Err(PyValueError::new_err(
            "references must have shape (3, 3) or (4, 3)",
        ));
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

fn rows(py: Python<'_>, value: &Bound<'_, PyAny>) -> PyResult<Vec<Vec<f64>>> {
    py.import("numpy")?
        .call_method1("asarray", (value, "float64"))?
        .call_method0("tolist")?
        .extract()
}
pub(crate) fn parse_sensor_config(
    py: Python<'_>,
    value: &Bound<'_, PyAny>,
    references: Option<&Bound<'_, PyAny>>,
) -> PyResult<SensorConfig> {
    let item = |index| value.get_item(index);
    let code: Vec<i64> = item(0)?.call_method0("tolist")?.extract()?;
    let n_sensors = code.len();
    let orientation = rows(py, &item(1)?)?;
    let misalignment = rows(py, &item(2)?)?;
    let bias = rows(py, &item(3)?)?;
    let cholesky = py
        .import("numpy")?
        .call_method1("asarray", (item(4)?, "float64"))?
        .call_method0("tolist")?
        .extract::<Vec<Vec<Vec<f64>>>>()?;
    let normal_rows = rows(py, &item(5)?)?;
    let fov_rows = rows(py, &item(6)?)?;
    let scalar_rows = rows(py, &item(7)?)?;
    let enabled: Vec<bool> = item(8)?.call_method0("tolist")?.extract()?;
    let offsets: Vec<usize> = item(9)?.call_method0("tolist")?.extract()?;
    let count = code.len();
    if [
        orientation.len(),
        misalignment.len(),
        bias.len(),
        cholesky.len(),
        normal_rows.len(),
        fov_rows.len(),
        scalar_rows.len(),
        enabled.len(),
        offsets.len(),
    ]
    .iter()
    .any(|n| *n != count)
    {
        return Err(PyValueError::new_err(
            "sensor configuration rows have inconsistent lengths",
        ));
    }
    let orientation = orientation
        .into_iter()
        .map(|r| {
            r.try_into()
                .map_err(|_| PyValueError::new_err("sensor orientation must have four components"))
        })
        .collect::<PyResult<Vec<[f64; 4]>>>()?;
    let misalignment = misalignment
        .into_iter()
        .map(|r| {
            r.try_into()
                .map_err(|_| PyValueError::new_err("sensor misalignment must have four components"))
        })
        .collect::<PyResult<Vec<[f64; 4]>>>()?;
    let bias = bias
        .into_iter()
        .map(|r| {
            if r.len() != 6 {
                return Err(PyValueError::new_err(
                    "sensor bias rows must have six components",
                ));
            }
            Ok(std::array::from_fn(|i| r[i]))
        })
        .collect::<PyResult<Vec<[f64; 6]>>>()?;
    let noise_cholesky = cholesky
        .into_iter()
        .map(|m| {
            if m.len() != 6 || m.iter().any(|r| r.len() != 6) {
                return Err(PyValueError::new_err("sensor Cholesky rows must be 6x6"));
            }
            Ok(std::array::from_fn(|i| std::array::from_fn(|j| m[i][j])))
        })
        .collect::<PyResult<Vec<[[f64; 6]; 6]>>>()?;
    let normal = normal_rows
        .into_iter()
        .map(|r| {
            r.try_into()
                .map_err(|_| PyValueError::new_err("sensor normal must have three components"))
        })
        .collect::<PyResult<Vec<[f64; 3]>>>()?;
    let fov = fov_rows
        .into_iter()
        .map(|r| {
            r.try_into()
                .map_err(|_| PyValueError::new_err("sensor fov must have two components"))
        })
        .collect::<PyResult<Vec<[f64; 2]>>>()?;
    let scalars = scalar_rows
        .into_iter()
        .map(|r| {
            r.try_into()
                .map_err(|_| PyValueError::new_err("sensor scalars must have three components"))
        })
        .collect::<PyResult<Vec<[f64; 3]>>>()?;

    let reference = match references {
        Some(refs) if !refs.is_none() => {
            let ref_mat = reference_rows(py, refs)?;
            code.iter()
                .map(|&k| match k {
                    SENSOR_MAGNETOMETER => ref_mat[0],
                    SENSOR_COARSE_SUN_SENSOR | SENSOR_FINE_SUN_SENSOR => ref_mat[1],
                    SENSOR_FINE_EARTH_SENSOR => ref_mat[2],
                    _ => [0.0, 0.0, 0.0],
                })
                .collect()
        }
        _ => Vec::new(),
    };

    Ok(SensorConfig {
        code,
        orientation,
        misalignment,
        bias,
        noise_cholesky,
        normal,
        fov,
        scalars,
        enabled,
        offsets,
        reference,
        // A direct filter call counts its skipped readings here and warns.
        skipped: vec![Cell::new(0.0); n_sensors],
    })
}

/// Raise one Python warning for each reading a direct filter call skipped,
/// with the same text as the Python and C++ backends.
pub(crate) fn warn_skipped(py: Python<'_>, config: &SensorConfig) -> PyResult<()> {
    let counts: Vec<f64> = config.skipped.iter().map(Cell::get).collect();
    if counts.iter().all(|&count| count == 0.0) {
        return Ok(());
    }
    py.import("GenADCS.backends.shared.skipped_updates")?
        .call_method1("warn_skipped_updates", (counts,))?;
    Ok(())
}

/// Multiplicative extended Kalman filter for attitude and body rate with gyroscope, magnetometer,
/// Sun sensor, Earth sensor and star tracker corrections.
///
/// Create the filter. quaternion is the scalar-first Hamilton quaternion (w, x, y, z) from GCRF to
/// body axes, rate the body angular velocity in body axes (rad/s), covariance the 6 x 6 covariance
/// of the body-frame attitude error (rad^2) and the rate error ((rad/s)^2), and acceleration_psd
/// the white angular-acceleration spectral density in rad^2/s^3 (a scalar or a 3 x 3 matrix).
/// record names the diagnostic fields to record. propagation, inertia, disturbance_torques and
/// control_noise set the process model as in AttitudeEstimator.
///
#[doc = super::base_py::saturation_help!()]
#[pyclass(name="AttitudeMEKF",extends=PyAttitudeEstimator)]
pub struct PyAttitudeMEKF {
    pub(crate) _inner: AttitudeMEKF,
}

#[pymethods]
impl PyAttitudeMEKF {
    /// Configured initial estimate as an `AttitudeEstimate`; `sensors` names
    /// the sensor bias blocks of augmented filters.
    #[pyo3(signature=(sensors=None))]
    fn export_estimate(
        slf: PyRef<'_, Self>,
        py: Python<'_>,
        sensors: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        let _ = sensors;
        handoff_py::estimate_to_py(py, slf.as_ref().inner.export_estimate())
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
        let mut base = slf.as_ref().inner.clone();
        let report = base
            .import_estimate(&estimate)
            .map_err(PyValueError::new_err)?;
        let init = PyClassInitializer::from(PyAttitudeEstimator {
            inner: base.clone(),
        })
        .add_subclass(Self {
            _inner: AttitudeMEKF::new(base),
        });
        handoff_py::handoff_result(py, Py::new(py, init)?.into_py_any(py)?, report)
    }

    #[new]
    #[pyo3(signature=(quaternion,rate,covariance,acceleration_psd,record=None, propagation="dynamics", inertia=None, disturbance_torques=None, control_noise=None, saturation_policy="discard", saturation_inflation=None))]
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
        let p = matrix::<6, 6>(py, covariance, "covariance")?;
        let acceleration_array = py
            .import("numpy")?
            .call_method1("asarray", (acceleration_psd, "float64"))?;
        let a: Mat3 = if acceleration_array.getattr("ndim")?.extract::<usize>()? == 0 {
            let x: f64 = acceleration_array.extract()?;
            [[x, 0., 0.], [0., x, 0.], [0., 0., x]]
        } else {
            matrix(py, acceleration_psd, "acceleration_psd")?
        };
        let record = match record {
            Some(value) => value
                .try_iter()?
                .map(|name| name?.extract::<String>())
                .collect::<PyResult<Vec<_>>>()?,
            None => Vec::new(),
        };
        let base = AttitudeEstimator::new(q, w, p, a, record)
            .map_err(PyValueError::new_err)?
            .with_options(options);
        Ok((
            Self {
                _inner: AttitudeMEKF::new(base.clone()),
            },
            PyAttitudeEstimator { inner: base },
        ))
    }
}

/// Propagate a MEKF state over dt seconds at constant body rate and return (q, w, p). q is the
/// scalar-first quaternion from GCRF to body axes, w the body rate in body axes (rad/s), p the 6 x
/// 6 covariance of the body-frame attitude error (rad^2) and the rate error, and acceleration_psd
/// the 3 x 3 white angular-acceleration spectral density in rad^2/s^3.
#[pyfunction]
fn predict(
    py: Python<'_>,
    q: &Bound<'_, PyAny>,
    w: &Bound<'_, PyAny>,
    p: &Bound<'_, PyAny>,
    acceleration_psd: &Bound<'_, PyAny>,
    dt: f64,
) -> PyResult<Py<PyAny>> {
    let state = attitude_mekf::predict(
        quaternion(py, q)?,
        vector(py, w, "rate")?,
        matrix::<6, 6>(py, p, "covariance")?,
        matrix::<3, 3>(py, acceleration_psd, "acceleration_psd")?,
        dt,
    )
    .map_err(PyValueError::new_err)?;
    tuple3(py, state.0, state.1, state.2)
}
/// Apply one Kalman correction to a MEKF state and return (q, w, p). residual is the 3-vector
/// measurement residual, h its 3 x 6 Jacobian with respect to the attitude and rate errors and
/// covariance the 3 x 3 measurement noise covariance. The update uses the Joseph form and resets
/// the attitude error into q.
#[pyfunction]
fn correct(
    py: Python<'_>,
    q: &Bound<'_, PyAny>,
    w: &Bound<'_, PyAny>,
    p: &Bound<'_, PyAny>,
    residual: &Bound<'_, PyAny>,
    h: &Bound<'_, PyAny>,
    covariance: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    let state = attitude_mekf::correct(
        quaternion(py, q)?,
        vector(py, w, "rate")?,
        matrix::<6, 6>(py, p, "covariance")?,
        vector(py, residual, "residual")?,
        matrix::<3, 6>(py, h, "measurement matrix")?,
        matrix::<3, 3>(py, covariance, "measurement covariance")?,
    )
    .map_err(PyValueError::new_err)?;
    tuple3(py, state.0, state.1, state.2)
}
/// Correct a MEKF state with a gyroscope reading and return (q, w, p). measured_rate is the rate in
/// sensor axes (rad/s), mounting the 3 x 3 rotation matrix from body to sensor axes and covariance
/// the 3 x 3 rate noise covariance in sensor axes.
#[pyfunction]
fn correct_gyro(
    py: Python<'_>,
    q: &Bound<'_, PyAny>,
    w: &Bound<'_, PyAny>,
    p: &Bound<'_, PyAny>,
    measured_rate: &Bound<'_, PyAny>,
    mounting: &Bound<'_, PyAny>,
    covariance: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    let state = attitude_mekf::correct_gyro(
        quaternion(py, q)?,
        vector(py, w, "rate")?,
        matrix::<6, 6>(py, p, "covariance")?,
        vector(py, measured_rate, "measured_rate")?,
        matrix::<3, 3>(py, mounting, "mounting")?,
        matrix::<3, 3>(py, covariance, "measurement covariance")?,
    )
    .map_err(PyValueError::new_err)?;
    tuple3(py, state.0, state.1, state.2)
}
/// Correct a MEKF state with a star tracker reading and return (q, w, p). measured_quaternion is
/// the scalar-first quaternion from GCRF to sensor axes, mounting_quaternion the scalar-first
/// quaternion from body to sensor axes and covariance the 3 x 3 rotation-vector noise covariance in
/// sensor axes (rad^2).
#[pyfunction]
fn correct_star_tracker(
    py: Python<'_>,
    q: &Bound<'_, PyAny>,
    w: &Bound<'_, PyAny>,
    p: &Bound<'_, PyAny>,
    measured_quaternion: &Bound<'_, PyAny>,
    mounting_quaternion: &Bound<'_, PyAny>,
    covariance: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    let state = attitude_mekf::correct_star_tracker(
        quaternion(py, q)?,
        vector(py, w, "rate")?,
        matrix::<6, 6>(py, p, "covariance")?,
        vector(py, measured_quaternion, "measured quaternion")?,
        vector(py, mounting_quaternion, "mounting quaternion")?,
        matrix::<3, 3>(py, covariance, "measurement covariance")?,
    )
    .map_err(PyValueError::new_err)?;
    tuple3(py, state.0, state.1, state.2)
}

/// Predict a MEKF state over dt seconds at constant body rate, then apply each valid reading in
/// sensor order, and return (q, w, p). readings is the flat reading vector, sensor_config the
/// sensor configuration arrays of the Python backend and references an array of shape (3, 3) whose
/// rows are the inertial magnetic field (tesla), the vector to the Sun and the vector to the Earth
/// centre. A fourth row, as attitude_references of the Python backend returns, is accepted and not
/// read. A non-finite reading is skipped; a finite reading that cannot be used raises a warning.
#[pyfunction]
#[pyo3(signature=(q, w, p, acceleration_psd, dt, readings, sensor_config, references=None))]
fn step(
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
    let state = attitude_mekf::step(
        quaternion(py, q)?,
        vector(py, w, "rate")?,
        matrix(py, p, "covariance")?,
        matrix(py, acceleration_psd, "acceleration_psd")?,
        dt,
        &reading,
        &config,
    )
    .map_err(PyValueError::new_err)?;
    warn_skipped(py, &config)?;
    tuple3(py, state.0, state.1, state.2)
}

/// Prediction of direction sensor `index` at `quaternion`: clipped as the
/// sensor reads, or (`clipped=False`) with the coarse Sun sensor before its
/// cut-off and clip. Fine sensors outside their field of view give NaN.
#[pyfunction]
#[pyo3(signature=(sensor_config, references, index, quaternion, clipped=true))]
fn direction_prediction(
    py: Python<'_>,
    sensor_config: &Bound<'_, PyAny>,
    references: &Bound<'_, PyAny>,
    index: usize,
    quaternion: &Bound<'_, PyAny>,
    clipped: bool,
) -> PyResult<Py<PyAny>> {
    let config = parse_sensor_config(py, sensor_config, Some(references))?;
    if index >= config.code.len() {
        return Err(PyValueError::new_err("sensor index is out of range"));
    }
    let q = vector(py, quaternion, "quaternion")?;
    let (width, value) = if clipped {
        direction_correction::direction_prediction(&config, index, q)
    } else {
        direction_correction::latent_prediction(&config, index, q)
    }
    .map_err(PyValueError::new_err)?;
    out(py, value[..width].to_vec())
}

/// Left-error (or, with `full`, raw quaternion) Jacobian of
/// `direction_prediction`; `expected` is that prediction at `quaternion`.
#[pyfunction]
fn direction_attitude_jacobian(
    py: Python<'_>,
    sensor_config: &Bound<'_, PyAny>,
    references: &Bound<'_, PyAny>,
    index: usize,
    quaternion: &Bound<'_, PyAny>,
    expected: &Bound<'_, PyAny>,
    clipped: bool,
    full: bool,
) -> PyResult<Py<PyAny>> {
    let config = parse_sensor_config(py, sensor_config, Some(references))?;
    if index >= config.code.len() {
        return Err(PyValueError::new_err("sensor index is out of range"));
    }
    let values: Vec<f64> = py
        .import("numpy")?
        .call_method1("asarray", (expected, "float64"))?
        .call_method0("ravel")?
        .extract()?;
    let mut padded = [0.0; 3];
    for (slot, value) in padded.iter_mut().zip(values) {
        *slot = value;
    }
    let (width, h) = direction_correction::direction_attitude_jacobian(
        &config,
        index,
        vector(py, quaternion, "quaternion")?,
        &padded,
        clipped,
        full,
    )
    .map_err(PyValueError::new_err)?;
    let cols = if full { 4 } else { 3 };
    out(
        py,
        h[..width]
            .iter()
            .map(|row| row[..cols].to_vec())
            .collect::<Vec<_>>(),
    )
}

/// Derivative of the clipped prediction of sensor `index` in its bias (the
/// diagonal); `expected` is that prediction.
#[pyfunction]
fn direction_bias_jacobian(
    py: Python<'_>,
    sensor_config: &Bound<'_, PyAny>,
    references: &Bound<'_, PyAny>,
    index: usize,
    expected: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    let config = parse_sensor_config(py, sensor_config, Some(references))?;
    if index >= config.code.len() {
        return Err(PyValueError::new_err("sensor index is out of range"));
    }
    let values: Vec<f64> = py
        .import("numpy")?
        .call_method1("asarray", (expected, "float64"))?
        .call_method0("ravel")?
        .extract()?;
    let mut padded = [0.0; 3];
    for (slot, value) in padded.iter_mut().zip(values) {
        *slot = value;
    }
    let (width, h) = direction_correction::direction_bias_jacobian(&config, index, &padded)
        .map_err(PyValueError::new_err)?;
    out(py, h[..width].to_vec())
}

/// Star-tracker residual `Log(z (M q)*)` of the MEKF, `M` normalised.
#[pyfunction]
fn mekf_tracker_residual(
    py: Python<'_>,
    quaternion: &Bound<'_, PyAny>,
    measured: &Bound<'_, PyAny>,
    mounting_quaternion: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    let mount: [f64; 4] = vector(py, mounting_quaternion, "mounting quaternion")?;
    let residual = attitude_mekf::tracker_residual(
        vector(py, quaternion, "quaternion")?,
        vector(py, measured, "measured quaternion")?,
        math_native::qnormalize_unchecked(mount),
    );
    out(py, residual.to_vec())
}

/// `H = -d residual / d e` of `mekf_tracker_residual` in the left attitude error.
#[pyfunction]
fn mekf_tracker_jacobian(
    py: Python<'_>,
    residual: &Bound<'_, PyAny>,
    mounting_quaternion: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    let mount: [f64; 4] = vector(py, mounting_quaternion, "mounting quaternion")?;
    let h = attitude_mekf::tracker_jacobian(
        vector(py, residual, "residual")?,
        math_native::qnormalize_unchecked(mount),
    );
    out(py, h.to_vec())
}

pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyAttitudeEstimator>()?;
    module.add_class::<PyAttitudeMEKF>()?;
    module.add_function(wrap_pyfunction!(predict, module)?)?;
    module.add_function(wrap_pyfunction!(correct, module)?)?;
    module.add_function(wrap_pyfunction!(correct_gyro, module)?)?;
    module.add_function(wrap_pyfunction!(correct_star_tracker, module)?)?;
    module.add_function(wrap_pyfunction!(step, module)?)?;
    module.add_function(wrap_pyfunction!(direction_prediction, module)?)?;
    module.add_function(wrap_pyfunction!(direction_attitude_jacobian, module)?)?;
    module.add_function(wrap_pyfunction!(direction_bias_jacobian, module)?)?;
    module.add_function(wrap_pyfunction!(mekf_tracker_residual, module)?)?;
    module.add_function(wrap_pyfunction!(mekf_tracker_jacobian, module)?)?;
    Ok(())
}
