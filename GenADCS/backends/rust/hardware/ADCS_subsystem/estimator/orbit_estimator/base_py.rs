use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use pyo3::IntoPyObjectExt;

use super::base::{
    measurement_covariance, rk4_state_and_stm, two_body_derivative, two_body_gradient, Mat6,
    OrbitEstimate, OrbitEstimator, OrbitMeasurement, Vec6,
};

pub(super) fn vector<const N: usize>(
    py: Python<'_>,
    value: &Bound<'_, PyAny>,
    label: &str,
) -> PyResult<[f64; N]> {
    let array = py
        .import("numpy")?
        .call_method1("asarray", (value, "float64"))?;
    let shape: Vec<usize> = array.getattr("shape")?.extract()?;
    if shape != [N] {
        return Err(PyValueError::new_err(format!(
            "{label} must have shape ({N},)"
        )));
    }
    let values: Vec<f64> = array.call_method0("tolist")?.extract()?;
    values
        .try_into()
        .map_err(|_| PyValueError::new_err(format!("{label} must have shape ({N},)")))
}

pub(super) fn matrix<const N: usize>(
    py: Python<'_>,
    value: &Bound<'_, PyAny>,
    label: &str,
) -> PyResult<[[f64; N]; N]> {
    let array = py
        .import("numpy")?
        .call_method1("asarray", (value, "float64"))?;
    let shape: Vec<usize> = array.getattr("shape")?.extract()?;
    if shape != [N, N] {
        return Err(PyValueError::new_err(format!(
            "{label} must be {N}x{N}, got {shape:?}"
        )));
    }
    let rows: Vec<Vec<f64>> = array.call_method0("tolist")?.extract()?;
    Ok(std::array::from_fn(|i| std::array::from_fn(|j| rows[i][j])))
}

pub(super) fn array<'py>(
    py: Python<'py>,
    values: impl IntoPyObject<'py, Target = PyAny>,
) -> PyResult<Py<PyAny>> {
    Ok(py
        .import("numpy")?
        .call_method1("asarray", (values,))?
        .into())
}

pub(super) fn record_list(record: Option<&Bound<'_, PyAny>>) -> PyResult<Vec<String>> {
    match record {
        Some(r) => r.try_iter()?.map(|v| v?.extract::<String>()).collect(),
        None => Ok(Vec::new()),
    }
}

/// Run-time orbit estimate: GCRF position (m), GCRF velocity (m/s) and their 6 x 6 covariance.
///
/// Create an estimate from GCRF position (m), GCRF velocity (m/s) and the 6 x 6 covariance of
/// position and velocity. julian_date is the epoch of the estimate. valid is false before the first
/// estimate exists, and predicted records whether the estimate has been used once, after which an
/// update first predicts over dt.
#[pyclass(name = "OrbitEstimate")]
#[derive(Clone)]
pub struct PyOrbitEstimate {
    pub(crate) inner: OrbitEstimate,
}

#[pymethods]
impl PyOrbitEstimate {
    #[new]
    #[pyo3(signature=(position, velocity, covariance, julian_date=f64::NAN, valid=true, predicted=false))]
    fn new(
        py: Python<'_>,
        position: &Bound<'_, PyAny>,
        velocity: &Bound<'_, PyAny>,
        covariance: &Bound<'_, PyAny>,
        julian_date: f64,
        valid: bool,
        predicted: bool,
    ) -> PyResult<Self> {
        Ok(Self {
            inner: OrbitEstimate {
                position: vector(py, position, "position")?,
                velocity: vector(py, velocity, "velocity")?,
                covariance: matrix::<6>(py, covariance, "covariance")?,
                julian_date,
                valid,
                predicted,
            },
        })
    }
    #[getter]
    fn position(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        array(py, self.inner.position.to_vec())
    }
    #[getter]
    fn velocity(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        array(py, self.inner.velocity.to_vec())
    }
    #[getter]
    fn covariance(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        array(py, self.inner.covariance.to_vec())
    }
    #[getter]
    fn julian_date(&self) -> f64 {
        self.inner.julian_date
    }
    #[getter]
    fn valid(&self) -> bool {
        self.inner.valid
    }
    #[getter]
    fn predicted(&self) -> bool {
        self.inner.predicted
    }
    /// The `orbit` block of an estimate hand-off: plain arrays and the epoch.
    fn to_dict(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let out = PyDict::new(py);
        out.set_item("position", self.position(py)?)?;
        out.set_item("velocity", self.velocity(py)?)?;
        out.set_item("covariance", self.covariance(py)?)?;
        out.set_item("julian_date", self.inner.julian_date)?;
        Ok(out.into())
    }
}

/// Validated configuration shared by the GNSS pass-through and the orbit EKF.
#[pyclass(name = "OrbitEstimator", subclass)]
pub struct PyOrbitEstimator {
    pub(crate) inner: OrbitEstimator,
}

#[pymethods]
impl PyOrbitEstimator {
    #[getter]
    fn position(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        array(py, self.inner.position.to_vec())
    }
    #[getter]
    fn velocity(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        array(py, self.inner.velocity.to_vec())
    }
    #[getter]
    fn covariance(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        array(py, self.inner.covariance.to_vec())
    }
    #[getter]
    fn process_noise(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        array(py, self.inner.process_noise.to_vec())
    }
    #[getter]
    fn gravity_degree(&self) -> i32 {
        self.inner.gravity_degree
    }
    #[getter]
    fn measurement_noise_frame(&self) -> String {
        self.inner.measurement_noise_frame.clone()
    }
    #[getter]
    fn record(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        Ok(py
            .import("builtins")?
            .getattr("frozenset")?
            .call1((self.inner.record.clone(),))?
            .into())
    }
    /// Return an independent run-time OrbitEstimate for one simulation run.
    fn prepare(&self) -> PyOrbitEstimate {
        PyOrbitEstimate {
            inner: self.inner.prepare(),
        }
    }
    /// Advance estimate over dt seconds, consume the GNSS readings and return the new
    /// OrbitEstimate. measurements are GCRF 6-vectors of position (m) and velocity (m/s); a reading
    /// with a non-finite entry is skipped. measurement_noises are the matching 6 x 6 covariances in
    /// the frame selected by measurement_noise_frame, and julian_date is the epoch of the readings.
    #[pyo3(signature=(estimate, measurements, measurement_noises, dt, julian_date))]
    fn update(
        &self,
        py: Python<'_>,
        estimate: &PyOrbitEstimate,
        measurements: &Bound<'_, PyAny>,
        measurement_noises: &Bound<'_, PyAny>,
        dt: f64,
        julian_date: f64,
    ) -> PyResult<PyOrbitEstimate> {
        let values: Vec<Bound<'_, PyAny>> = measurements.try_iter()?.collect::<PyResult<_>>()?;
        let noises: Vec<Bound<'_, PyAny>> =
            measurement_noises.try_iter()?.collect::<PyResult<_>>()?;
        if values.len() != noises.len() {
            return Err(PyValueError::new_err(
                "measurements and measurement_noises must have the same length",
            ));
        }
        let parsed = values
            .iter()
            .zip(&noises)
            .map(|(v, n)| {
                Ok(OrbitMeasurement {
                    value: vector::<6>(py, v, "measurement")?,
                    noise: matrix::<6>(py, n, "measurement noise")?,
                })
            })
            .collect::<PyResult<Vec<_>>>()?;
        let inner = self
            .inner
            .update(&estimate.inner, &parsed, dt, julian_date)
            .map_err(PyValueError::new_err)?;
        Ok(PyOrbitEstimate { inner })
    }
}

/// Return the time derivative of x, the GCRF position (m) and velocity (m/s), as velocity (m/s) and
/// acceleration (m/s^2) for point-mass Earth gravity, plus J2 when gravity_degree is 2 or more.
#[pyfunction(name = "two_body_derivative")]
fn py_two_body_derivative(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    gravity_degree: i32,
) -> PyResult<Py<PyAny>> {
    let x: Vec6 = vector(py, x, "x")?;
    array(py, two_body_derivative(&x, gravity_degree).to_vec())
}

/// Return the 3 x 3 gravity gradient, the derivative of the acceleration of two_body_derivative
/// with respect to the GCRF position (m), in 1/s^2.
#[pyfunction(name = "two_body_gradient")]
fn py_two_body_gradient(
    py: Python<'_>,
    position: &Bound<'_, PyAny>,
    gravity_degree: i32,
) -> PyResult<Py<PyAny>> {
    let r: [f64; 3] = vector(py, position, "position")?;
    array(py, two_body_gradient(&r, gravity_degree).to_vec())
}

/// Return the state after one RK4 step of two_body_derivative over dt seconds and the exact 6 x 6
/// Jacobian of that step with respect to x, the GCRF position (m) and velocity (m/s).
#[pyfunction(name = "rk4_state_and_stm")]
fn py_rk4_state_and_stm(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    dt: f64,
    gravity_degree: i32,
) -> PyResult<Py<PyAny>> {
    let x: Vec6 = vector(py, x, "x")?;
    let (next, phi) = rk4_state_and_stm(&x, dt, gravity_degree);
    Ok((array(py, next.to_vec())?, array(py, phi.to_vec())?).into_py_any(py)?)
}

/// Return the 6 x 6 GCRF measurement covariance of one GNSS reading. With ecef_axes the diagonals
/// of the position and velocity blocks of noise are per-axis ECEF variances and each block is
/// rotated into GCRF at julian_date; otherwise noise is returned unchanged.
#[pyfunction(name = "measurement_covariance")]
fn py_measurement_covariance(
    py: Python<'_>,
    noise: &Bound<'_, PyAny>,
    ecef_axes: bool,
    julian_date: f64,
) -> PyResult<Py<PyAny>> {
    let noise: Mat6 = matrix(py, noise, "noise")?;
    array(
        py,
        measurement_covariance(&noise, ecef_axes, julian_date).to_vec(),
    )
}

pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyOrbitEstimate>()?;
    module.add_class::<PyOrbitEstimator>()?;
    module.add_function(wrap_pyfunction!(py_two_body_derivative, module)?)?;
    module.add_function(wrap_pyfunction!(py_two_body_gradient, module)?)?;
    module.add_function(wrap_pyfunction!(py_rk4_state_and_stm, module)?)?;
    module.add_function(wrap_pyfunction!(py_measurement_covariance, module)?)?;
    Ok(())
}
