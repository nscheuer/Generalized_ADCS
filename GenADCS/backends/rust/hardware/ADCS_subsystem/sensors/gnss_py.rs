use super::sensor_py::bind_inputs;
use super::sensor_py::{bias_draw, bias_model, bias_model_object};
use super::GNSS;
use pyo3::types::{PyDict, PyTuple};
use pyo3::{exceptions::PyValueError, prelude::*};

fn floats(py: Python<'_>, x: &Bound<'_, PyAny>) -> PyResult<Vec<f64>> {
    py.import("numpy")?
        .call_method1("asarray", (x, "float64"))?
        .call_method0("ravel")?
        .extract()
}
fn arr<const N: usize>(py: Python<'_>, x: &Bound<'_, PyAny>, label: &str) -> PyResult<[f64; N]> {
    floats(py, x)?
        .try_into()
        .map_err(|_| PyValueError::new_err(format!("{label} must have {N} components")))
}
fn matrix<'py>(py: Python<'py>, x: impl IntoPyObject<'py, Target = PyAny>) -> PyResult<Py<PyAny>> {
    Ok(py.import("numpy")?.call_method1("asarray", (x,))?.unbind())
}
const MEASUREMENT_INPUTS: [(&str, &str); 2] = [
    ("position_inertial", "position"),
    ("velocity_inertial", "velocity"),
];

/// Inertial position (m) followed by velocity (m/s).
///
/// Supply noise as a 6 x 6 covariance per reading. Bias components follow the same position and
/// velocity order.
#[pyclass(name = "GNSS")]
pub struct PyGNSS {
    inner: GNSS,
}
#[pymethods]
impl PyGNSS {
    #[getter]
    fn seed(&self) -> u64 {
        self.inner.noise_stream.seed
    }

    #[setter]
    fn set_seed(&mut self, seed: u64) {
        self.inner.noise_stream.seed = seed;
    }

    /// Select the device seed and restart only the measurement counter.
    fn reset_noise_seed(&mut self, seed: u64) {
        self.inner.reset_noise_seed(seed);
    }

    #[new]
    #[pyo3(signature=(noise, bias, estimate_bias=false))]
    fn new(
        py: Python<'_>,
        noise: &Bound<'_, PyAny>,
        bias: &Bound<'_, PyAny>,
        estimate_bias: bool,
    ) -> PyResult<Self> {
        let noise: Vec<Vec<f64>> = py
            .import("numpy")?
            .call_method1("asarray", (noise, "float64"))?
            .call_method0("tolist")?
            .extract()
            .map_err(|_| PyValueError::new_err("noise must be a 6x6 covariance"))?;
        let model = bias_model(py, bias)?;
        let bias = match model {
            Some(_) => vec![0.0; 6],
            None => floats(py, bias)?,
        };
        let mut inner = GNSS::new(&noise, &bias).map_err(PyValueError::new_err)?;
        if let Some(model) = model {
            inner
                .set_bias_model(&model)
                .map_err(PyValueError::new_err)?;
        }
        inner.estimate_bias = estimate_bias;
        Ok(Self { inner })
    }
    #[getter]
    fn noise(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        matrix(py, self.inner.noise.clone())
    }
    #[getter]
    fn noise_cholesky(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        matrix(py, self.inner.noise_cholesky)
    }
    #[getter]
    fn bias(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        matrix(py, self.inner.bias.to_vec())
    }
    #[getter]
    fn bias_model(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        bias_model_object(py, &self.inner.bias_model)
    }
    /// Advance the sensor bias by elapsed_seconds (s) with optional standard normal draws.
    #[pyo3(signature = (elapsed_seconds, standard_normal_draw=None))]
    fn advance_bias(
        &mut self,
        py: Python<'_>,
        elapsed_seconds: f64,
        standard_normal_draw: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        let draw = bias_draw(py, standard_normal_draw)?;
        self.inner
            .advance_bias(elapsed_seconds, draw.as_deref())
            .map_err(PyValueError::new_err)
    }
    #[getter]
    fn enabled(&self) -> bool {
        self.inner.enabled
    }
    #[setter]
    fn set_enabled(&mut self, value: bool) {
        self.inner.enabled = value
    }
    #[getter]
    fn estimate_bias(&self) -> bool {
        self.inner.estimate_bias
    }
    #[setter]
    fn set_estimate_bias(&mut self, value: bool) {
        self.inner.estimate_bias = value
    }
    /// Check sensor enablement and any applicable visibility limits.
    fn availability(&self) -> bool {
        self.inner.availability()
    }
    /// Return inertial position (m) and velocity (m/s) without noise or bias.
    ///
    /// Also accepts `position` for `position_inertial`, `velocity` for `velocity_inertial`.
    #[pyo3(signature = (*args, **kwargs), text_signature = "($self, /, position_inertial, velocity_inertial)")]
    fn noiseless_biasfree_measurement(
        &self,
        py: Python<'_>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Py<PyAny>> {
        let [position, velocity] = bind_inputs(args, kwargs, MEASUREMENT_INPUTS)?;
        matrix(
            py,
            self.inner
                .noiseless_biasfree_measurement(
                    arr(py, &position, "position")?,
                    arr(py, &velocity, "velocity")?,
                )
                .to_vec(),
        )
    }
    /// Return inertial position (m) and velocity (m/s) with bias only.
    ///
    /// Also accepts `position` for `position_inertial`, `velocity` for `velocity_inertial`.
    #[pyo3(signature = (*args, **kwargs), text_signature = "($self, /, position_inertial, velocity_inertial)")]
    fn noiseless_biased_measurement(
        &self,
        py: Python<'_>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Py<PyAny>> {
        let [position, velocity] = bind_inputs(args, kwargs, MEASUREMENT_INPUTS)?;
        matrix(
            py,
            self.inner
                .noiseless_biased_measurement(
                    arr(py, &position, "position")?,
                    arr(py, &velocity, "velocity")?,
                )
                .to_vec(),
        )
    }
    /// Return inertial position (m) and velocity (m/s) with noise only.
    ///
    /// Also accepts `position` for `position_inertial`, `velocity` for `velocity_inertial`.
    #[pyo3(signature = (*args, **kwargs), text_signature = "($self, /, position_inertial, velocity_inertial)")]
    fn noisy_biasfree_measurement(
        &self,
        py: Python<'_>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Py<PyAny>> {
        let [position, velocity] = bind_inputs(args, kwargs, MEASUREMENT_INPUTS)?;
        matrix(
            py,
            self.inner
                .noisy_biasfree_measurement(
                    arr(py, &position, "position")?,
                    arr(py, &velocity, "velocity")?,
                )
                .to_vec(),
        )
    }
    /// Return inertial position (m) and velocity (m/s) with noise and bias.
    ///
    /// Also accepts `position` for `position_inertial`, `velocity` for `velocity_inertial`.
    #[pyo3(signature = (*args, **kwargs), text_signature = "($self, /, position_inertial, velocity_inertial)")]
    fn noisy_biased_measurement(
        &self,
        py: Python<'_>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Py<PyAny>> {
        let [position, velocity] = bind_inputs(args, kwargs, MEASUREMENT_INPUTS)?;
        matrix(
            py,
            self.inner
                .noisy_biased_measurement(
                    arr(py, &position, "position")?,
                    arr(py, &velocity, "velocity")?,
                )
                .to_vec(),
        )
    }
    /// Return the measurement Jacobian for the attitude error quaternion vector part.
    fn jacobian_relative_quaternion(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        matrix(py, self.inner.jacobian_relative_quaternion().to_vec())
    }
    /// Return the measurement Jacobian for a body attitude error in MRPs.
    fn jacobian_relative_mrp(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        matrix(py, self.inner.jacobian_relative_mrp().to_vec())
    }
    /// Return the measurement Jacobian for a body rotation vector (rad).
    fn jacobian_relative_angle_vector(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        matrix(py, self.inner.jacobian_relative_angle_vector().to_vec())
    }
    /// Return the GNSS measurement Jacobian with respect to inertial position (m).
    fn jacobian_position(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        matrix(py, self.inner.jacobian_position().to_vec())
    }
    /// Return the GNSS measurement Jacobian with respect to inertial velocity (m/s).
    fn jacobian_velocity(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        matrix(py, self.inner.jacobian_velocity().to_vec())
    }
    /// Return the measurement Jacobian with respect to the sensor bias.
    fn jacobian_bias(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        matrix(py, self.inner.jacobian_bias().to_vec())
    }
}
