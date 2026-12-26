use super::sensor_py::bind_inputs;
use super::{
    accelerometer::Accelerometer as Native,
    sensor_py::{array, bias_draw, bias_model, bias_model_object, matrix3, vector},
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};

const MEASUREMENT_INPUTS: [(&str, &str); 3] = [
    ("acceleration_inertial", "a"),
    ("gravity_inertial", "g"),
    ("attitude", "q"),
];

/// Specific force (acceleration minus gravity) in sensor axes (m/s^2).
///
/// Position is in body-frame metres. The scalar-first quaternions orientation and misalignment
/// map body axes to sensor axes in that order. Supply noise as a 3 x 3 covariance per reading.
/// Bias and saturation_value are in m/s^2 per axis.
#[pyclass(name = "Accelerometer")]
pub struct PyAccelerometer {
    inner: Native,
}
#[pymethods]
impl PyAccelerometer {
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
    #[pyo3(signature=(position, orientation, misalignment, saturation_value, noise, bias, estimate_bias=false))]
    fn new(
        py: Python<'_>,
        position: &Bound<'_, PyAny>,
        orientation: &Bound<'_, PyAny>,
        misalignment: &Bound<'_, PyAny>,
        saturation_value: f64,
        noise: &Bound<'_, PyAny>,
        bias: &Bound<'_, PyAny>,
        estimate_bias: bool,
    ) -> PyResult<Self> {
        let p = vector::<3>(py, position, "position")?;
        let o = vector::<4>(py, orientation, "orientation")?;
        let m = vector::<4>(py, misalignment, "misalignment")?;
        let model = bias_model(py, bias)?;
        let b = match model {
            Some(_) => [0.0; 3],
            None => vector::<3>(py, bias, "bias")?,
        };
        let n = matrix3(py, noise)?;
        let mut inner = Native::new(&p, &o, &m, saturation_value, &n, &b)
            .map_err(PyValueError::new_err)?;
        if let Some(model) = model {
            inner
                .set_bias_model(&model)
                .map_err(PyValueError::new_err)?;
        }
        inner.sensor.estimate_bias = estimate_bias;
        Ok(Self { inner })
    }
    #[getter]
    fn position(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        array(py, self.inner.sensor.position.to_vec())
    }
    #[setter]
    fn set_position(&mut self, py: Python<'_>, v: &Bound<'_, PyAny>) -> PyResult<()> {
        self.inner.sensor.position = vector(py, v, "position")?;
        Ok(())
    }
    #[getter]
    fn orientation(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        array(py, self.inner.sensor.orientation.to_vec())
    }
    #[setter]
    fn set_orientation(&mut self, py: Python<'_>, v: &Bound<'_, PyAny>) -> PyResult<()> {
        self.inner.sensor.orientation = vector(py, v, "orientation")?;
        Ok(())
    }
    #[getter]
    fn misalignment(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        array(py, self.inner.sensor.misalignment.to_vec())
    }
    #[setter]
    fn set_misalignment(&mut self, py: Python<'_>, v: &Bound<'_, PyAny>) -> PyResult<()> {
        self.inner.sensor.misalignment = vector(py, v, "misalignment")?;
        Ok(())
    }
    #[getter]
    fn saturation_value(&self) -> f64 {
        self.inner.sensor.saturation_value
    }
    #[setter]
    fn set_saturation_value(&mut self, v: f64) {
        self.inner.sensor.saturation_value = v;
    }
    #[getter]
    fn noise(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        array(py, self.inner.sensor.noise.to_vec())
    }
    #[setter]
    fn set_noise(&mut self, py: Python<'_>, v: &Bound<'_, PyAny>) -> PyResult<()> {
        let n = matrix3(py, v)?;
        self.inner.sensor.noise = std::array::from_fn(|i| std::array::from_fn(|j| n[i][j]));
        Ok(())
    }
    #[getter]
    fn noise_cholesky(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        array(py, self.inner.noise_cholesky.to_vec())
    }
    #[setter]
    fn set_noise_cholesky(&mut self, py: Python<'_>, v: &Bound<'_, PyAny>) -> PyResult<()> {
        let n = matrix3(py, v)?;
        self.inner.noise_cholesky = std::array::from_fn(|i| std::array::from_fn(|j| n[i][j]));
        Ok(())
    }
    #[getter]
    fn bias(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        array(py, self.inner.sensor.bias.to_vec())
    }
    #[setter]
    fn set_bias(&mut self, py: Python<'_>, v: &Bound<'_, PyAny>) -> PyResult<()> {
        self.inner.sensor.bias = vector(py, v, "bias")?;
        Ok(())
    }
    #[getter]
    fn bias_model(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        bias_model_object(py, &self.inner.sensor.bias_model)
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
        self.inner.sensor.enabled
    }
    #[setter]
    fn set_enabled(&mut self, v: bool) {
        self.inner.sensor.enabled = v;
    }
    #[getter]
    fn estimate_bias(&self) -> bool {
        self.inner.sensor.estimate_bias
    }
    #[setter]
    fn set_estimate_bias(&mut self, v: bool) {
        self.inner.sensor.estimate_bias = v;
    }
    /// Return sensor-frame specific force (m/s^2) without noise or bias.
    ///
    /// Also accepts `a` for `acceleration_inertial`, `g` for `gravity_inertial`, `q` for `attitude`.
    #[pyo3(signature = (*args, **kwargs), text_signature = "($self, /, acceleration_inertial, gravity_inertial, attitude)")]
    fn noiseless_biasfree_measurement(
        &self,
        py: Python<'_>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Py<PyAny>> {
        let [a, g, q] = bind_inputs(args, kwargs, MEASUREMENT_INPUTS)?;
        array(
            py,
            self.inner
                .noiseless_biasfree_measurement(
                    vector(py, &a, "acceleration")?,
                    vector(py, &g, "gravity")?,
                    vector(py, &q, "attitude")?,
                )
                .to_vec(),
        )
    }
    /// Return sensor-frame specific force (m/s^2) with bias only.
    ///
    /// Also accepts `a` for `acceleration_inertial`, `g` for `gravity_inertial`, `q` for `attitude`.
    #[pyo3(signature = (*args, **kwargs), text_signature = "($self, /, acceleration_inertial, gravity_inertial, attitude)")]
    fn noiseless_biased_measurement(
        &self,
        py: Python<'_>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Py<PyAny>> {
        let [a, g, q] = bind_inputs(args, kwargs, MEASUREMENT_INPUTS)?;
        array(
            py,
            self.inner
                .noiseless_biased_measurement(
                    vector(py, &a, "acceleration")?,
                    vector(py, &g, "gravity")?,
                    vector(py, &q, "attitude")?,
                )
                .to_vec(),
        )
    }
    /// Return sensor-frame specific force (m/s^2) with noise only.
    ///
    /// Also accepts `a` for `acceleration_inertial`, `g` for `gravity_inertial`, `q` for `attitude`.
    #[pyo3(signature = (*args, **kwargs), text_signature = "($self, /, acceleration_inertial, gravity_inertial, attitude)")]
    fn noisy_biasfree_measurement(
        &self,
        py: Python<'_>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Py<PyAny>> {
        let [a, g, q] = bind_inputs(args, kwargs, MEASUREMENT_INPUTS)?;
        array(
            py,
            self.inner
                .noisy_biasfree_measurement(
                    vector(py, &a, "acceleration")?,
                    vector(py, &g, "gravity")?,
                    vector(py, &q, "attitude")?,
                )
                .to_vec(),
        )
    }
    /// Return sensor-frame specific force (m/s^2) with noise and bias.
    ///
    /// Also accepts `a` for `acceleration_inertial`, `g` for `gravity_inertial`, `q` for `attitude`.
    #[pyo3(signature = (*args, **kwargs), text_signature = "($self, /, acceleration_inertial, gravity_inertial, attitude)")]
    fn noisy_biased_measurement(
        &self,
        py: Python<'_>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Py<PyAny>> {
        let [a, g, q] = bind_inputs(args, kwargs, MEASUREMENT_INPUTS)?;
        array(
            py,
            self.inner
                .noisy_biased_measurement(
                    vector(py, &a, "acceleration")?,
                    vector(py, &g, "gravity")?,
                    vector(py, &q, "attitude")?,
                )
                .to_vec(),
        )
    }
    /// Return the measurement Jacobian for the attitude error quaternion vector part.
    ///
    /// Also accepts `a` for `acceleration_inertial`, `g` for `gravity_inertial`, `q` for `attitude`, `d` for `delta_quaternion`.
    #[pyo3(signature = (*args, **kwargs), text_signature = "($self, /, acceleration_inertial, gravity_inertial, attitude, delta_quaternion)")]
    fn jacobian_relative_quaternion(
        &self,
        py: Python<'_>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Py<PyAny>> {
        let [a, g, q, d] = bind_inputs(
            args,
            kwargs,
            [
                ("acceleration_inertial", "a"),
                ("gravity_inertial", "g"),
                ("attitude", "q"),
                ("delta_quaternion", "d"),
            ],
        )?;
        array(
            py,
            self.inner
                .jacobian_relative_quaternion(
                    vector(py, &a, "acceleration")?,
                    vector(py, &g, "gravity")?,
                    vector(py, &q, "attitude")?,
                    vector(py, &d, "delta quaternion")?,
                )
                .to_vec(),
        )
    }
    /// Return the measurement Jacobian for a body attitude error in MRPs.
    ///
    /// Also accepts `a` for `acceleration_inertial`, `g` for `gravity_inertial`, `q` for `attitude`, `d` for `delta_mrp`.
    #[pyo3(signature = (*args, **kwargs), text_signature = "($self, /, acceleration_inertial, gravity_inertial, attitude, delta_mrp)")]
    fn jacobian_relative_mrp(
        &self,
        py: Python<'_>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Py<PyAny>> {
        let [a, g, q, d] = bind_inputs(
            args,
            kwargs,
            [
                ("acceleration_inertial", "a"),
                ("gravity_inertial", "g"),
                ("attitude", "q"),
                ("delta_mrp", "d"),
            ],
        )?;
        array(
            py,
            self.inner
                .jacobian_relative_mrp(
                    vector(py, &a, "acceleration")?,
                    vector(py, &g, "gravity")?,
                    vector(py, &q, "attitude")?,
                    vector(py, &d, "delta MRP")?,
                )
                .to_vec(),
        )
    }
    /// Return the measurement Jacobian for a body rotation vector (rad).
    ///
    /// Also accepts `a` for `acceleration_inertial`, `g` for `gravity_inertial`, `q` for `attitude`, `d` for `delta_angle`.
    #[pyo3(signature = (*args, **kwargs), text_signature = "($self, /, acceleration_inertial, gravity_inertial, attitude, delta_angle)")]
    fn jacobian_relative_angle_vector(
        &self,
        py: Python<'_>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Py<PyAny>> {
        let [a, g, q, d] = bind_inputs(
            args,
            kwargs,
            [
                ("acceleration_inertial", "a"),
                ("gravity_inertial", "g"),
                ("attitude", "q"),
                ("delta_angle", "d"),
            ],
        )?;
        array(
            py,
            self.inner
                .jacobian_relative_angle_vector(
                    vector(py, &a, "acceleration")?,
                    vector(py, &g, "gravity")?,
                    vector(py, &q, "attitude")?,
                    vector(py, &d, "delta angle")?,
                )
                .to_vec(),
        )
    }
    /// Return the measurement Jacobian with respect to the sensor bias.
    fn jacobian_bias(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        array(py, self.inner.jacobian_bias().to_vec())
    }
    /// Check sensor enablement and any applicable visibility limits.
    fn availability(&self) -> bool {
        self.inner.availability()
    }
}
