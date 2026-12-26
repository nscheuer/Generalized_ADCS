use super::fine_earth_sensor::FineEarthSensor as Native;
use super::sensor_py::bind_inputs;
use super::sensor_py::{bias_draw, bias_model, bias_model_object};
use pyo3::types::{PyDict, PyTuple};
use pyo3::{exceptions::PyValueError, prelude::*};

fn arr<const N: usize>(py: Python<'_>, x: &Bound<'_, PyAny>, label: &str) -> PyResult<[f64; N]> {
    let a = py
        .import("numpy")?
        .call_method1("asarray", (x, "float64"))?;
    let shape: Vec<usize> = a.getattr("shape")?.extract()?;
    if shape != [N] {
        return Err(PyValueError::new_err(format!(
            "{label} must have shape ({N},)"
        )));
    }
    let v: Vec<f64> = a.call_method0("tolist")?.extract()?;
    v.try_into()
        .map_err(|_| PyValueError::new_err(format!("{label} must have {N} values")))
}
fn mat2(py: Python<'_>, x: &Bound<'_, PyAny>) -> PyResult<[[f64; 2]; 2]> {
    let a = py
        .import("numpy")?
        .call_method1("asarray", (x, "float64"))?;
    let shape: Vec<usize> = a.getattr("shape")?.extract()?;
    if shape != [2, 2] {
        return Err(PyValueError::new_err("noise must have shape (2, 2)"));
    }
    let v: Vec<Vec<f64>> = a.call_method0("tolist")?.extract()?;
    Ok(std::array::from_fn(|i| std::array::from_fn(|j| v[i][j])))
}
fn out<'py>(py: Python<'py>, x: impl IntoPyObject<'py, Target = PyAny>) -> PyResult<Py<PyAny>> {
    Ok(py.import("numpy")?.call_method1("asarray", (x,))?.unbind())
}

const MEASUREMENT_INPUTS: [(&str, &str); 2] =
    [("earth_inertial", "earth"), ("attitude", "attitude")];

/// Two angles from the sensor's +Z boresight to Earth's centre.
///
/// Position is in body-frame metres. The scalar-first quaternions orientation and misalignment
/// map body axes to sensor axes in that order. Supply fov_half_angles and bias in radians and
/// noise as a 2 x 2 covariance in rad^2.
#[pyclass(name = "FineEarthSensor")]
pub struct PyFineEarthSensor {
    inner: Native,
}
#[pymethods]
impl PyFineEarthSensor {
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
    #[pyo3(signature=(position, orientation, misalignment, noise, bias, fov_half_angles, estimate_bias=false))]
    fn new(
        py: Python<'_>,
        position: &Bound<'_, PyAny>,
        orientation: &Bound<'_, PyAny>,
        misalignment: &Bound<'_, PyAny>,
        noise: &Bound<'_, PyAny>,
        bias: &Bound<'_, PyAny>,
        fov_half_angles: &Bound<'_, PyAny>,
        estimate_bias: bool,
    ) -> PyResult<Self> {
        let model = bias_model(py, bias)?;
        let mut inner = Native::new(
            arr(py, position, "position")?,
            arr(py, orientation, "orientation")?,
            arr(py, misalignment, "misalignment")?,
            mat2(py, noise)?,
            match model {
                Some(_) => [0.0; 2],
                None => arr(py, bias, "bias")?,
            },
            arr(py, fov_half_angles, "fov_half_angles")?,
        )
        .map_err(PyValueError::new_err)?;
        if let Some(model) = model {
            inner
                .set_bias_model(&model, "FineEarthSensor")
                .map_err(PyValueError::new_err)?;
        }
        inner.estimate_bias = estimate_bias;
        Ok(Self { inner })
    }
    #[getter]
    fn position(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        out(py, self.inner.position)
    }
    #[getter]
    fn orientation(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        out(py, self.inner.orientation)
    }
    #[getter]
    fn misalignment(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        out(py, self.inner.misalignment)
    }
    #[getter]
    fn noise(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        out(py, self.inner.noise)
    }
    #[getter]
    fn noise_cholesky(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        out(py, self.inner.noise_cholesky)
    }
    #[getter]
    fn bias(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        out(py, self.inner.bias)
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
    fn fov_half_angles(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        out(py, self.inner.fov_half_angles)
    }
    #[getter]
    fn enabled(&self) -> bool {
        self.inner.enabled
    }
    #[setter]
    fn set_enabled(&mut self, x: bool) {
        self.inner.enabled = x
    }
    #[getter]
    fn estimate_bias(&self) -> bool {
        self.inner.estimate_bias
    }
    #[setter]
    fn set_estimate_bias(&mut self, x: bool) {
        self.inner.estimate_bias = x
    }
    /// Return two sensor angles (rad) without noise or bias for an inertial direction.
    ///
    /// Also accepts `earth` for `earth_inertial`.
    #[pyo3(signature = (*args, **kwargs), text_signature = "($self, /, earth_inertial, attitude)")]
    fn noiseless_biasfree_measurement(
        &self,
        py: Python<'_>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Py<PyAny>> {
        let [earth, attitude] = bind_inputs(args, kwargs, MEASUREMENT_INPUTS)?;
        out(
            py,
            self.inner.noiseless_biasfree_measurement(
                arr(py, &earth, "earth_inertial")?,
                arr(py, &attitude, "attitude")?,
            ),
        )
    }
    /// Return two sensor angles (rad) with bias only for an inertial direction.
    ///
    /// Also accepts `earth` for `earth_inertial`.
    #[pyo3(signature = (*args, **kwargs), text_signature = "($self, /, earth_inertial, attitude)")]
    fn noiseless_biased_measurement(
        &self,
        py: Python<'_>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Py<PyAny>> {
        let [earth, attitude] = bind_inputs(args, kwargs, MEASUREMENT_INPUTS)?;
        out(
            py,
            self.inner.noiseless_biased_measurement(
                arr(py, &earth, "earth_inertial")?,
                arr(py, &attitude, "attitude")?,
            ),
        )
    }
    /// Return two sensor angles (rad) with noise only for an inertial direction.
    ///
    /// Also accepts `earth` for `earth_inertial`.
    #[pyo3(signature = (*args, **kwargs), text_signature = "($self, /, earth_inertial, attitude)")]
    fn noisy_biasfree_measurement(
        &self,
        py: Python<'_>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Py<PyAny>> {
        let [earth, attitude] = bind_inputs(args, kwargs, MEASUREMENT_INPUTS)?;
        out(
            py,
            self.inner.noisy_biasfree_measurement(
                arr(py, &earth, "earth_inertial")?,
                arr(py, &attitude, "attitude")?,
            ),
        )
    }
    /// Return two sensor angles (rad) with noise and bias for an inertial direction.
    ///
    /// Also accepts `earth` for `earth_inertial`.
    #[pyo3(signature = (*args, **kwargs), text_signature = "($self, /, earth_inertial, attitude)")]
    fn noisy_biased_measurement(
        &self,
        py: Python<'_>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Py<PyAny>> {
        let [earth, attitude] = bind_inputs(args, kwargs, MEASUREMENT_INPUTS)?;
        out(
            py,
            self.inner.noisy_biased_measurement(
                arr(py, &earth, "earth_inertial")?,
                arr(py, &attitude, "attitude")?,
            ),
        )
    }
    /// Return the measurement Jacobian with respect to the sensor bias.
    fn jacobian_bias(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        out(py, self.inner.jacobian_bias())
    }
    /// Return the measurement Jacobian for the attitude error quaternion vector part.
    ///
    /// Also accepts `earth` for `earth_inertial`, `delta` for `delta_quaternion`.
    #[pyo3(signature = (*args, **kwargs), text_signature = "($self, /, earth_inertial, attitude, delta_quaternion)")]
    fn jacobian_relative_quaternion(
        &self,
        py: Python<'_>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Py<PyAny>> {
        let [earth, attitude, delta] = bind_inputs(
            args,
            kwargs,
            [
                ("earth_inertial", "earth"),
                ("attitude", "attitude"),
                ("delta_quaternion", "delta"),
            ],
        )?;
        out(
            py,
            self.inner.jacobian_relative_quaternion(
                arr(py, &earth, "earth_inertial")?,
                arr(py, &attitude, "attitude")?,
                arr(py, &delta, "delta_quaternion")?,
            ),
        )
    }
    /// Return the measurement Jacobian for a body attitude error in MRPs.
    ///
    /// Also accepts `earth` for `earth_inertial`, `delta` for `delta_mrp`.
    #[pyo3(signature = (*args, **kwargs), text_signature = "($self, /, earth_inertial, attitude, delta_mrp)")]
    fn jacobian_relative_mrp(
        &self,
        py: Python<'_>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Py<PyAny>> {
        let [earth, attitude, delta] = bind_inputs(
            args,
            kwargs,
            [
                ("earth_inertial", "earth"),
                ("attitude", "attitude"),
                ("delta_mrp", "delta"),
            ],
        )?;
        out(
            py,
            self.inner.jacobian_relative_mrp(
                arr(py, &earth, "earth_inertial")?,
                arr(py, &attitude, "attitude")?,
                arr(py, &delta, "delta_mrp")?,
            ),
        )
    }
    /// Return the measurement Jacobian for a body rotation vector (rad).
    ///
    /// Also accepts `earth` for `earth_inertial`, `delta` for `delta_angle`.
    #[pyo3(signature = (*args, **kwargs), text_signature = "($self, /, earth_inertial, attitude, delta_angle)")]
    fn jacobian_relative_angle_vector(
        &self,
        py: Python<'_>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Py<PyAny>> {
        let [earth, attitude, delta] = bind_inputs(
            args,
            kwargs,
            [
                ("earth_inertial", "earth"),
                ("attitude", "attitude"),
                ("delta_angle", "delta"),
            ],
        )?;
        out(
            py,
            self.inner.jacobian_relative_angle_vector(
                arr(py, &earth, "earth_inertial")?,
                arr(py, &attitude, "attitude")?,
                arr(py, &delta, "delta_angle")?,
            ),
        )
    }
    /// Check sensor enablement and any applicable visibility limits.
    #[pyo3(signature=(earth_inertial,attitude,earth_visible=true))]
    fn availability(
        &self,
        py: Python<'_>,
        earth_inertial: &Bound<'_, PyAny>,
        attitude: &Bound<'_, PyAny>,
        earth_visible: bool,
    ) -> PyResult<bool> {
        Ok(self.inner.availability(
            arr(py, earth_inertial, "earth_inertial")?,
            arr(py, attitude, "attitude")?,
            earth_visible,
        ))
    }
    /// Return the Fisher information matrix for the body attitude error.
    #[pyo3(signature=(earth_inertial,attitude,earth_visible=true))]
    fn fisher_information_matrix(
        &self,
        py: Python<'_>,
        earth_inertial: &Bound<'_, PyAny>,
        attitude: &Bound<'_, PyAny>,
        earth_visible: bool,
    ) -> PyResult<Py<PyAny>> {
        out(
            py,
            self.inner.fisher_information_matrix(
                arr(py, earth_inertial, "earth_inertial")?,
                arr(py, attitude, "attitude")?,
                earth_visible,
            ),
        )
    }
}
