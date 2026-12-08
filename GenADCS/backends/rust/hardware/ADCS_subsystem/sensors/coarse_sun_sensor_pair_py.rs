use super::coarse_sun_sensor_pair::CoarseSunSensorPair as Native;
use super::sensor_py::{bias_draw, bias_model, bias_model_object};
use pyo3::{exceptions::PyValueError, prelude::*};

fn arr<const N: usize>(py: Python<'_>, x: &PyAny, label: &str) -> PyResult<[f64; N]> {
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
fn out(py: Python<'_>, x: impl IntoPy<PyObject>) -> PyResult<PyObject> {
    Ok(py.import("numpy")?.call_method1("asarray", (x,))?.into())
}
/// A scalar gain is used for both hemispheres; a pair is (positive, negative).
fn gains(py: Python<'_>, x: &PyAny) -> PyResult<[f64; 2]> {
    let v: Vec<f64> = py
        .import("numpy")?
        .call_method1("atleast_1d", (x,))?
        .call_method1("astype", ("float64",))?
        .call_method0("tolist")?
        .extract()
        .map_err(|_| {
            PyValueError::new_err("sensitivity must be a scalar or a (positive, negative) pair")
        })?;
    match v.as_slice() {
        [k] => Ok([*k, *k]),
        [p, n] => Ok([*p, *n]),
        _ => Err(PyValueError::new_err(
            "sensitivity must be a scalar or a (positive, negative) pair",
        )),
    }
}

#[pyclass(name = "CoarseSunSensorPair")]
pub struct PyCoarseSunSensorPair {
    inner: Native,
}
#[pymethods]
impl PyCoarseSunSensorPair {
    #[new]
    #[pyo3(signature=(position, orientation, misalignment, axis, sensitivity, noise_variance, bias, estimate_bias=false))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        position: &PyAny,
        orientation: &PyAny,
        misalignment: &PyAny,
        axis: &PyAny,
        sensitivity: &PyAny,
        noise_variance: f64,
        bias: &PyAny,
        estimate_bias: bool,
    ) -> PyResult<Self> {
        let model = bias_model(py, bias)?;
        let bias: f64 = match model {
            Some(_) => 0.0,
            None => bias.extract()?,
        };
        let mut inner = Native::new(
            arr(py, position, "position")?,
            arr(py, orientation, "orientation")?,
            arr(py, misalignment, "misalignment")?,
            arr(py, axis, "axis")?,
            gains(py, sensitivity)?,
            noise_variance,
            bias,
        )
        .map_err(PyValueError::new_err)?;
        if let Some(model) = model {
            inner
                .set_bias_model(&model)
                .map_err(PyValueError::new_err)?;
        }
        inner.estimate_bias = estimate_bias;
        Ok(Self { inner })
    }
    #[getter]
    fn position(&self, py: Python<'_>) -> PyResult<PyObject> {
        out(py, self.inner.position)
    }
    #[getter]
    fn orientation(&self, py: Python<'_>) -> PyResult<PyObject> {
        out(py, self.inner.orientation)
    }
    #[getter]
    fn misalignment(&self, py: Python<'_>) -> PyResult<PyObject> {
        out(py, self.inner.misalignment)
    }
    #[getter]
    fn axis(&self, py: Python<'_>) -> PyResult<PyObject> {
        out(py, self.inner.axis)
    }
    #[getter]
    fn sensitivity(&self, py: Python<'_>) -> PyResult<PyObject> {
        out(py, self.inner.sensitivity)
    }
    #[getter]
    fn noise_variance(&self) -> f64 {
        self.inner.noise_variance
    }
    #[getter]
    fn noise_std(&self) -> f64 {
        self.inner.noise_std
    }
    #[getter]
    fn bias(&self) -> f64 {
        self.inner.bias
    }
    #[getter]
    fn bias_model(&self, py: Python<'_>) -> PyResult<PyObject> {
        bias_model_object(py, &self.inner.bias_model)
    }
    #[pyo3(signature = (elapsed_seconds, standard_normal_draw=None))]
    fn advance_bias(
        &mut self,
        py: Python<'_>,
        elapsed_seconds: f64,
        standard_normal_draw: Option<&PyAny>,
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
    fn noiseless_biasfree_measurement(
        &self,
        py: Python<'_>,
        sun: &PyAny,
        attitude: &PyAny,
    ) -> PyResult<f64> {
        Ok(self.inner.noiseless_biasfree_measurement(
            arr(py, sun, "sun_inertial")?,
            arr(py, attitude, "attitude")?,
        ))
    }
    fn noiseless_biased_measurement(
        &self,
        py: Python<'_>,
        sun: &PyAny,
        attitude: &PyAny,
    ) -> PyResult<f64> {
        Ok(self.inner.noiseless_biased_measurement(
            arr(py, sun, "sun_inertial")?,
            arr(py, attitude, "attitude")?,
        ))
    }
    fn noisy_biasfree_measurement(
        &self,
        py: Python<'_>,
        sun: &PyAny,
        attitude: &PyAny,
    ) -> PyResult<f64> {
        Ok(self.inner.noisy_biasfree_measurement(
            arr(py, sun, "sun_inertial")?,
            arr(py, attitude, "attitude")?,
        ))
    }
    fn noisy_biased_measurement(
        &self,
        py: Python<'_>,
        sun: &PyAny,
        attitude: &PyAny,
    ) -> PyResult<f64> {
        Ok(self.inner.noisy_biased_measurement(
            arr(py, sun, "sun_inertial")?,
            arr(py, attitude, "attitude")?,
        ))
    }
    fn jacobian_bias(&self) -> f64 {
        self.inner.jacobian_bias()
    }
    fn jacobian_relative_quaternion(
        &self,
        py: Python<'_>,
        sun: &PyAny,
        attitude: &PyAny,
        delta: &PyAny,
    ) -> PyResult<PyObject> {
        out(
            py,
            self.inner.jacobian_relative_quaternion(
                arr(py, sun, "sun_inertial")?,
                arr(py, attitude, "attitude")?,
                arr(py, delta, "delta_quaternion")?,
            ),
        )
    }
    fn jacobian_relative_mrp(
        &self,
        py: Python<'_>,
        sun: &PyAny,
        attitude: &PyAny,
        delta: &PyAny,
    ) -> PyResult<PyObject> {
        out(
            py,
            self.inner.jacobian_relative_mrp(
                arr(py, sun, "sun_inertial")?,
                arr(py, attitude, "attitude")?,
                arr(py, delta, "delta_mrp")?,
            ),
        )
    }
    fn jacobian_relative_angle_vector(
        &self,
        py: Python<'_>,
        sun: &PyAny,
        attitude: &PyAny,
        delta: &PyAny,
    ) -> PyResult<PyObject> {
        out(
            py,
            self.inner.jacobian_relative_angle_vector(
                arr(py, sun, "sun_inertial")?,
                arr(py, attitude, "attitude")?,
                arr(py, delta, "delta_angle")?,
            ),
        )
    }
    #[pyo3(signature=(sun_inertial,attitude,sun_visible=true))]
    fn availability(
        &self,
        py: Python<'_>,
        sun_inertial: &PyAny,
        attitude: &PyAny,
        sun_visible: bool,
    ) -> PyResult<bool> {
        Ok(self.inner.availability(
            arr(py, sun_inertial, "sun_inertial")?,
            arr(py, attitude, "attitude")?,
            sun_visible,
        ))
    }
    #[pyo3(signature=(sun_inertial,attitude,sun_visible=true))]
    fn fisher_information_matrix(
        &self,
        py: Python<'_>,
        sun_inertial: &PyAny,
        attitude: &PyAny,
        sun_visible: bool,
    ) -> PyResult<PyObject> {
        out(
            py,
            self.inner.fisher_information_matrix(
                arr(py, sun_inertial, "sun_inertial")?,
                arr(py, attitude, "attitude")?,
                sun_visible,
            ),
        )
    }
}
