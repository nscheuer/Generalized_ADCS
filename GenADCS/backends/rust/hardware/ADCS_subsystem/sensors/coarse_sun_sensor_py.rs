use super::coarse_sun_sensor::{CoarseSunSensor as Native, EARTH_RADIUS_M};
use super::sensor_py::{bias_draw, bias_model, bias_model_object};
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
fn position(py: Python<'_>, x: Option<&Bound<'_, PyAny>>) -> PyResult<Option<[f64; 3]>> {
    x.filter(|p| !p.is_none())
        .map(|p| arr(py, p, "position"))
        .transpose()
}
fn checked<T>(x: Result<T, &'static str>) -> PyResult<T> {
    x.map_err(PyValueError::new_err)
}
fn out<'py>(py: Python<'py>, x: impl IntoPyObject<'py, Target = PyAny>) -> PyResult<Py<PyAny>> {
    Ok(py.import("numpy")?.call_method1("asarray", (x,))?.unbind())
}

/// Photodiode with its normal in sensor axes.
///
/// Position is in body-frame metres. The scalar-first quaternions orientation and misalignment
/// map body axes to sensor axes in that order. Supply fov_half_angle in radians and
/// noise_variance as the variance of one scalar reading.
#[pyclass(name = "CoarseSunSensor")]
pub struct PyCoarseSunSensor {
    inner: Native,
}
#[pymethods]
impl PyCoarseSunSensor {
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
    #[pyo3(signature=(position, orientation, misalignment, normal, sensitivity, saturation_value, noise_variance, bias, fov_half_angle, estimate_bias=false, *, albedo=0.0, earth_radius=EARTH_RADIUS_M))]
    fn new(
        py: Python<'_>,
        position: &Bound<'_, PyAny>,
        orientation: &Bound<'_, PyAny>,
        misalignment: &Bound<'_, PyAny>,
        normal: &Bound<'_, PyAny>,
        sensitivity: f64,
        saturation_value: f64,
        noise_variance: f64,
        bias: &Bound<'_, PyAny>,
        fov_half_angle: f64,
        estimate_bias: bool,
        albedo: f64,
        earth_radius: f64,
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
            arr(py, normal, "normal")?,
            sensitivity,
            saturation_value,
            noise_variance,
            bias,
            fov_half_angle,
        )
        .and_then(|s| s.with_earthshine(albedo, earth_radius))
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
    fn normal(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        out(py, self.inner.normal)
    }
    #[getter]
    fn sensitivity(&self) -> f64 {
        self.inner.sensitivity
    }
    #[getter]
    fn saturation_value(&self) -> f64 {
        self.inner.saturation_value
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
    fn fov_half_angle(&self) -> f64 {
        self.inner.fov_half_angle
    }
    #[getter]
    fn albedo(&self) -> f64 {
        self.inner.albedo
    }
    #[setter]
    fn set_albedo(&mut self, x: f64) -> PyResult<()> {
        checked(self.inner.set_earthshine(x, self.inner.earth_radius))
    }
    #[getter]
    fn earth_radius(&self) -> f64 {
        self.inner.earth_radius
    }
    #[setter]
    fn set_earth_radius(&mut self, x: f64) -> PyResult<()> {
        checked(self.inner.set_earthshine(self.inner.albedo, x))
    }
    /// Return the bias- and noise-free earthshine term alone, ignoring eclipse.
    ///
    /// sun_inertial is the satellite-to-Sun vector and position the satellite position, both GCRF in
    /// metres; attitude is the scalar-first GCRF-to-body quaternion. Zero when albedo is zero.
    #[pyo3(signature=(sun_inertial, attitude, position))]
    fn earthshine_measurement(
        &self,
        py: Python<'_>,
        sun_inertial: &Bound<'_, PyAny>,
        attitude: &Bound<'_, PyAny>,
        position: &Bound<'_, PyAny>,
    ) -> PyResult<f64> {
        checked(self.inner.earthshine_measurement(
            arr(py, sun_inertial, "sun_inertial")?,
            arr(py, attitude, "attitude")?,
            arr(py, position, "position")?,
        ))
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
    /// Return the photocell output without noise or bias for an inertial Sun vector.
    #[pyo3(signature=(sun_inertial, attitude, position=None))]
    fn noiseless_biasfree_measurement(
        &self,
        py: Python<'_>,
        sun_inertial: &Bound<'_, PyAny>,
        attitude: &Bound<'_, PyAny>,
        position: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<f64> {
        let sun = arr(py, sun_inertial, "sun_inertial")?;
        let attitude = arr(py, attitude, "attitude")?;
        match self::position(py, position)? {
            Some(p) => checked(
                self.inner
                    .noiseless_biasfree_measurement_at(sun, attitude, p),
            ),
            None => Ok(self.inner.noiseless_biasfree_measurement(sun, attitude)),
        }
    }
    /// Return the photocell output with bias only for an inertial Sun vector.
    #[pyo3(signature=(sun_inertial, attitude, position=None))]
    fn noiseless_biased_measurement(
        &self,
        py: Python<'_>,
        sun_inertial: &Bound<'_, PyAny>,
        attitude: &Bound<'_, PyAny>,
        position: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<f64> {
        let sun = arr(py, sun_inertial, "sun_inertial")?;
        let attitude = arr(py, attitude, "attitude")?;
        match self::position(py, position)? {
            Some(p) => checked(self.inner.noiseless_biased_measurement_at(sun, attitude, p)),
            None => Ok(self.inner.noiseless_biased_measurement(sun, attitude)),
        }
    }
    /// Return the photocell output with noise only for an inertial Sun vector.
    #[pyo3(signature=(sun_inertial, attitude, position=None))]
    fn noisy_biasfree_measurement(
        &self,
        py: Python<'_>,
        sun_inertial: &Bound<'_, PyAny>,
        attitude: &Bound<'_, PyAny>,
        position: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<f64> {
        let sun = arr(py, sun_inertial, "sun_inertial")?;
        let attitude = arr(py, attitude, "attitude")?;
        match self::position(py, position)? {
            Some(p) => checked(self.inner.noisy_biasfree_measurement_at(sun, attitude, p)),
            None => Ok(self.inner.noisy_biasfree_measurement(sun, attitude)),
        }
    }
    /// Return the photocell output with noise and bias for an inertial Sun vector.
    #[pyo3(signature=(sun_inertial, attitude, position=None))]
    fn noisy_biased_measurement(
        &self,
        py: Python<'_>,
        sun_inertial: &Bound<'_, PyAny>,
        attitude: &Bound<'_, PyAny>,
        position: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<f64> {
        let sun = arr(py, sun_inertial, "sun_inertial")?;
        let attitude = arr(py, attitude, "attitude")?;
        match self::position(py, position)? {
            Some(p) => checked(self.inner.noisy_biased_measurement_at(sun, attitude, p)),
            None => Ok(self.inner.noisy_biased_measurement(sun, attitude)),
        }
    }
    /// Return the measurement Jacobian with respect to the sensor bias.
    fn jacobian_bias(&self) -> f64 {
        self.inner.jacobian_bias()
    }
    /// Return the measurement Jacobian for the attitude error quaternion vector part.
    #[pyo3(signature=(sun_inertial, attitude, delta_quaternion, position=None))]
    fn jacobian_relative_quaternion(
        &self,
        py: Python<'_>,
        sun_inertial: &Bound<'_, PyAny>,
        attitude: &Bound<'_, PyAny>,
        delta_quaternion: &Bound<'_, PyAny>,
        position: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        let sun = arr(py, sun_inertial, "sun_inertial")?;
        let attitude = arr(py, attitude, "attitude")?;
        let delta = arr(py, delta_quaternion, "delta_quaternion")?;
        let row = match self::position(py, position)? {
            Some(p) => checked(
                self.inner
                    .jacobian_relative_quaternion_at(sun, attitude, delta, p),
            )?,
            None => self
                .inner
                .jacobian_relative_quaternion(sun, attitude, delta),
        };
        out(py, row)
    }
    /// Return the measurement Jacobian for a body attitude error in MRPs.
    #[pyo3(signature=(sun_inertial, attitude, delta_mrp, position=None))]
    fn jacobian_relative_mrp(
        &self,
        py: Python<'_>,
        sun_inertial: &Bound<'_, PyAny>,
        attitude: &Bound<'_, PyAny>,
        delta_mrp: &Bound<'_, PyAny>,
        position: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        let sun = arr(py, sun_inertial, "sun_inertial")?;
        let attitude = arr(py, attitude, "attitude")?;
        let delta = arr(py, delta_mrp, "delta_mrp")?;
        let row = match self::position(py, position)? {
            Some(p) => checked(self.inner.jacobian_relative_mrp_at(sun, attitude, delta, p))?,
            None => self.inner.jacobian_relative_mrp(sun, attitude, delta),
        };
        out(py, row)
    }
    /// Return the measurement Jacobian for a body rotation vector (rad).
    #[pyo3(signature=(sun_inertial, attitude, delta_angle, position=None))]
    fn jacobian_relative_angle_vector(
        &self,
        py: Python<'_>,
        sun_inertial: &Bound<'_, PyAny>,
        attitude: &Bound<'_, PyAny>,
        delta_angle: &Bound<'_, PyAny>,
        position: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        let sun = arr(py, sun_inertial, "sun_inertial")?;
        let attitude = arr(py, attitude, "attitude")?;
        let delta = arr(py, delta_angle, "delta_angle")?;
        let row = match self::position(py, position)? {
            Some(p) => checked(
                self.inner
                    .jacobian_relative_angle_vector_at(sun, attitude, delta, p),
            )?,
            None => self
                .inner
                .jacobian_relative_angle_vector(sun, attitude, delta),
        };
        out(py, row)
    }
    /// Check sensor enablement and any applicable visibility limits.
    #[pyo3(signature=(sun_inertial,attitude,sun_visible=true))]
    fn availability(
        &self,
        py: Python<'_>,
        sun_inertial: &Bound<'_, PyAny>,
        attitude: &Bound<'_, PyAny>,
        sun_visible: bool,
    ) -> PyResult<bool> {
        Ok(self.inner.availability(
            arr(py, sun_inertial, "sun_inertial")?,
            arr(py, attitude, "attitude")?,
            sun_visible,
        ))
    }
    /// Return the Fisher information matrix for the body attitude error.
    #[pyo3(signature=(sun_inertial,attitude,sun_visible=true))]
    fn fisher_information_matrix(
        &self,
        py: Python<'_>,
        sun_inertial: &Bound<'_, PyAny>,
        attitude: &Bound<'_, PyAny>,
        sun_visible: bool,
    ) -> PyResult<Py<PyAny>> {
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
