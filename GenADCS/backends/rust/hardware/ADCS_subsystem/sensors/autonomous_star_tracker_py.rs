use super::sensor_py::bind_inputs;
use super::AutonomousStarTracker;
use pyo3::types::{PyDict, PyTuple};
use pyo3::{exceptions::PyValueError, prelude::*, IntoPyObjectExt};

fn floats(py: Python<'_>, x: &Bound<'_, PyAny>) -> PyResult<Vec<f64>> {
    py.import("numpy")?
        .call_method1("asarray", (x, "float64"))?
        .call_method0("ravel")?
        .extract()
}
fn arr<const N: usize>(py: Python<'_>, x: &Bound<'_, PyAny>, name: &str) -> PyResult<[f64; N]> {
    floats(py, x)?
        .try_into()
        .map_err(|_| PyValueError::new_err(format!("{name} must have {N} values")))
}
fn result<'py>(py: Python<'py>, x: impl IntoPyObject<'py, Target = PyAny>) -> PyResult<Py<PyAny>> {
    Ok(py.import("numpy")?.call_method1("asarray", (x,))?.unbind())
}

/// Scalar-first quaternion from inertial to tracker axes.
///
/// Position is in body-frame metres. The scalar-first quaternions orientation and misalignment
/// map body axes to sensor axes in that order. Angles are in radians. The Sun exclusion uses
/// fov_half_angle (default pi/6). The star count uses star_fov_half_angle. Supply noise as a 3
/// x 3 rotation-vector covariance in rad^2. The tracker ignores a constant bias.
#[pyclass(name = "AutonomousStarTracker")]
pub struct PyAutonomousStarTracker {
    inner: AutonomousStarTracker,
    /// The catalogue object given at construction, returned unchanged.
    star_catalogue: Option<Py<PyAny>>,
}
#[pymethods]
impl PyAutonomousStarTracker {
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
    #[pyo3(signature=(position,orientation,misalignment,saturation_value,noise,bias,fov_half_angle=None,estimate_bias=false,earth_limb_margin=0.0,*,min_stars=0,star_fov_half_angle=0.17453292519943295,star_catalogue=None,moon_exclusion_half_angle=0.0))]
    fn new(
        py: Python<'_>,
        position: &Bound<'_, PyAny>,
        orientation: &Bound<'_, PyAny>,
        misalignment: &Bound<'_, PyAny>,
        saturation_value: f64,
        noise: &Bound<'_, PyAny>,
        bias: &Bound<'_, PyAny>,
        fov_half_angle: Option<f64>,
        estimate_bias: bool,
        earth_limb_margin: f64,
        min_stars: i64,
        star_fov_half_angle: f64,
        star_catalogue: Option<&Bound<'_, PyAny>>,
        moon_exclusion_half_angle: f64,
    ) -> PyResult<Self> {
        if min_stars < 0 {
            return Err(PyValueError::new_err(
                "min_stars must be a nonnegative integer",
            ));
        }
        let star_catalogue = star_catalogue.filter(|c| !c.is_none());
        let native = star_catalogue
            .map(|c| star_catalogue_native::star_catalogue_from_py(py, c).map(std::sync::Arc::new))
            .transpose()?;
        let noise: Vec<Vec<f64>> = py
            .import("numpy")?
            .call_method1("asarray", (noise, "float64"))?
            .call_method0("tolist")?
            .extract()?;
        // The tracker applies no bias: a model it would ignore is an error, a
        // constant vector is stored and ignored as before.
        let model = bias.hasattr("std_bias")?;
        if model && bias.is_truthy()? {
            return Err(PyValueError::new_err(
                "AutonomousStarTracker applies no bias and cannot take a bias model",
            ));
        }
        let mut inner = AutonomousStarTracker::new(
            &arr::<3>(py, position, "position")?,
            &arr::<4>(py, orientation, "orientation")?,
            &arr::<4>(py, misalignment, "misalignment")?,
            saturation_value,
            &noise,
            &if model {
                [0.0; 3]
            } else {
                arr::<3>(py, bias, "bias")?
            },
            fov_half_angle.unwrap_or(std::f64::consts::PI / 6.0),
        )
        .map_err(PyValueError::new_err)?
        .with_earth_limb_margin(earth_limb_margin)
        .map_err(PyValueError::new_err)?;
        inner.sensor.estimate_bias = estimate_bias;
        inner
            .set_star_gates(
                min_stars as usize,
                star_fov_half_angle,
                native,
                moon_exclusion_half_angle,
            )
            .map_err(PyValueError::new_err)?;
        Ok(Self {
            inner,
            star_catalogue: star_catalogue.map(|c| c.clone().unbind()),
        })
    }
    #[getter]
    fn position(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        result(py, self.inner.sensor.position.to_vec())
    }
    #[getter]
    fn orientation(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        result(py, self.inner.sensor.orientation.to_vec())
    }
    #[getter]
    fn misalignment(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        result(py, self.inner.sensor.misalignment.to_vec())
    }
    #[getter]
    fn noise(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        result(py, self.inner.sensor.noise.to_vec())
    }
    #[getter]
    fn noise_cholesky(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        result(py, self.inner.noise_cholesky.to_vec())
    }
    #[getter]
    fn bias(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        result(py, self.inner.sensor.bias.to_vec())
    }
    #[getter]
    fn saturation_value(&self) -> f64 {
        self.inner.sensor.saturation_value
    }
    #[getter]
    fn earth_limb_margin(&self) -> f64 {
        self.inner.earth_limb_margin
    }
    #[getter]
    fn fov_half_angle(&self) -> f64 {
        self.inner.fov_half_angle
    }
    #[setter]
    fn set_fov_half_angle(&mut self, x: f64) -> PyResult<()> {
        if !x.is_finite() || x <= 0. || x > std::f64::consts::PI {
            return Err(PyValueError::new_err("fov_half_angle must be in (0, pi]"));
        }
        self.inner.fov_half_angle = x;
        Ok(())
    }
    #[getter]
    fn min_stars(&self) -> usize {
        self.inner.min_stars
    }
    #[getter]
    fn star_fov_half_angle(&self) -> f64 {
        self.inner.star_fov_half_angle
    }
    #[getter]
    fn moon_exclusion_half_angle(&self) -> f64 {
        self.inner.moon_exclusion_half_angle
    }
    #[getter]
    fn use_environment_catalogue(&self) -> bool {
        self.inner.min_stars > 0 && self.star_catalogue.is_none()
    }
    #[getter]
    fn star_catalogue(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        if let Some(c) = &self.star_catalogue {
            return Ok(c.clone_ref(py));
        }
        if self.inner.star_catalogue.is_none() {
            return Ok(py.None());
        }
        // The default catalogue chosen for min_stars > 0.
        Ok(py
            .import("GenADCS.backends.rust.environment.star_catalogue")?
            .getattr("StarCatalogue")?
            .call_method0("default")?
            .into_py_any(py)?)
    }
    #[getter]
    fn enabled(&self) -> bool {
        self.inner.sensor.enabled
    }
    #[setter]
    fn set_enabled(&mut self, x: bool) {
        self.inner.sensor.enabled = x
    }
    #[getter]
    fn estimate_bias(&self) -> bool {
        self.inner.sensor.estimate_bias
    }
    #[setter]
    fn set_estimate_bias(&mut self, x: bool) {
        self.inner.sensor.estimate_bias = x
    }
    /// Return the inertial-to-tracker quaternion (scalar first) without noise.
    fn noiseless_biasfree_measurement(
        &self,
        py: Python<'_>,
        attitude: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        result(
            py,
            self.inner
                .noiseless_biasfree_measurement(arr(py, attitude, "attitude")?),
        )
    }
    /// Return the inertial-to-tracker quaternion (scalar first) without noise.
    fn noiseless_biased_measurement(
        &self,
        py: Python<'_>,
        attitude: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        result(
            py,
            self.inner
                .noiseless_biased_measurement(arr(py, attitude, "attitude")?),
        )
    }
    /// Return the inertial-to-tracker quaternion (scalar first) with noise.
    fn noisy_biasfree_measurement(
        &self,
        py: Python<'_>,
        attitude: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        result(
            py,
            self.inner
                .noisy_biasfree_measurement(arr(py, attitude, "attitude")?),
        )
    }
    /// Return the inertial-to-tracker quaternion (scalar first) with noise.
    fn noisy_biased_measurement(
        &self,
        py: Python<'_>,
        attitude: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        result(
            py,
            self.inner
                .noisy_biased_measurement(arr(py, attitude, "attitude")?),
        )
    }
    /// Return the residual of the measured attitude relative to the estimate.
    ///
    /// Also accepts `measured` for `measured_attitude`, `estimated` for `estimated_attitude`.
    #[pyo3(signature = (*args, **kwargs), text_signature = "($self, /, measured_attitude, estimated_attitude)")]
    fn residual(
        &self,
        py: Python<'_>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Py<PyAny>> {
        let [measured, estimated] = bind_inputs(
            args,
            kwargs,
            [
                ("measured_attitude", "measured"),
                ("estimated_attitude", "estimated"),
            ],
        )?;
        result(
            py,
            self.inner.residual(
                arr(py, &measured, "measured attitude")?,
                arr(py, &estimated, "estimated attitude")?,
            ),
        )
    }
    /// Return the measurement Jacobian for the attitude error quaternion vector part.
    fn jacobian_relative_quaternion(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        result(py, self.inner.jacobian_relative_quaternion().to_vec())
    }
    /// Return the measurement Jacobian for a body attitude error in MRPs.
    ///
    /// Also accepts `d` for `delta_mrp`.
    #[pyo3(signature = (*args, **kwargs), text_signature = "($self, /, delta_mrp)")]
    fn jacobian_relative_mrp(
        &self,
        py: Python<'_>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Py<PyAny>> {
        let [d] = bind_inputs(args, kwargs, [("delta_mrp", "d")])?;
        result(
            py,
            self.inner
                .jacobian_relative_mrp(arr(py, &d, "delta MRP")?)
                .to_vec(),
        )
    }
    /// Return the measurement Jacobian for a body rotation vector (rad).
    ///
    /// Also accepts `d` for `delta_angle`.
    #[pyo3(signature = (*args, **kwargs), text_signature = "($self, /, delta_angle)")]
    fn jacobian_relative_angle_vector(
        &self,
        py: Python<'_>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Py<PyAny>> {
        let [d] = bind_inputs(args, kwargs, [("delta_angle", "d")])?;
        result(
            py,
            self.inner
                .jacobian_relative_angle_vector(arr(py, &d, "delta angle")?)
                .to_vec(),
        )
    }
    /// Check sensor enablement and any applicable visibility limits.
    #[pyo3(signature=(attitude=None,earth_inertial=None,sun_inertial=None,moon_inertial=None,position=None,earth_radius=crate::earth_constants::EARTH_EQUATORIAL_RADIUS_M))]
    fn availability(
        &self,
        py: Python<'_>,
        attitude: Option<&Bound<'_, PyAny>>,
        earth_inertial: Option<&Bound<'_, PyAny>>,
        sun_inertial: Option<&Bound<'_, PyAny>>,
        moon_inertial: Option<&Bound<'_, PyAny>>,
        position: Option<&Bound<'_, PyAny>>,
        earth_radius: f64,
    ) -> PyResult<bool> {
        Ok(self.inner.availability_with_stars(
            attitude.map(|x| arr(py, x, "attitude")).transpose()?,
            earth_inertial
                .map(|x| arr(py, x, "earth direction"))
                .transpose()?,
            sun_inertial
                .map(|x| arr(py, x, "sun direction"))
                .transpose()?,
            moon_inertial
                .map(|x| arr(py, x, "moon direction"))
                .transpose()?,
            position.map(|x| arr(py, x, "position")).transpose()?,
            earth_radius,
        ))
    }
    /// Return the Fisher information matrix for the body attitude error.
    fn fisher_information_matrix(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        result(py, self.inner.fisher_information_matrix().to_vec())
    }
}
