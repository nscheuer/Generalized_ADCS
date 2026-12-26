use super::gaussian_white_noise::GaussianWhiteNoise as NativeGaussianWhiteNoise;
use super::noise_py::parse_seed;
use pyo3::{exceptions::PyValueError, prelude::*};

/// Independent zero-mean Gaussian white noise with one standard deviation for every component.
///
/// Create the model with standard_deviation in the units of the value it is added to. Raises
/// ValueError when it is negative or not finite.
#[pyclass(name = "GaussianWhiteNoise")]
pub struct GaussianWhiteNoise {
    inner: NativeGaussianWhiteNoise,
}
#[pymethods]
impl GaussianWhiteNoise {
    #[new]
    fn new(standard_deviation: f64) -> PyResult<Self> {
        Ok(Self {
            inner: NativeGaussianWhiteNoise::new(standard_deviation)
                .map_err(PyValueError::new_err)?,
        })
    }
    /// The seed of this object's draws, zero by default. Setting it restarts them.
    #[getter]
    fn seed(&self) -> u64 {
        self.inner.seed
    }
    #[setter]
    fn set_seed(&mut self, seed: &Bound<'_, PyAny>) -> PyResult<()> {
        self.inner.set_seed(parse_seed(seed)?);
        Ok(())
    }
    #[getter]
    fn standard_deviation(&self) -> f64 {
        self.inner.standard_deviation
    }
    #[setter]
    fn set_standard_deviation(&mut self, value: f64) -> PyResult<()> {
        // Keep the seed and draw position; only the scale changes.
        self.inner.standard_deviation = NativeGaussianWhiteNoise::new(value)
            .map_err(PyValueError::new_err)?
            .standard_deviation;
        Ok(())
    }
    /// Return value, flattened to a vector, plus independent Gaussian noise with the standard
    /// deviation of the model. rng is an optional NumPy generator for the standard normal draw;
    /// None uses the seeded sequence of the model. dt is not used.
    #[pyo3(signature=(value,dt,rng=None))]
    fn apply(
        &mut self,
        py: Python<'_>,
        value: &Bound<'_, PyAny>,
        dt: f64,
        rng: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        let values: Vec<f64> = py
            .import("numpy")?
            .call_method1("asarray", (value, "float64"))?
            .call_method0("ravel")?
            .extract()?;
        let out = if let Some(rng) = rng {
            let z: Vec<f64> = rng
                .call_method1("standard_normal", (values.len(),))?
                .extract()?;
            self.inner
                .apply_with_draw(&values, &z)
                .map_err(PyValueError::new_err)?
        } else {
            self.inner.apply(&values, dt)
        };
        Ok(py.import("numpy")?.call_method1("asarray", (out,))?.into())
    }
}
