use super::gaussian_white_noise::GaussianWhiteNoise as NativeGaussianWhiteNoise;
use super::noise_py::OwnStream;
use pyo3::{exceptions::PyValueError, prelude::*};

#[pyclass(name = "GaussianWhiteNoise")]
pub struct GaussianWhiteNoise {
    inner: NativeGaussianWhiteNoise,
    own_stream: OwnStream,
}
#[pymethods]
impl GaussianWhiteNoise {
    #[new]
    fn new(standard_deviation: f64) -> PyResult<Self> {
        Ok(Self {
            inner: NativeGaussianWhiteNoise::new(standard_deviation)
                .map_err(PyValueError::new_err)?,
            own_stream: OwnStream::default(),
        })
    }
    /// Give this object its own repeatable draws. Setting the seed restarts them.
    #[getter]
    fn seed(&self) -> Option<u64> {
        self.own_stream.seed()
    }
    #[setter]
    fn set_seed(&mut self, seed: Option<&PyAny>) -> PyResult<()> {
        self.own_stream.set_seed(seed)
    }
    #[getter]
    fn standard_deviation(&self) -> f64 {
        self.inner.standard_deviation
    }
    #[setter]
    fn set_standard_deviation(&mut self, value: f64) -> PyResult<()> {
        self.inner = NativeGaussianWhiteNoise::new(value).map_err(PyValueError::new_err)?;
        Ok(())
    }
    #[pyo3(signature=(value,dt,rng=None))]
    fn apply(
        &mut self,
        py: Python<'_>,
        value: &PyAny,
        dt: f64,
        rng: Option<&PyAny>,
    ) -> PyResult<PyObject> {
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
        } else if let Some(z) = self.own_stream.next(values.len()) {
            self.inner
                .apply_with_draw(&values, &z)
                .map_err(PyValueError::new_err)?
        } else {
            self.inner.apply(&values, dt)
        };
        Ok(py.import("numpy")?.call_method1("asarray", (out,))?.into())
    }
}
