use super::noise_py::no_standalone_sampling;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use super::uniform_noise::UniformNoise as NativeUniformNoise;

/// Parameters of uniform noise on the closed interval from lower to upper. This is a parameter
/// object: apply raises NotImplementedError.
///
/// Create the parameters. Raises ValueError when a bound is not finite or lower is greater than
/// upper.
#[pyclass(name = "UniformNoise")]
pub struct UniformNoise {
    inner: NativeUniformNoise,
}

#[pymethods]
impl UniformNoise {
    #[new]
    fn new(lower: f64, upper: f64) -> PyResult<Self> {
        Ok(Self {
            inner: NativeUniformNoise::new(lower, upper).map_err(PyValueError::new_err)?,
        })
    }

    #[getter]
    fn lower(&self) -> f64 {
        self.inner.lower
    }

    #[setter]
    fn set_lower(&mut self, lower: f64) -> PyResult<()> {
        self.inner =
            NativeUniformNoise::new(lower, self.inner.upper).map_err(PyValueError::new_err)?;
        Ok(())
    }

    #[getter]
    fn upper(&self) -> f64 {
        self.inner.upper
    }

    #[setter]
    fn set_upper(&mut self, upper: f64) -> PyResult<()> {
        self.inner =
            NativeUniformNoise::new(self.inner.lower, upper).map_err(PyValueError::new_err)?;
        Ok(())
    }

    /// Parameter object only: raises ``NotImplementedError`` like Python.
    #[pyo3(signature=(value, dt, rng=None))]
    fn apply(
        &self,
        value: &Bound<'_, PyAny>,
        dt: f64,
        rng: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        let _ = (value, dt, rng);
        Err(no_standalone_sampling("UniformNoise"))
    }
}
