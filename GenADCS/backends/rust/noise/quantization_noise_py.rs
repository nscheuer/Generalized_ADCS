use super::noise_py::no_standalone_sampling;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use super::quantization_noise::QuantizationNoise as NativeQuantizationNoise;

/// Parameters of quantization noise. This is a parameter object: apply raises NotImplementedError.
///
/// Create the parameters with the quantization step_size. Raises ValueError when it is negative or
/// not finite.
#[pyclass(name = "QuantizationNoise")]
pub struct QuantizationNoise {
    inner: NativeQuantizationNoise,
}

#[pymethods]
impl QuantizationNoise {
    #[new]
    fn new(step_size: f64) -> PyResult<Self> {
        Ok(Self {
            inner: NativeQuantizationNoise::new(step_size).map_err(PyValueError::new_err)?,
        })
    }

    #[getter]
    fn step_size(&self) -> f64 {
        self.inner.step_size
    }

    #[setter]
    fn set_step_size(&mut self, step_size: f64) -> PyResult<()> {
        self.inner = NativeQuantizationNoise::new(step_size).map_err(PyValueError::new_err)?;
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
        Err(no_standalone_sampling("QuantizationNoise"))
    }
}
