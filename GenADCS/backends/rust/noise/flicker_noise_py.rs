use super::noise_py::no_standalone_sampling;
/// Parameters of 1/f flicker (pink) noise. This is a parameter object: apply raises
/// NotImplementedError.
///
/// Create the parameters with the characteristic noise amplitude.
#[pyclass(name = "FlickerNoise")]
pub struct PyFlickerNoise {
    inner: FlickerNoise,
}

#[pymethods]
impl PyFlickerNoise {
    #[new]
    fn new(amplitude: f64) -> Self {
        Self {
            inner: FlickerNoise::new(amplitude),
        }
    }

    #[getter]
    fn amplitude(&self) -> f64 {
        self.inner.amplitude
    }

    #[setter]
    fn set_amplitude(&mut self, amplitude: f64) {
        self.inner.amplitude = amplitude;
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
        Err(no_standalone_sampling("FlickerNoise"))
    }
}
use super::flicker_noise::FlickerNoise;
use pyo3::prelude::*;
