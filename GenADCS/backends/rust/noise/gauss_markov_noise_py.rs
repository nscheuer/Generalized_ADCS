use super::noise_py::no_standalone_sampling;
/// Parameters of first-order Gauss-Markov (exponentially correlated) noise. This is a parameter
/// object: apply raises NotImplementedError.
///
/// Create the parameters with the steady-state standard_deviation and the correlation_time in s.
#[pyclass(name = "GaussMarkovNoise")]
pub struct PyGaussMarkovNoise {
    inner: GaussMarkovNoise,
}

#[pymethods]
impl PyGaussMarkovNoise {
    #[new]
    fn new(standard_deviation: f64, correlation_time: f64) -> Self {
        Self {
            inner: GaussMarkovNoise::new(standard_deviation, correlation_time),
        }
    }

    #[getter]
    fn standard_deviation(&self) -> f64 {
        self.inner.standard_deviation
    }

    #[setter]
    fn set_standard_deviation(&mut self, value: f64) {
        self.inner.standard_deviation = value;
    }

    #[getter]
    fn correlation_time(&self) -> f64 {
        self.inner.correlation_time
    }

    #[setter]
    fn set_correlation_time(&mut self, value: f64) {
        self.inner.correlation_time = value;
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
        Err(no_standalone_sampling("GaussMarkovNoise"))
    }
}
use super::gauss_markov_noise::GaussMarkovNoise;
use pyo3::prelude::*;
