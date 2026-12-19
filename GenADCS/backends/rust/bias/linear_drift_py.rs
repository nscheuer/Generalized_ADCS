use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use super::{bias_py::PyBias, linear_drift::LinearDrift as NativeLinearDrift};

/// Additive sensor bias that grows linearly with time.
///
/// Create a bias that starts at initial_value and grows by rate per second, in sensor output units.
/// A sensor repeats it on every axis.
#[pyclass(name = "LinearDrift", extends = PyBias)]
pub struct LinearDrift {
    inner: NativeLinearDrift,
}

#[pymethods]
impl LinearDrift {
    #[new]
    #[pyo3(signature = (rate, initial_value=0.0))]
    fn new(rate: f64, initial_value: f64) -> PyResult<(Self, PyBias)> {
        let inner = NativeLinearDrift::new(rate, initial_value).map_err(PyValueError::new_err)?;
        Ok((
            Self { inner },
            PyBias {
                inner: inner.to_bias(1),
            },
        ))
    }
    #[getter]
    fn rate(&self) -> f64 {
        self.inner.rate
    }
    #[setter]
    fn set_rate(mut self_: PyRefMut<'_, Self>, value: f64) -> PyResult<()> {
        self_.inner = NativeLinearDrift::new(value, self_.inner.initial_value)
            .map_err(PyValueError::new_err)?;
        let model = self_.inner.to_bias(1);
        self_.as_mut().inner = model;
        Ok(())
    }
    #[getter]
    fn initial_value(&self) -> f64 {
        self.inner.initial_value
    }
    #[setter]
    fn set_initial_value(mut self_: PyRefMut<'_, Self>, value: f64) -> PyResult<()> {
        self_.inner =
            NativeLinearDrift::new(self_.inner.rate, value).map_err(PyValueError::new_err)?;
        let model = self_.inner.to_bias(1);
        self_.as_mut().inner = model;
        Ok(())
    }

    /// Return the biased measurement (1 + scale_factor_error) times value plus the current bias.
    /// The single bias of this model is shared by all entries of value, which may have any shape.
    /// dt and rng are not used.
    #[pyo3(signature = (value, dt, rng=None))]
    fn apply(
        slf: PyRef<'_, Self>,
        py: Python<'_>,
        value: &PyAny,
        dt: f64,
        rng: Option<&PyAny>,
    ) -> PyResult<PyObject> {
        let _ = (dt, rng);
        slf.as_ref().apply_named(py, value)
    }
}
