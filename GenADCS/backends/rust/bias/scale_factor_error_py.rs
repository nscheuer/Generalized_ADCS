use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use super::{bias_py::PyBias, scale_factor_error::ScaleFactorError as NativeScaleFactorError};

/// Fractional gain error of a sensor: the sensor reads (1 + fraction) times the ideal value.
///
/// Create the gain error. A fraction of 0.01 is a gain error of 1 percent.
#[pyclass(name = "ScaleFactorError", extends = PyBias)]
pub struct ScaleFactorError {
    inner: NativeScaleFactorError,
}

#[pymethods]
impl ScaleFactorError {
    #[new]
    fn new(fraction: f64) -> PyResult<(Self, PyBias)> {
        let inner = NativeScaleFactorError::new(fraction).map_err(PyValueError::new_err)?;
        Ok((
            Self { inner },
            PyBias {
                inner: inner.to_bias(1),
            },
        ))
    }
    #[getter]
    fn fraction(&self) -> f64 {
        self.inner.fraction
    }
    #[setter]
    fn set_fraction(mut self_: PyRefMut<'_, Self>, value: f64) -> PyResult<()> {
        self_.inner = NativeScaleFactorError::new(value).map_err(PyValueError::new_err)?;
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
