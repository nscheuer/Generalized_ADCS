use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use super::{bias_py::PyBias, fixed_bias::FixedBias as NativeFixedBias};

/// Constant additive sensor bias.
///
/// Create a constant bias of value, in sensor output units. A sensor repeats it on every axis.
#[pyclass(name = "FixedBias", extends = PyBias)]
pub struct FixedBias {
    inner: NativeFixedBias,
}

#[pymethods]
impl FixedBias {
    #[new]
    fn new(value: f64) -> PyResult<(Self, PyBias)> {
        let inner = NativeFixedBias::new(value).map_err(PyValueError::new_err)?;
        Ok((
            Self { inner },
            PyBias {
                inner: inner.to_bias(1),
            },
        ))
    }
    #[getter]
    fn value(&self) -> f64 {
        self.inner.value
    }
    #[setter]
    fn set_value(mut self_: PyRefMut<'_, Self>, value: f64) -> PyResult<()> {
        self_.inner = NativeFixedBias::new(value).map_err(PyValueError::new_err)?;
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
