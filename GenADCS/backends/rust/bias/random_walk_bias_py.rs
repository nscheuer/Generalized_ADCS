use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use super::{bias_py::PyBias, random_walk_bias::RandomWalkBias as NativeRandomWalkBias};

#[pyclass(name = "RandomWalkBias", extends = PyBias)]
pub struct RandomWalkBias {
    inner: NativeRandomWalkBias,
}

#[pymethods]
impl RandomWalkBias {
    #[new]
    #[pyo3(signature = (standard_deviation, initial_value=0.0))]
    fn new(standard_deviation: f64, initial_value: f64) -> PyResult<(Self, PyBias)> {
        let inner = NativeRandomWalkBias::new(standard_deviation, initial_value)
            .map_err(PyValueError::new_err)?;
        Ok((
            Self { inner },
            PyBias {
                inner: inner.to_bias(1),
            },
        ))
    }
    #[getter]
    fn standard_deviation(&self) -> f64 {
        self.inner.standard_deviation
    }
    #[setter]
    fn set_standard_deviation(mut self_: PyRefMut<'_, Self>, value: f64) -> PyResult<()> {
        self_.inner = NativeRandomWalkBias::new(value, self_.inner.initial_value)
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
        self_.inner = NativeRandomWalkBias::new(self_.inner.standard_deviation, value)
            .map_err(PyValueError::new_err)?;
        let model = self_.inner.to_bias(1);
        self_.as_mut().inner = model;
        Ok(())
    }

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
