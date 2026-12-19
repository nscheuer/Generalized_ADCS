//! PyO3 adapter for the Python-independent bias implementation.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyTuple;

use crate::bias::{Bias as CoreBias, BIAS_STREAM};

fn numpy_array(py: Python<'_>, values: &[f64], shape: &[usize]) -> PyResult<PyObject> {
    let numpy = py.import("numpy")?;
    let array = numpy.call_method1("asarray", (values.to_vec(),))?;
    let shape = PyTuple::new(py, shape);
    Ok(array.call_method1("reshape", (shape,))?.into())
}

fn array_values(py: Python<'_>, value: &PyAny) -> PyResult<(Vec<f64>, Vec<usize>)> {
    let numpy = py.import("numpy")?;
    let array = numpy.call_method1("atleast_1d", (value,))?;
    let array = numpy.call_method1("asarray", (array, "float64"))?;
    let shape = array.getattr("shape")?.extract::<Vec<usize>>()?;
    let values = array
        .call_method0("ravel")?
        .call_method0("tolist")?
        .extract::<Vec<f64>>()?;
    Ok((values, shape))
}

fn broadcast_arrays(
    py: Python<'_>,
    values: &[&PyAny],
    vector_only: bool,
) -> PyResult<(Vec<Vec<f64>>, Vec<usize>)> {
    let numpy = py.import("numpy")?;
    let normalized: Vec<PyObject> = values
        .iter()
        .map(|value| numpy.call_method1("atleast_1d", (*value,)).map(Into::into))
        .collect::<PyResult<_>>()?;
    if vector_only {
        for value in &normalized {
            if value.as_ref(py).getattr("ndim")?.extract::<usize>()? > 1 {
                return Err(PyValueError::new_err(
                    "bias parameters must be scalar or one-dimensional",
                ));
            }
        }
    }
    let tuple = PyTuple::new(py, normalized.iter().map(|value| value.as_ref(py)));
    let arrays = numpy.getattr("broadcast_arrays")?.call1(tuple)?;
    let mut output = Vec::with_capacity(values.len());
    let mut output_shape = Vec::new();
    for index in 0..values.len() {
        let array = arrays.get_item(index)?;
        if index == 0 {
            output_shape = array.getattr("shape")?.extract::<Vec<usize>>()?;
        }
        output.push(
            array
                .call_method0("ravel")?
                .call_method0("tolist")?
                .extract::<Vec<f64>>()?,
        );
    }
    Ok((output, output_shape))
}

fn core_error(error: String) -> PyErr {
    PyValueError::new_err(error)
}

/// Sensor bias model with an initial value, a linear drift, a bounded random walk and a
/// scale-factor error. A sensor that owns the model reads (1 + scale_factor_error) times the ideal
/// value plus the current bias.
///
/// Create a bias model; every parameter is a scalar or a vector in sensor output units. bias is the
/// initial value, std_bias the random-walk diffusion rate per square root of a second, bounds the
/// (lower, upper) clip limits of the bias and drift_rate the linear drift per second.
/// scale_factor_error is the fractional gain error and must be greater than -1.
#[pyclass(name = "Bias", subclass)]
pub struct PyBias {
    pub(super) inner: CoreBias,
}

impl PyBias {
    // Named scalar models have always accepted a vector or matrix in Rust.
    // Read the state updated by advance(), sharing one bias across its entries.
    pub(super) fn apply_named(&self, py: Python<'_>, value: &PyAny) -> PyResult<PyObject> {
        let (values, shape) = array_values(py, value)?;
        if values.is_empty() {
            return numpy_array(py, &values, &shape);
        }
        let result = if values.len() == self.inner.bias.len() {
            self.inner.apply(&values)
        } else {
            self.inner
                .broadcast_to(values.len(), "measurement")
                .and_then(|model| model.apply(&values))
        };
        numpy_array(py, &result.map_err(core_error)?, &shape)
    }
}

#[pymethods]
impl PyBias {
    #[new]
    #[pyo3(signature = (bias=None, std_bias=None, bounds=None, *, drift_rate=None, scale_factor_error=None))]
    fn new(
        py: Python<'_>,
        bias: Option<PyObject>,
        std_bias: Option<PyObject>,
        bounds: Option<PyObject>,
        drift_rate: Option<PyObject>,
        scale_factor_error: Option<PyObject>,
    ) -> PyResult<Self> {
        let zero = 0.0_f64.into_py(py);
        let bias = bias.unwrap_or_else(|| zero.clone_ref(py));
        let std_bias = std_bias.unwrap_or_else(|| zero.clone_ref(py));
        let drift_rate = drift_rate.unwrap_or_else(|| zero.clone_ref(py));
        let scale_factor_error = scale_factor_error.unwrap_or_else(|| zero.clone_ref(py));
        let (lower, upper) = match bounds {
            Some(bounds) => bounds.as_ref(py).extract::<(PyObject, PyObject)>()?,
            None => (f64::NEG_INFINITY.into_py(py), f64::INFINITY.into_py(py)),
        };
        let (arrays, shape) = broadcast_arrays(
            py,
            &[
                bias.as_ref(py),
                std_bias.as_ref(py),
                lower.as_ref(py),
                upper.as_ref(py),
                drift_rate.as_ref(py),
                scale_factor_error.as_ref(py),
            ],
            true,
        )?;
        let mut arrays = arrays.into_iter();
        let inner = CoreBias::new(
            arrays.next().unwrap(),
            arrays.next().unwrap(),
            arrays.next().unwrap(),
            arrays.next().unwrap(),
            shape,
        )
        .and_then(|model| model.with_drift_rate(arrays.next().unwrap()))
        .and_then(|model| model.with_scale_factor_error(arrays.next().unwrap()))
        .map_err(core_error)?;
        Ok(Self { inner })
    }

    #[getter(bias)]
    fn bias_value(&self, py: Python<'_>) -> PyResult<PyObject> {
        numpy_array(py, &self.inner.bias, &self.inner.shape)
    }

    #[setter]
    fn set_bias(&mut self, py: Python<'_>, value: &PyAny) -> PyResult<()> {
        let (values, shape) = array_values(py, value)?;
        if values.len() != self.inner.bias.len() {
            return Err(PyValueError::new_err(
                "bias must keep the same number of values",
            ));
        }
        self.inner.bias = values;
        self.inner.shape = shape;
        Ok(())
    }

    #[getter]
    fn std_bias(&self, py: Python<'_>) -> PyResult<PyObject> {
        numpy_array(py, &self.inner.std_bias, &self.inner.shape)
    }

    #[setter]
    fn set_std_bias(&mut self, py: Python<'_>, value: &PyAny) -> PyResult<()> {
        let (values, shape) = array_values(py, value)?;
        if values.len() != self.inner.std_bias.len() {
            return Err(PyValueError::new_err(
                "std_bias must keep the same number of values",
            ));
        }
        self.inner.std_bias = values;
        self.inner.shape = shape;
        Ok(())
    }

    #[getter]
    fn estimated_std_bias(&self, py: Python<'_>) -> PyResult<PyObject> {
        numpy_array(py, &self.inner.estimated_std_bias, &self.inner.shape)
    }

    #[setter]
    fn set_estimated_std_bias(&mut self, py: Python<'_>, value: &PyAny) -> PyResult<()> {
        let (values, shape) = array_values(py, value)?;
        if values.len() != self.inner.estimated_std_bias.len() {
            return Err(PyValueError::new_err(
                "estimated_std_bias must keep the same number of values",
            ));
        }
        self.inner.estimated_std_bias = values;
        self.inner.shape = shape;
        Ok(())
    }

    #[getter]
    fn drift_rate(&self, py: Python<'_>) -> PyResult<PyObject> {
        numpy_array(py, &self.inner.drift_rate, &self.inner.shape)
    }

    #[setter]
    fn set_drift_rate(&mut self, py: Python<'_>, value: &PyAny) -> PyResult<()> {
        let (values, _) = array_values(py, value)?;
        self.inner = self
            .inner
            .clone()
            .with_drift_rate(values)
            .map_err(core_error)?;
        Ok(())
    }

    #[getter]
    fn scale_factor_error(&self, py: Python<'_>) -> PyResult<PyObject> {
        numpy_array(py, &self.inner.scale_factor_error, &self.inner.shape)
    }

    #[setter]
    fn set_scale_factor_error(&mut self, py: Python<'_>, value: &PyAny) -> PyResult<()> {
        let (values, _) = array_values(py, value)?;
        self.inner = self
            .inner
            .clone()
            .with_scale_factor_error(values)
            .map_err(core_error)?;
        Ok(())
    }

    #[getter]
    fn last_bias_time(&self) -> f64 {
        self.inner.last_bias_time
    }

    #[setter]
    fn set_last_bias_time(&mut self, value: f64) {
        self.inner.last_bias_time = value;
    }

    #[getter]
    fn bounds(&self, py: Python<'_>) -> PyResult<PyObject> {
        let lower = numpy_array(py, &self.inner.lower_bound, &self.inner.shape)?;
        let upper = numpy_array(py, &self.inner.upper_bound, &self.inner.shape)?;
        Ok(PyTuple::new(py, [lower, upper]).into())
    }

    #[setter]
    fn set_bounds(&mut self, py: Python<'_>, value: &PyAny) -> PyResult<()> {
        let (lower, upper) = value.extract::<(PyObject, PyObject)>()?;
        let (arrays, _) = broadcast_arrays(py, &[lower.as_ref(py), upper.as_ref(py)], false)?;
        let mut arrays = arrays.into_iter();
        let lower = arrays.next().unwrap();
        let upper = arrays.next().unwrap();
        if lower.len() != self.inner.bias.len() || upper.len() != self.inner.bias.len() {
            return Err(PyValueError::new_err("bounds must match the bias shape"));
        }
        if lower.iter().zip(&upper).any(|(lo, hi)| lo > hi) {
            return Err(PyValueError::new_err(
                "Each lower bound must be <= the corresponding upper bound.",
            ));
        }
        self.inner.lower_bound = lower;
        self.inner.upper_bound = upper;
        Ok(())
    }

    fn __bool__(&self) -> bool {
        self.inner.is_active()
    }

    /// Return an independent copy of this bias model.
    fn copy(&self) -> Self {
        Self {
            inner: self.inner.copy(),
        }
    }

    /// Return a copy with length components. A one-component model is repeated; any other length
    /// mismatch raises ValueError, and owner names the sensor in that message.
    #[pyo3(signature = (length, *, owner="sensor"))]
    fn broadcast_to(&self, length: usize, owner: &str) -> PyResult<Self> {
        Ok(Self {
            inner: self.inner.broadcast_to(length, owner).map_err(core_error)?,
        })
    }

    /// Return the diagonal process noise covariance of the random walk over dt seconds: std_bias
    /// squared times dt.
    #[pyo3(signature = (dt=1.0))]
    fn process_covariance(&self, py: Python<'_>, dt: f64) -> PyResult<PyObject> {
        matrix_array(py, self.inner.process_covariance(dt).map_err(core_error)?)
    }

    /// Return the diagonal continuous-time process noise power spectral density of the random walk,
    /// with entries std_bias squared.
    fn process_psd(&self, py: Python<'_>) -> PyResult<PyObject> {
        matrix_array(py, self.inner.process_psd())
    }

    /// Advance the bias by `elapsed_seconds` of drift and random walk.
    #[pyo3(signature = (elapsed_seconds, standard_normal_draw=None, seed=0, stream=BIAS_STREAM))]
    fn advance(
        &mut self,
        py: Python<'_>,
        elapsed_seconds: f64,
        standard_normal_draw: Option<&PyAny>,
        seed: u64,
        stream: u32,
    ) -> PyResult<()> {
        match standard_normal_draw {
            Some(draw) => {
                let (normals, _) = array_values(py, draw)?;
                self.inner.advance(elapsed_seconds, &normals)
            }
            None => self.inner.advance_seeded(elapsed_seconds, seed, stream),
        }
        .map_err(core_error)
    }

    /// Advance the bias to the time j2000 in Julian centuries past J2000; the first call only
    /// stores the time.
    #[pyo3(signature = (j2000, rng=None, seed=0, stream=BIAS_STREAM))]
    fn _update_bias(
        &mut self,
        py: Python<'_>,
        j2000: f64,
        rng: Option<PyObject>,
        seed: u64,
        stream: u32,
    ) -> PyResult<()> {
        if rng.is_none() {
            return self
                .inner
                .update_bias(j2000, seed, stream)
                .map_err(core_error);
        }
        if self.inner.last_bias_time.is_nan() || j2000 <= self.inner.last_bias_time {
            return self
                .inner
                .update_bias_with_normals(j2000, &vec![0.0; self.inner.bias.len()])
                .map_err(core_error);
        }
        let rng = rng.unwrap();
        let draws = rng
            .as_ref(py)
            .call_method1("standard_normal", (self.inner.bias.len(),))?;
        let (normals, _) = array_values(py, draws)?;
        self.inner
            .update_bias_with_normals(j2000, &normals)
            .map_err(core_error)
    }

    /// Return the current bias: a float for a one-component model, otherwise an array. j2000 is not
    /// used.
    #[pyo3(name = "get_bias")]
    fn current_bias(&self, py: Python<'_>, j2000: f64) -> PyResult<PyObject> {
        let _ = j2000;
        if self.inner.bias.len() == 1 {
            Ok(self.inner.bias[0].into_py(py))
        } else {
            numpy_array(py, self.inner.get_bias(j2000), &self.inner.shape)
        }
    }

    /// Return the biased measurement (1 + scale_factor_error) times value plus the current bias.
    /// value is a 1-D vector with one entry per bias component. dt and rng are not used.
    #[pyo3(signature = (value, dt, rng=None))]
    fn apply(
        &self,
        py: Python<'_>,
        value: &PyAny,
        dt: f64,
        rng: Option<PyObject>,
    ) -> PyResult<PyObject> {
        let _ = (dt, rng);
        // Unlike scalar parameters, a one-channel measurement is still a vector.
        let array = py
            .import("numpy")?
            .call_method1("asarray", (value, "float64"))?;
        if array.getattr("ndim")?.extract::<usize>()? != 1 {
            return Err(PyValueError::new_err(
                "value and bias must have matching shapes",
            ));
        }
        let values = array.call_method0("tolist")?.extract::<Vec<f64>>()?;
        let result = self.inner.apply(&values).map_err(core_error)?;
        numpy_array(py, &result, &[result.len()])
    }
}

fn matrix_array(py: Python<'_>, matrix: Vec<Vec<f64>>) -> PyResult<PyObject> {
    Ok(py
        .import("numpy")?
        .call_method1("asarray", (matrix,))?
        .into())
}
