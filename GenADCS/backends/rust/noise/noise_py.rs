use super::noise::Noise as NativeNoise;
use pyo3::{
    exceptions::{PyNotImplementedError, PyValueError},
    prelude::*,
    IntoPyObjectExt,
};

fn values(py: Python<'_>, x: &Bound<'_, PyAny>) -> PyResult<Vec<f64>> {
    py.import("numpy")?
        .call_method1("asarray", (x, "float64"))?
        .call_method0("ravel")?
        .extract()
}
fn result(py: Python<'_>, x: Vec<f64>) -> PyResult<Py<PyAny>> {
    Ok(py.import("numpy")?.call_method1("asarray", (x,))?.into())
}
fn covariance_values(py: Python<'_>, x: &Bound<'_, PyAny>) -> PyResult<Vec<Vec<f64>>> {
    py.import("numpy")?
        .call_method1("asarray", (x, "float64"))?
        .call_method0("tolist")?
        .extract()
}

/// Gaussian noise with a covariance, an optional mean and optional bounds on the sample. apply
/// returns value + clip(mean + L z, lower, upper), where L is the Cholesky factor of the covariance
/// and z a standard normal vector.
///
/// Create the model. covariance is a square positive-definite matrix, or None for a model that
/// cannot sample. mean is a scalar or one value per axis and defaults to zero. bounds is a (lower,
/// upper) pair that clips the noise sample, each a scalar or one value per axis; None means no
/// clipping.
#[pyclass(name = "Noise")]
pub struct Noise {
    inner: NativeNoise,
}

/// The error of `apply` on a parameter object that has no sampler, worded as in Python.
pub(crate) fn no_standalone_sampling(name: &str) -> PyErr {
    PyNotImplementedError::new_err(format!(
        "{name}.apply() has no Gaussian covariance. Use Noise(covariance=...) for direct sampling."
    ))
}

/// Read a seed in `[0, 2**64)`, rejecting booleans, floats and `None` as
/// Python and C++ do.
pub(crate) fn parse_seed(value: &Bound<'_, PyAny>) -> PyResult<u64> {
    const MESSAGE: &str = "seed must be an integer in [0, 2**64)";
    if value.is_instance_of::<pyo3::types::PyBool>()
        || !(value.is_instance_of::<pyo3::types::PyInt>()
            || value.is_instance(&value.py().import("numpy")?.getattr("integer")?)?)
    {
        return Err(PyValueError::new_err(MESSAGE));
    }
    value
        .extract::<u64>()
        .map_err(|_| PyValueError::new_err(MESSAGE))
}
#[pymethods]
impl Noise {
    #[new]
    #[pyo3(signature=(covariance=None, mean=None, bounds=None))]
    fn new(
        py: Python<'_>,
        covariance: Option<&Bound<'_, PyAny>>,
        mean: Option<&Bound<'_, PyAny>>,
        bounds: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let c = covariance.map(|x| covariance_values(py, x)).transpose()?;
        let m = mean.map(|x| values(py, x)).transpose()?;
        let b = match bounds {
            Some(pair) => {
                if pair.len()? != 2 {
                    return Err(PyValueError::new_err(
                        "bounds must be a (lower, upper) pair",
                    ));
                }
                Some((
                    values(py, &pair.get_item(0)?)?,
                    values(py, &pair.get_item(1)?)?,
                ))
            }
            None => None,
        };
        Ok(Self {
            inner: NativeNoise::new(c)
                .and_then(|n| n.with_mean_and_bounds(m, b))
                .map_err(PyValueError::new_err)?,
        })
    }
    /// The seed of this object's draws, zero by default. Setting it restarts them.
    #[getter]
    fn seed(&self) -> u64 {
        self.inner.seed
    }
    #[setter]
    fn set_seed(&mut self, seed: &Bound<'_, PyAny>) -> PyResult<()> {
        self.inner.set_seed(parse_seed(seed)?);
        Ok(())
    }
    #[getter]
    fn mean(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        match &self.inner.mean {
            Some(m) => result(py, m.clone()),
            None => Ok(py.None()),
        }
    }
    #[getter]
    fn bounds(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        match &self.inner.bounds {
            Some((lo, hi)) => {
                Ok((result(py, lo.clone())?, result(py, hi.clone())?).into_py_any(py)?)
            }
            None => Ok(py.None()),
        }
    }
    #[getter]
    fn covariance(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        match &self.inner.covariance {
            Some(c) => Ok(py
                .import("numpy")?
                .call_method1("asarray", (c.clone(),))?
                .into()),
            None => Ok(py.None()),
        }
    }
    #[getter]
    fn cholesky_factor(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        match &self.inner.cholesky_factor {
            Some(c) => Ok(py
                .import("numpy")?
                .call_method1("asarray", (c.clone(),))?
                .into()),
            None => Ok(py.None()),
        }
    }
    /// Return value plus one noise sample. value is a vector whose length matches the covariance.
    /// rng is an optional NumPy generator for the standard normal draw; None uses the seeded
    /// sequence of the model. dt is not used. Raises NotImplementedError when no covariance is set.
    #[pyo3(signature=(value,dt,rng=None))]
    fn apply(
        &mut self,
        py: Python<'_>,
        value: &Bound<'_, PyAny>,
        dt: f64,
        rng: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        let v = values(py, value)?;
        self.inner.check_value(&v).map_err(|error| {
            if self.inner.cholesky_factor.is_none() {
                PyNotImplementedError::new_err(error)
            } else {
                PyValueError::new_err(error)
            }
        })?;
        let output = if let Some(rng) = rng {
            let draw: Vec<f64> = rng.call_method1("standard_normal", (v.len(),))?.extract()?;
            self.inner.apply_with_draw(&v, &draw)
        } else {
            self.inner.apply(&v, dt)
        };
        result(py, output.map_err(PyValueError::new_err)?)
    }
}
