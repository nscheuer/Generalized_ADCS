use super::noise::Noise as NativeNoise;
use pyo3::{
    exceptions::{PyNotImplementedError, PyValueError},
    prelude::*,
};

fn values(py: Python<'_>, x: &PyAny) -> PyResult<Vec<f64>> {
    py.import("numpy")?
        .call_method1("asarray", (x, "float64"))?
        .call_method0("ravel")?
        .extract()
}
fn result(py: Python<'_>, x: Vec<f64>) -> PyResult<PyObject> {
    Ok(py.import("numpy")?.call_method1("asarray", (x,))?.into())
}
fn covariance_values(py: Python<'_>, x: &PyAny) -> PyResult<Vec<Vec<f64>>> {
    py.import("numpy")?
        .call_method1("asarray", (x, "float64"))?
        .call_method0("tolist")?
        .extract()
}

#[pyclass(name = "Noise")]
pub struct Noise {
    inner: NativeNoise,
    pub(crate) own_stream: OwnStream,
}

/// Seed and draw count of one noise object. Without a seed, objects of one
/// class share a counter and the numbers depend on the order of all calls.
#[derive(Default)]
pub(crate) struct OwnStream(Option<(u64, u64)>);

impl OwnStream {
    pub(crate) fn seed(&self) -> Option<u64> {
        self.0.map(|(seed, _)| seed)
    }
    pub(crate) fn set_seed(&mut self, seed: Option<&PyAny>) -> PyResult<()> {
        const MESSAGE: &str = "seed must be an integer in [0, 2**64)";
        let Some(value) = seed else {
            self.0 = None;
            return Ok(());
        };
        if value.is_instance_of::<pyo3::types::PyBool>()
            || !(value.is_instance_of::<pyo3::types::PyInt>()
                || value.is_instance(value.py().import("numpy")?.getattr("integer")?)?)
        {
            return Err(PyValueError::new_err(MESSAGE));
        }
        let seed = value
            .extract::<u64>()
            .map_err(|_| PyValueError::new_err(MESSAGE))?;
        self.0 = Some((seed, 0));
        Ok(())
    }
    /// The next standard normals, the same as Python for the same seed.
    pub(crate) fn next(&mut self, count: usize) -> Option<Vec<f64>> {
        let (seed, tick) = self.0.as_mut()?;
        let draw = philox_native::philox::standard_normals(*seed, *tick, 0x4000_0000, count);
        *tick += 1;
        Some(draw)
    }
}
#[pymethods]
impl Noise {
    #[new]
    #[pyo3(signature=(covariance=None, mean=None, bounds=None))]
    fn new(
        py: Python<'_>,
        covariance: Option<&PyAny>,
        mean: Option<&PyAny>,
        bounds: Option<&PyAny>,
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
                    values(py, pair.get_item(0)?)?,
                    values(py, pair.get_item(1)?)?,
                ))
            }
            None => None,
        };
        Ok(Self {
            inner: NativeNoise::new(c)
                .and_then(|n| n.with_mean_and_bounds(m, b))
                .map_err(PyValueError::new_err)?,
            own_stream: OwnStream::default(),
        })
    }
    /// Give this object its own repeatable draws. Setting the seed restarts them.
    #[getter]
    fn seed(&self) -> Option<u64> {
        self.own_stream.seed()
    }
    #[setter]
    fn set_seed(&mut self, seed: Option<&PyAny>) -> PyResult<()> {
        self.own_stream.set_seed(seed)
    }
    #[getter]
    fn mean(&self, py: Python<'_>) -> PyResult<PyObject> {
        match &self.inner.mean {
            Some(m) => result(py, m.clone()),
            None => Ok(py.None()),
        }
    }
    #[getter]
    fn bounds(&self, py: Python<'_>) -> PyResult<PyObject> {
        match &self.inner.bounds {
            Some((lo, hi)) => Ok((result(py, lo.clone())?, result(py, hi.clone())?).into_py(py)),
            None => Ok(py.None()),
        }
    }
    #[getter]
    fn covariance(&self, py: Python<'_>) -> PyResult<PyObject> {
        match &self.inner.covariance {
            Some(c) => Ok(py
                .import("numpy")?
                .call_method1("asarray", (c.clone(),))?
                .into()),
            None => Ok(py.None()),
        }
    }
    #[getter]
    fn cholesky_factor(&self, py: Python<'_>) -> PyResult<PyObject> {
        match &self.inner.cholesky_factor {
            Some(c) => Ok(py
                .import("numpy")?
                .call_method1("asarray", (c.clone(),))?
                .into()),
            None => Ok(py.None()),
        }
    }
    #[pyo3(signature=(value,dt,rng=None))]
    fn apply(
        &mut self,
        py: Python<'_>,
        value: &PyAny,
        dt: f64,
        rng: Option<&PyAny>,
    ) -> PyResult<PyObject> {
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
        } else if let Some(draw) = self.own_stream.next(v.len()) {
            self.inner.apply_with_draw(&v, &draw)
        } else {
            self.inner.apply(&v, dt)
        };
        result(py, output.map_err(PyValueError::new_err)?)
    }
}
