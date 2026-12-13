use pyo3::exceptions::{PyKeyError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PySlice, PyTuple};

use super::handoff::{AttitudeEstimate, EstimateBlock, EstimateHandoffReport};

fn numpy(py: Python<'_>) -> PyResult<&PyModule> {
    py.import("numpy")
}

fn float_list(py: Python<'_>, value: &PyAny) -> PyResult<(Vec<f64>, Vec<usize>)> {
    let array = numpy(py)?.call_method1("asarray", (value, "float64"))?;
    let shape: Vec<usize> = array.getattr("shape")?.extract()?;
    let flat: Vec<f64> = array
        .call_method0("ravel")?
        .call_method0("tolist")?
        .extract()?;
    Ok((flat, shape))
}

fn build(
    py: Python<'_>,
    quaternion: &PyAny,
    blocks: &PyAny,
    mean: &PyAny,
    covariance: &PyAny,
) -> PyResult<AttitudeEstimate> {
    let (q, q_shape) = float_list(py, quaternion)?;
    if q_shape != [4] {
        return Err(PyValueError::new_err("quaternion must have shape (4,)"));
    }
    let mut parsed = Vec::new();
    for item in blocks.iter()? {
        let (name, size): (String, usize) = item?
            .extract()
            .map_err(|_| PyValueError::new_err("blocks must be (name, size) pairs"))?;
        parsed.push(EstimateBlock::from_name(&name, size).map_err(PyValueError::new_err)?);
    }
    let n: usize = parsed.iter().map(|b| b.size).sum();
    let (mean, mean_shape) = float_list(py, mean)?;
    if mean_shape != [n] {
        return Err(PyValueError::new_err(format!(
            "mean must be a finite {n}-vector"
        )));
    }
    let (cov, cov_shape) = float_list(py, covariance)?;
    if cov_shape != [n, n] {
        return Err(PyValueError::new_err(format!(
            "covariance must be a finite symmetric {n}x{n} matrix"
        )));
    }
    AttitudeEstimate::new([q[0], q[1], q[2], q[3]], parsed, mean, cov)
        .map_err(PyValueError::new_err)
}

/// Quaternion, named blocks, block means and one joint covariance.
#[pyclass(
    name = "AttitudeEstimate",
    module = "GenADCS.backends.rust.hardware.ADCS_subsystem.estimator.attitude_estimator"
)]
#[derive(Clone)]
pub struct PyAttitudeEstimate {
    pub(crate) inner: AttitudeEstimate,
}

impl PyAttitudeEstimate {
    fn index(&self, name: &str) -> PyResult<usize> {
        self.inner
            .names()
            .iter()
            .position(|n| n == name)
            .ok_or_else(|| PyKeyError::new_err(name.to_owned()))
    }

    fn column(&self, py: Python<'_>, values: Vec<i64>) -> PyResult<PyObject> {
        Ok(numpy(py)?
            .call_method1("asarray", (values, "int64"))?
            .into())
    }
}

#[pymethods]
impl PyAttitudeEstimate {
    #[new]
    fn new(
        py: Python<'_>,
        quaternion: &PyAny,
        blocks: &PyAny,
        mean: &PyAny,
        covariance: &PyAny,
    ) -> PyResult<Self> {
        Ok(Self {
            inner: build(py, quaternion, blocks, mean, covariance)?,
        })
    }

    #[getter]
    fn quaternion(&self, py: Python<'_>) -> PyResult<PyObject> {
        Ok(numpy(py)?
            .call_method1("asarray", (self.inner.quaternion.to_vec(),))?
            .into())
    }
    #[getter]
    fn blocks<'py>(&self, py: Python<'py>) -> &'py PyTuple {
        PyTuple::new(py, self.inner.blocks.iter().map(|b| (b.name(), b.size)))
    }
    #[getter]
    fn names<'py>(&self, py: Python<'py>) -> &'py PyTuple {
        PyTuple::new(py, self.inner.names())
    }
    #[getter]
    fn mean(&self, py: Python<'_>) -> PyResult<PyObject> {
        Ok(numpy(py)?
            .call_method1("asarray", (self.inner.mean.clone(),))?
            .into())
    }
    #[getter]
    fn covariance(&self, py: Python<'_>) -> PyResult<PyObject> {
        let n = self.inner.dimension();
        Ok(numpy(py)?
            .call_method1("asarray", (self.inner.covariance.clone(),))?
            .call_method1("reshape", (n, n))?
            .into())
    }
    #[getter]
    fn kinds(&self, py: Python<'_>) -> PyResult<PyObject> {
        self.column(
            py,
            self.inner.blocks.iter().map(|b| b.kind as i64).collect(),
        )
    }
    #[getter]
    fn ids(&self, py: Python<'_>) -> PyResult<PyObject> {
        self.column(py, self.inner.blocks.iter().map(|b| b.id).collect())
    }
    #[getter]
    fn sizes(&self, py: Python<'_>) -> PyResult<PyObject> {
        self.column(
            py,
            self.inner.blocks.iter().map(|b| b.size as i64).collect(),
        )
    }
    #[getter]
    fn offsets(&self, py: Python<'_>) -> PyResult<PyObject> {
        self.column(
            py,
            (0..self.inner.blocks.len())
                .map(|i| self.inner.offset(i) as i64)
                .collect(),
        )
    }
    #[getter]
    fn dimension(&self) -> usize {
        self.inner.dimension()
    }
    /// Index range of block `name` in `mean` and `covariance`.
    fn slice<'py>(&self, py: Python<'py>, name: &str) -> PyResult<&'py PySlice> {
        let i = self.index(name)?;
        let start = self.inner.offset(i) as isize;
        Ok(PySlice::new(
            py,
            start,
            start + self.inner.blocks[i].size as isize,
            1,
        ))
    }
    /// Mean and covariance of block `name`.
    fn block(&self, py: Python<'_>, name: &str) -> PyResult<PyObject> {
        let i = self.index(name)?;
        let start = self.inner.offset(i);
        let size = self.inner.blocks[i].size;
        let mean = self.inner.mean[start..start + size].to_vec();
        let cov: Vec<Vec<f64>> = (start..start + size)
            .map(|r| {
                (start..start + size)
                    .map(|c| self.inner.cov(r, c))
                    .collect()
            })
            .collect();
        let np = numpy(py)?;
        Ok((
            np.call_method1("asarray", (mean,))?,
            np.call_method1("asarray", (cov,))?,
        )
            .into_py(py))
    }
    fn __reduce__(slf: &PyCell<Self>, py: Python<'_>) -> PyResult<PyObject> {
        let this = slf.borrow();
        let args = (
            this.quaternion(py)?,
            this.blocks(py),
            this.mean(py)?,
            this.covariance(py)?,
        );
        Ok((slf.get_type(), args).into_py(py))
    }
    fn __repr__(&self) -> String {
        format!("AttitudeEstimate(blocks={:?})", self.inner.names())
    }
}

/// Block names copied from the estimate, kept from the target, and dropped.
#[pyclass(
    name = "EstimateHandoffReport",
    module = "GenADCS.backends.rust.hardware.ADCS_subsystem.estimator.attitude_estimator"
)]
pub struct PyEstimateHandoffReport {
    pub(crate) inner: EstimateHandoffReport,
}

#[pymethods]
impl PyEstimateHandoffReport {
    #[getter]
    fn copied<'py>(&self, py: Python<'py>) -> &'py PyTuple {
        PyTuple::new(py, self.inner.copied.clone())
    }
    #[getter]
    fn kept<'py>(&self, py: Python<'py>) -> &'py PyTuple {
        PyTuple::new(py, self.inner.kept.clone())
    }
    #[getter]
    fn dropped<'py>(&self, py: Python<'py>) -> &'py PyTuple {
        PyTuple::new(py, self.inner.dropped.clone())
    }
    fn __repr__(&self) -> String {
        format!(
            "EstimateHandoffReport(copied={:?}, kept={:?}, dropped={:?})",
            self.inner.copied, self.inner.kept, self.inner.dropped
        )
    }
}

/// Accept an estimate from any backend: it only needs `quaternion`,
/// `blocks`, `mean` and `covariance`.
pub(crate) fn estimate_from_py(py: Python<'_>, value: &PyAny) -> PyResult<AttitudeEstimate> {
    if let Ok(estimate) = value.extract::<PyRef<'_, PyAttitudeEstimate>>() {
        return Ok(estimate.inner.clone());
    }
    build(
        py,
        value.getattr("quaternion")?,
        value.getattr("blocks")?,
        value.getattr("mean")?,
        value.getattr("covariance")?,
    )
}

pub(crate) fn estimate_to_py(py: Python<'_>, estimate: AttitudeEstimate) -> PyResult<PyObject> {
    Ok(Py::new(py, PyAttitudeEstimate { inner: estimate })?.into_py(py))
}

/// `(estimator, report)` returned by `import_estimate`.
pub(crate) fn handoff_result(
    py: Python<'_>,
    estimator: PyObject,
    report: EstimateHandoffReport,
) -> PyResult<PyObject> {
    let report = Py::new(py, PyEstimateHandoffReport { inner: report })?;
    Ok((estimator, report).into_py(py))
}

/// `(class name, estimate_bias)` per sensor of a sensor list or an
/// `ADCSSubsystem` (its `.sensors`).
pub(crate) fn sensor_info(sensors: Option<&PyAny>) -> PyResult<Vec<(String, bool)>> {
    let mut out = Vec::new();
    let Some(value) = sensors.filter(|s| !s.is_none()) else {
        return Ok(out);
    };
    let items = if value.hasattr("sensors")? {
        value.getattr("sensors")?
    } else {
        value
    };
    for item in items.iter()? {
        let sensor = item?;
        let estimate_bias = if sensor.hasattr("estimate_bias")? {
            sensor
                .getattr("estimate_bias")?
                .extract::<bool>()
                .unwrap_or(false)
        } else {
            false
        };
        out.push((sensor.get_type().name()?.to_owned(), estimate_bias));
    }
    Ok(out)
}

pub fn register(module: &PyModule) -> PyResult<()> {
    module.add_class::<PyAttitudeEstimate>()?;
    module.add_class::<PyEstimateHandoffReport>()
}
