use pyo3::exceptions::{PyKeyError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PySlice, PyTuple};
use pyo3::IntoPyObjectExt;

use super::handoff::{AttitudeEstimate, EstimateBlock, EstimateHandoffReport};

fn numpy(py: Python<'_>) -> PyResult<Bound<'_, PyModule>> {
    py.import("numpy")
}

fn float_list(py: Python<'_>, value: &Bound<'_, PyAny>) -> PyResult<(Vec<f64>, Vec<usize>)> {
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
    quaternion: &Bound<'_, PyAny>,
    blocks: &Bound<'_, PyAny>,
    mean: &Bound<'_, PyAny>,
    covariance: &Bound<'_, PyAny>,
) -> PyResult<AttitudeEstimate> {
    let (q, q_shape) = float_list(py, quaternion)?;
    if q_shape != [4] {
        return Err(PyValueError::new_err("quaternion must have shape (4,)"));
    }
    let mut parsed = Vec::new();
    for item in blocks.try_iter()? {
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

    fn column(&self, py: Python<'_>, values: Vec<i64>) -> PyResult<Py<PyAny>> {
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
        quaternion: &Bound<'_, PyAny>,
        blocks: &Bound<'_, PyAny>,
        mean: &Bound<'_, PyAny>,
        covariance: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        Ok(Self {
            inner: build(py, quaternion, blocks, mean, covariance)?,
        })
    }

    #[getter]
    fn quaternion(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        Ok(numpy(py)?
            .call_method1("asarray", (self.inner.quaternion.to_vec(),))?
            .into())
    }
    #[getter]
    fn blocks(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        Ok(
            PyTuple::new(py, self.inner.blocks.iter().map(|b| (b.name(), b.size)))?
                .into_any()
                .unbind(),
        )
    }
    #[getter]
    fn names(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        Ok(PyTuple::new(py, self.inner.names())?.into_any().unbind())
    }
    #[getter]
    fn mean(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        Ok(numpy(py)?
            .call_method1("asarray", (self.inner.mean.clone(),))?
            .into())
    }
    #[getter]
    fn covariance(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let n = self.inner.dimension();
        Ok(numpy(py)?
            .call_method1("asarray", (self.inner.covariance.clone(),))?
            .call_method1("reshape", (n, n))?
            .into())
    }
    #[getter]
    fn kinds(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.column(
            py,
            self.inner.blocks.iter().map(|b| b.kind as i64).collect(),
        )
    }
    #[getter]
    fn ids(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.column(py, self.inner.blocks.iter().map(|b| b.id).collect())
    }
    #[getter]
    fn sizes(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.column(
            py,
            self.inner.blocks.iter().map(|b| b.size as i64).collect(),
        )
    }
    #[getter]
    fn offsets(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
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
    fn slice<'py>(&self, py: Python<'py>, name: &str) -> PyResult<Bound<'py, PySlice>> {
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
    fn block(&self, py: Python<'_>, name: &str) -> PyResult<Py<PyAny>> {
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
            .into_py_any(py)?)
    }
    fn __reduce__(slf: &Bound<'_, Self>, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let this = slf.borrow();
        let args = (
            this.quaternion(py)?,
            this.blocks(py)?,
            this.mean(py)?,
            this.covariance(py)?,
        );
        Ok((slf.get_type(), args).into_py_any(py)?)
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
    fn copied(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        Ok(PyTuple::new(py, self.inner.copied.clone())?
            .into_any()
            .unbind())
    }
    #[getter]
    fn kept(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        Ok(PyTuple::new(py, self.inner.kept.clone())?
            .into_any()
            .unbind())
    }
    #[getter]
    fn dropped(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        Ok(PyTuple::new(py, self.inner.dropped.clone())?
            .into_any()
            .unbind())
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
pub(crate) fn estimate_from_py(
    py: Python<'_>,
    value: &Bound<'_, PyAny>,
) -> PyResult<AttitudeEstimate> {
    if let Ok(estimate) = value.extract::<PyRef<'_, PyAttitudeEstimate>>() {
        return Ok(estimate.inner.clone());
    }
    let quaternion = value.getattr("quaternion")?;
    let blocks = value.getattr("blocks")?;
    let mean = value.getattr("mean")?;
    let covariance = value.getattr("covariance")?;
    build(py, &quaternion, &blocks, &mean, &covariance)
}

pub(crate) fn estimate_to_py(py: Python<'_>, estimate: AttitudeEstimate) -> PyResult<Py<PyAny>> {
    Ok(Py::new(py, PyAttitudeEstimate { inner: estimate })?.into_py_any(py)?)
}

/// `(estimator, report)` returned by `import_estimate`.
pub(crate) fn handoff_result(
    py: Python<'_>,
    estimator: Py<PyAny>,
    report: EstimateHandoffReport,
) -> PyResult<Py<PyAny>> {
    let report = Py::new(py, PyEstimateHandoffReport { inner: report })?;
    Ok((estimator, report).into_py_any(py)?)
}

/// `(class name, estimate_bias)` per sensor of a sensor list or an
/// `ADCSSubsystem` (its `.sensors`).
pub(crate) fn sensor_info(sensors: Option<&Bound<'_, PyAny>>) -> PyResult<Vec<(String, bool)>> {
    let mut out = Vec::new();
    let Some(value) = sensors.filter(|s| !s.is_none()) else {
        return Ok(out);
    };
    let items: Bound<'_, PyAny> = if value.hasattr("sensors")? {
        value.getattr("sensors")?
    } else {
        value.clone()
    };
    for item in items.try_iter()? {
        let sensor = item?;
        let estimate_bias = if sensor.hasattr("estimate_bias")? {
            sensor
                .getattr("estimate_bias")?
                .extract::<bool>()
                .unwrap_or(false)
        } else {
            false
        };
        out.push((
            sensor.get_type().name()?.extract::<String>()?,
            estimate_bias,
        ));
    }
    Ok(out)
}

pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyAttitudeEstimate>()?;
    module.add_class::<PyEstimateHandoffReport>()
}
