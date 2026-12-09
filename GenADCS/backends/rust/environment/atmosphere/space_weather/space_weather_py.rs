fn float_vector(py: Python<'_>, values: &PyAny) -> PyResult<Vec<f64>> {
    py.import("numpy")?
        .call_method1("asarray", (values,))?
        .call_method1("astype", ("float64",))?
        .call_method0("ravel")?
        .call_method0("tolist")?
        .extract()
}

fn numpy_array(py: Python<'_>, values: &[f64]) -> PyResult<PyObject> {
    Ok(py
        .import("numpy")?
        .call_method1("array", (values.to_vec(), "float64"))?
        .into_py(py))
}

/// Daily F10.7, F10.7A and Ap record used by NRLMSISE00.
#[pyclass(name = "SpaceWeather")]
pub struct PySpaceWeather {
    inner: std::sync::Arc<SpaceWeather>,
}

#[pymethods]
impl PySpaceWeather {
    #[new]
    #[pyo3(signature = (start_jd, f107, f107a, ap))]
    fn new(
        py: Python<'_>,
        start_jd: f64,
        f107: &PyAny,
        f107a: &PyAny,
        ap: &PyAny,
    ) -> PyResult<Self> {
        let record = SpaceWeather::new(
            start_jd,
            float_vector(py, f107)?,
            float_vector(py, f107a)?,
            float_vector(py, ap)?,
        )
        .map_err(PyValueError::new_err)?;
        Ok(Self {
            inner: std::sync::Arc::new(record),
        })
    }

    #[staticmethod]
    #[pyo3(signature = (start_jd, f107, f107a, ap))]
    fn from_arrays(
        py: Python<'_>,
        start_jd: f64,
        f107: &PyAny,
        f107a: &PyAny,
        ap: &PyAny,
    ) -> PyResult<Self> {
        Self::new(py, start_jd, f107, f107a, ap)
    }

    #[staticmethod]
    fn from_csv(path: std::path::PathBuf) -> PyResult<Self> {
        let record = SpaceWeather::from_csv(&path).map_err(PyValueError::new_err)?;
        Ok(Self {
            inner: std::sync::Arc::new(record),
        })
    }

    /// Load CelesTrak SW-All.csv, downloading it once (after confirmation in
    /// a terminal unless `allow_download`) through the shared Python helper.
    #[staticmethod]
    #[pyo3(signature = (path=None, *, allow_download=false))]
    fn download(py: Python<'_>, path: Option<&PyAny>, allow_download: bool) -> PyResult<Self> {
        let kwargs = pyo3::types::PyDict::new(py);
        kwargs.set_item("allow_download", allow_download)?;
        let file: std::path::PathBuf = py
            .import("GenADCS.backends.shared.space_weather")?
            .getattr("space_weather_file")?
            .call((path,), Some(kwargs))?
            .extract()?;
        Self::from_csv(file)
    }

    #[getter]
    fn start_jd(&self) -> f64 {
        self.inner.start_jd()
    }

    #[getter]
    fn end_jd(&self) -> f64 {
        self.inner.end_jd()
    }

    #[getter]
    fn f107(&self, py: Python<'_>) -> PyResult<PyObject> {
        numpy_array(py, self.inner.f107())
    }

    #[getter]
    fn f107a(&self, py: Python<'_>) -> PyResult<PyObject> {
        numpy_array(py, self.inner.f107a())
    }

    #[getter]
    fn ap(&self, py: Python<'_>) -> PyResult<PyObject> {
        numpy_array(py, self.inner.ap())
    }

    fn covers(&self, epoch_jd: f64) -> bool {
        self.inner.covers(epoch_jd)
    }

    fn indices(&self, epoch_jd: f64) -> PyResult<(f64, f64, f64)> {
        let [f107, f107a, ap] = self
            .inner
            .indices(epoch_jd)
            .map_err(PyValueError::new_err)?;
        Ok((f107, f107a, ap))
    }

    fn __repr__(&self) -> String {
        format!(
            "SpaceWeather(start_jd={:?}, days={})",
            self.inner.start_jd(),
            self.inner.f107().len()
        )
    }
}
