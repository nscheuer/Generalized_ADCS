fn float_vector(py: Python<'_>, values: &Bound<'_, PyAny>) -> PyResult<Vec<f64>> {
    py.import("numpy")?
        .call_method1("asarray", (values,))?
        .call_method1("astype", ("float64",))?
        .call_method0("ravel")?
        .call_method0("tolist")?
        .extract()
}

fn numpy_array(py: Python<'_>, values: &[f64]) -> PyResult<Py<PyAny>> {
    Ok(py
        .import("numpy")?
        .call_method1("array", (values.to_vec(), "float64"))?
        .into_py_any(py)?)
}

fn bool_vector(py: Python<'_>, values: &Bound<'_, PyAny>) -> PyResult<Vec<bool>> {
    py.import("numpy")?
        .call_method1("asarray", (values,))?
        .call_method1("astype", ("bool",))?
        .call_method0("ravel")?
        .call_method0("tolist")?
        .extract()
}

/// Daily record of the F10.7, F10.7A and Ap indices used by NRLMSISE00. Row i covers the UTC day
/// that starts at start_jd + i.
///
/// Create a record from aligned daily arrays. start_jd is the Julian date (UTC) of 00:00 on the
/// first day. f107 is the F10.7 flux of the previous day for each day (sfu), f107a the centered
/// 81-day mean F10.7 (sfu) and ap the daily Ap. estimated flags the days whose F10.7 was
/// interpolated or predicted; None means all were observed.
#[pyclass(name = "SpaceWeather")]
pub struct PySpaceWeather {
    inner: std::sync::Arc<SpaceWeather>,
}

#[pymethods]
impl PySpaceWeather {
    #[new]
    #[pyo3(signature = (start_jd, f107, f107a, ap, estimated=None))]
    fn new(
        py: Python<'_>,
        start_jd: f64,
        f107: &Bound<'_, PyAny>,
        f107a: &Bound<'_, PyAny>,
        ap: &Bound<'_, PyAny>,
        estimated: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let mut record = SpaceWeather::new(
            start_jd,
            float_vector(py, f107)?,
            float_vector(py, f107a)?,
            float_vector(py, ap)?,
        )
        .map_err(PyValueError::new_err)?;
        if let Some(flags) = estimated {
            record = record
                .with_estimated(bool_vector(py, flags)?)
                .map_err(PyValueError::new_err)?;
        }
        Ok(Self {
            inner: std::sync::Arc::new(record),
        })
    }

    /// Create a record from aligned daily arrays. The arguments are those of the constructor.
    #[staticmethod]
    #[pyo3(signature = (start_jd, f107, f107a, ap, estimated=None))]
    fn from_arrays(
        py: Python<'_>,
        start_jd: f64,
        f107: &Bound<'_, PyAny>,
        f107a: &Bound<'_, PyAny>,
        ap: &Bound<'_, PyAny>,
        estimated: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        Self::new(py, start_jd, f107, f107a, ap, estimated)
    }

    /// Read a record from a CelesTrak SW-All.csv style file. Raises ValueError for a file that
    /// cannot be read as consecutive daily rows.
    #[staticmethod]
    fn from_csv(path: std::path::PathBuf) -> PyResult<Self> {
        let record = SpaceWeather::from_csv(&path).map_err(PyValueError::new_err)?;
        Ok(Self {
            inner: std::sync::Arc::new(record),
        })
    }

    /// Load CelesTrak SW-All.csv, downloading it once (after confirmation in
    /// a terminal unless `allow_download`) through the shared Python helper.
    /// `refresh` downloads the current record over an existing file.
    #[staticmethod]
    #[pyo3(signature = (path=None, *, allow_download=false, refresh=false))]
    fn download(
        py: Python<'_>,
        path: Option<&Bound<'_, PyAny>>,
        allow_download: bool,
        refresh: bool,
    ) -> PyResult<Self> {
        let kwargs = pyo3::types::PyDict::new(py);
        kwargs.set_item("allow_download", allow_download)?;
        kwargs.set_item("refresh", refresh)?;
        let file: std::path::PathBuf = py
            .import("GenADCS.backends.shared.space_weather")?
            .getattr("space_weather_file")?
            .call((path,), Some(&kwargs))?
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
    fn f107(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        numpy_array(py, self.inner.f107())
    }

    #[getter]
    fn f107a(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        numpy_array(py, self.inner.f107a())
    }

    #[getter]
    fn ap(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        numpy_array(py, self.inner.ap())
    }

    #[getter]
    fn estimated(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        Ok(py
            .import("numpy")?
            .call_method1("array", (self.inner.estimated().to_vec(), "bool"))?
            .into_py_any(py)?)
    }

    /// Return whether the record holds the UTC day that contains the Julian date epoch_jd.
    fn covers(&self, epoch_jd: f64) -> bool {
        self.inner.covers(epoch_jd)
    }

    /// Return the recorded values (f107, f107a, ap) of the UTC day that contains the Julian date
    /// epoch_jd. Raises ValueError outside the record.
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
