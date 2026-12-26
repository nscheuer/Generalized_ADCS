use pyo3::types::PyTuple;

/// Ephemeris model backed by parsed SPK segments. Epochs are Julian dates in TDB. Positions are
/// Earth-centered in km and velocities in km/s.
///
/// Create a model from parsed SPK tables. segments has one row (target, center, type, offset, size)
/// per segment, times one row (start, end) per segment in TDB seconds past J2000, and data holds
/// the coefficients.
#[pyclass(subclass)]
struct EphemerisModel {
    kernel: Kernel,
}

#[pymethods]
impl EphemerisModel {
    #[new]
    fn new(
        py: Python<'_>,
        segments: &Bound<'_, PyAny>,
        times: &Bound<'_, PyAny>,
        data: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        Ok(Self {
            kernel: kernel_from_arrays(py, segments, times, data)?,
        })
    }

    #[getter(_segments)]
    fn segments(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let rows: Vec<Vec<i64>> = self
            .kernel
            .segments
            .iter()
            .map(|s| {
                vec![
                    s.target as i64,
                    s.center as i64,
                    s.kind as i64,
                    s.offset as i64,
                    s.size as i64,
                ]
            })
            .collect();
        Ok(py
            .import("numpy")?
            .call_method1("asarray", (rows,))?
            .call_method1("astype", ("int64",))?
            .into())
    }

    #[getter(_times)]
    fn times(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let rows: Vec<Vec<f64>> = self
            .kernel
            .segments
            .iter()
            .map(|s| vec![s.start, s.end])
            .collect();
        Ok(py.import("numpy")?.call_method1("asarray", (rows,))?.into())
    }

    #[getter(_data)]
    fn data(&self, py: Python<'_>) -> Py<PyAny> {
        self.kernel.data.to_pyarray(py).into_any().unbind()
    }

    /// Return the Earth-centered position of a body (km) at a Julian date in TDB. body_id is 0 for
    /// the Sun, 1 for the Earth (a zero vector) and 2 for the Moon.
    fn position(&self, py: Python<'_>, body_id: i32, epoch_jd: f64) -> PyResult<Py<PyAny>> {
        let index = match body_id {
            0 => 10,
            1 => 11,
            2 => 9,
            _ => {
                return Err(PyValueError::new_err(
                    "body_id must be BODY_SUN, BODY_EARTH, or BODY_MOON",
                ))
            }
        };
        Ok(self
            .kernel
            .planetary_state(index, epoch_jd)
            .map_err(PyValueError::new_err)?
            .position
            .to_pyarray(py)
            .into_any()
            .unbind())
    }

    /// Return the Earth-centered velocity of a body (km/s) at a Julian date in TDB. body_id is 0
    /// for the Sun, 1 for the Earth (a zero vector) and 2 for the Moon.
    fn velocity(&self, py: Python<'_>, body_id: i32, epoch_jd: f64) -> PyResult<Py<PyAny>> {
        let index = match body_id {
            0 => 10,
            1 => 11,
            2 => 9,
            _ => {
                return Err(PyValueError::new_err(
                    "body_id must be BODY_SUN, BODY_EARTH, or BODY_MOON",
                ))
            }
        };
        Ok(self
            .kernel
            .planetary_state(index, epoch_jd)
            .map_err(PyValueError::new_err)?
            .velocity
            .to_pyarray(py)
            .into_any()
            .unbind())
    }

    /// Return (illumination, in_umbra, in_penumbra) for a spacecraft that a spherical body can
    /// shadow from the Sun. spacecraft_position_m and sun_position_m are positions from the center
    /// of the occulting body in the same axes (m); the two radii are in m. illumination is the
    /// visible fraction of the solar disc from 0 to 1.
    #[staticmethod]
    fn eclipse_state(
        py: Python<'_>,
        spacecraft_position_m: &Bound<'_, PyAny>,
        sun_position_m: &Bound<'_, PyAny>,
        occulting_body_radius_m: f64,
        sun_radius_m: f64,
    ) -> PyResult<(f64, bool, bool)> {
        eclipse_state_py(
            py,
            spacecraft_position_m,
            sun_position_m,
            occulting_body_radius_m,
            sun_radius_m,
        )
    }
}

/// JPL DE421 planetary ephemeris read from an SPK kernel. Epochs are Julian dates in TDB. Positions
/// are in km and velocities in km/s, in the inertial axes of the kernel (ICRF).
///
/// Open the SPK kernel at filepath. None opens the bundled de421.bsp.
#[pyclass(extends = EphemerisModel)]
struct DE421 {
    #[pyo3(get)]
    filepath: PathBuf,
}

#[pymethods]
impl DE421 {
    #[classattr]
    const DATA_FILENAME: &'static str = "de421.bsp";

    #[new]
    #[pyo3(signature = (filepath=None))]
    fn new(
        py: Python<'_>,
        filepath: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PyClassInitializer<Self>> {
        let path = if let Some(value) = filepath {
            PathBuf::from(value.str()?.to_str()?)
        } else {
            default_kernel_path(py)?
        };
        let filepath = std::env::current_dir()?.join(path);
        let kernel = Kernel::load(&filepath).map_err(PyValueError::new_err)?;
        Ok(PyClassInitializer::from(EphemerisModel { kernel }).add_subclass(Self { filepath }))
    }

    #[getter]
    fn available_bodies(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        Ok(PyTuple::new(py, BODY_NAMES)?.into_any().unbind())
    }

    /// Return the geometric position of target relative to observer (km) at a Julian date in TDB.
    /// target is a body name such as sun, moon or mars, or a body identifier. observer is a body
    /// name and defaults to earth. An array of epochs returns one row per epoch.
    #[pyo3(signature = (target, epoch_jd_tdb, *, observer="earth"))]
    fn position_eci(
        slf: PyRef<'_, Self>,
        py: Python<'_>,
        target: &Bound<'_, PyAny>,
        epoch_jd_tdb: &Bound<'_, PyAny>,
        observer: &str,
    ) -> PyResult<Py<PyAny>> {
        let target = body_index(target)?;
        let observer = body_name_index(observer)?;
        let (epochs, shape, scalar) = epoch_values(py, epoch_jd_tdb)?;
        let base = slf.into_super();
        let kernel = &base.kernel;
        let values = epochs
            .iter()
            .map(|epoch| {
                let t = kernel
                    .planetary_state(target, *epoch)
                    .map_err(PyValueError::new_err)?
                    .position;
                let o = kernel
                    .planetary_state(observer, *epoch)
                    .map_err(PyValueError::new_err)?
                    .position;
                Ok(sub(t, o))
            })
            .collect::<PyResult<Vec<_>>>()?;
        vector_result(py, &values, &shape, scalar)
    }

    /// Return the geometric velocity of target relative to observer (km/s) at a Julian date in TDB.
    /// target is a body name such as sun, moon or mars, or a body identifier. observer is a body
    /// name and defaults to earth. An array of epochs returns one row per epoch.
    #[pyo3(signature = (target, epoch_jd_tdb, *, observer="earth"))]
    fn velocity_eci(
        slf: PyRef<'_, Self>,
        py: Python<'_>,
        target: &Bound<'_, PyAny>,
        epoch_jd_tdb: &Bound<'_, PyAny>,
        observer: &str,
    ) -> PyResult<Py<PyAny>> {
        let target = body_index(target)?;
        let observer = body_name_index(observer)?;
        let (epochs, shape, scalar) = epoch_values(py, epoch_jd_tdb)?;
        let base = slf.into_super();
        let kernel = &base.kernel;
        let values = epochs
            .iter()
            .map(|epoch| {
                let t = kernel
                    .planetary_state(target, *epoch)
                    .map_err(PyValueError::new_err)?
                    .velocity;
                let o = kernel
                    .planetary_state(observer, *epoch)
                    .map_err(PyValueError::new_err)?
                    .velocity;
                Ok(sub(t, o))
            })
            .collect::<PyResult<Vec<_>>>()?;
        vector_result(py, &values, &shape, scalar)
    }

    /// Return the geometric position (km) and velocity (km/s) of target relative to observer at one
    /// Julian date in TDB. target is a body name such as sun, moon or mars, or a body identifier.
    /// observer is a body name and defaults to earth.
    #[pyo3(signature = (target, epoch_jd_tdb, *, observer="earth"))]
    fn state_eci(
        slf: PyRef<'_, Self>,
        py: Python<'_>,
        target: &Bound<'_, PyAny>,
        epoch_jd_tdb: f64,
        observer: &str,
    ) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
        let target = body_index(target)?;
        let observer = body_name_index(observer)?;
        let base = slf.into_super();
        let kernel = &base.kernel;
        let t = kernel
            .planetary_state(target, epoch_jd_tdb)
            .map_err(PyValueError::new_err)?;
        let o = kernel
            .planetary_state(observer, epoch_jd_tdb)
            .map_err(PyValueError::new_err)?;
        Ok((
            sub(t.position, o.position)
                .to_pyarray(py)
                .into_any()
                .unbind(),
            sub(t.velocity, o.velocity)
                .to_pyarray(py)
                .into_any()
                .unbind(),
        ))
    }

    /// Return the Earth-centered position of the Sun (km) at a Julian date in TDB.
    fn sun_position_eci(
        slf: PyRef<'_, Self>,
        py: Python<'_>,
        epoch_jd_tdb: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        let target = pyo3::types::PyString::new(py, "sun");
        Self::position_eci(slf, py, &target, epoch_jd_tdb, "earth")
    }
}

fn epoch_values(
    py: Python<'_>,
    value: &Bound<'_, PyAny>,
) -> PyResult<(Vec<f64>, Vec<usize>, bool)> {
    let array = py
        .import("numpy")?
        .call_method1("asarray", (value,))?
        .call_method1("astype", ("float64",))?;
    let scalar = array.getattr("ndim")?.extract::<usize>()? == 0;
    let shape = if scalar {
        Vec::new()
    } else {
        array.getattr("shape")?.extract::<Vec<usize>>()?
    };
    let values = if scalar {
        vec![array.call_method0("item")?.extract::<f64>()?]
    } else {
        array
            .call_method0("ravel")?
            .call_method0("tolist")?
            .extract::<Vec<f64>>()?
    };
    if values.iter().any(|v| !v.is_finite()) {
        return Err(PyValueError::new_err("epoch values must be finite"));
    }
    Ok((values, shape, scalar))
}

fn vector_result(
    py: Python<'_>,
    values: &[[f64; 3]],
    shape: &[usize],
    scalar: bool,
) -> PyResult<Py<PyAny>> {
    if scalar {
        return Ok(values[0].to_pyarray(py).into_any().unbind());
    }
    let np = py.import("numpy")?;
    let rows: Vec<Vec<f64>> = values.iter().map(|v| v.to_vec()).collect();
    let array = np.call_method1("asarray", (rows,))?;
    let mut output_shape = shape.to_vec();
    output_shape.push(3);
    let tuple = PyTuple::new(py, output_shape)?;
    Ok(array.call_method1("reshape", (tuple,))?.unbind())
}
