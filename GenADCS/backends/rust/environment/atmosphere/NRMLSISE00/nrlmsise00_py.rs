/// Return the NRLMSISE-00 mass density (kg/m^3) at a geodetic point and a UTC time. day_of_year_utc
/// counts from 1 and seconds_utc is the second of that day. altitude_km is the geodetic altitude in
/// km; latitude_deg and longitude_deg are in degrees. f107 is the F10.7 flux of the previous day
/// and f107a its centered 81-day mean (sfu); ap is the daily Ap index. effective_density includes
/// anomalous oxygen (the drag density). A seven-value ap_array selects the storm-time Ap history.
#[pyfunction]
#[pyo3(signature = (day_of_year_utc, seconds_utc, altitude_km, latitude_deg, longitude_deg, f107=150.0, f107a=150.0, ap=4.0, effective_density=true, ap_array=None))]
fn nrlmsise00_density_geodetic(
    day_of_year_utc: i32,
    seconds_utc: f64,
    altitude_km: f64,
    latitude_deg: f64,
    longitude_deg: f64,
    f107: f64,
    f107a: f64,
    ap: f64,
    effective_density: bool,
    ap_array: Option<[f64; 7]>,
) -> PyResult<f64> {
    let ap_history = ap_array.unwrap_or([-1.0; 7]);
    if ap_history.iter().any(|value| !value.is_finite()) {
        return Err(PyValueError::new_err("ap_array must contain finite values"));
    }
    checked_nrlmsise_density(density_geodetic_with_history(
        day_of_year_utc,
        seconds_utc,
        altitude_km,
        latitude_deg,
        longitude_deg,
        f107,
        f107a,
        ap,
        ap_history,
        effective_density,
    ))
    .map_err(PyValueError::new_err)
}

/// Return the NRLMSISE-00 mass density (kg/m^3) at a GCRF position (m) and a Julian date (UTC).
/// f107 is the F10.7 flux of the previous day and f107a its centered 81-day mean (sfu); ap is the
/// daily Ap index. effective_density includes anomalous oxygen (the drag density). A seven-value
/// ap_array selects the storm-time Ap history.
#[pyfunction]
#[pyo3(signature = (position_inertial_m, epoch_jd, f107=150.0, f107a=150.0, ap=4.0, effective_density=true, ap_array=None))]
fn nrlmsise00_density(
    py: Python<'_>,
    position_inertial_m: &PyAny,
    epoch_jd: f64,
    f107: f64,
    f107a: f64,
    ap: f64,
    effective_density: bool,
    ap_array: Option<[f64; 7]>,
) -> PyResult<f64> {
    let values: Vec<f64> = py
        .import("numpy")?
        .call_method1("asarray", (position_inertial_m,))?
        .call_method1("astype", ("float64",))?
        .call_method0("tolist")?
        .extract()?;
    let position: [f64; 3] = values
        .try_into()
        .map_err(|_| PyValueError::new_err("position_inertial_m must be a finite 3-vector"))?;
    if position.iter().any(|value| !value.is_finite()) {
        return Err(PyValueError::new_err(
            "position_inertial_m must be a finite 3-vector",
        ));
    }
    let ap_history = ap_array.unwrap_or([-1.0; 7]);
    if ap_history.iter().any(|value| !value.is_finite()) {
        return Err(PyValueError::new_err("ap_array must contain finite values"));
    }
    density_inertial(
        position,
        epoch_jd,
        f107,
        f107a,
        ap,
        ap_history,
        effective_density,
    )
    .map_err(PyValueError::new_err)
}

/// NRLMSISE-00 atmospheric density model with pinned, recorded or fallback F10.7, F10.7A and Ap
/// indices.
///
/// Choose how the solar and geomagnetic indices are found; all arguments are keyword-only. f107 and
/// f107a (sfu) and ap pin single indices. space_weather is a SpaceWeather record that supplies the
/// indices of the UTC day. An index that is neither pinned nor recorded falls back to 150 sfu for
/// F10.7 and F10.7A and to 4 for Ap.
#[pyclass(name = "NRLMSISE00")]
struct NRLMSISE00 {
    settings: SpaceWeatherIndices,
    record: Option<Py<PySpaceWeather>>,
}

fn pinned_index(value: Option<f64>, name: &str) -> PyResult<f64> {
    match value {
        Some(v) if !v.is_finite() => Err(PyValueError::new_err(format!("{name} must be finite"))),
        Some(v) => Ok(v),
        None => Ok(f64::NAN),
    }
}

fn optional_index(value: f64) -> Option<f64> {
    value.is_finite().then_some(value)
}

#[pymethods]
impl NRLMSISE00 {
    #[new]
    #[pyo3(signature = (*, f107=None, f107a=None, ap=None, space_weather=None))]
    fn new(
        py: Python<'_>,
        f107: Option<f64>,
        f107a: Option<f64>,
        ap: Option<f64>,
        space_weather: Option<Py<PySpaceWeather>>,
    ) -> PyResult<Self> {
        let settings = SpaceWeatherIndices {
            record: space_weather
                .as_ref()
                .map(|record| record.borrow(py).inner.clone()),
            pinned: [
                pinned_index(f107, "f107")?,
                pinned_index(f107a, "f107a")?,
                pinned_index(ap, "ap")?,
            ],
            ..SpaceWeatherIndices::default()
        };
        Ok(Self {
            settings,
            record: space_weather,
        })
    }

    /// F10.7 [sfu] used when neither pinned nor recorded (0.2.2 name).
    #[classattr]
    #[allow(non_snake_case)]
    fn FALLBACK_F107() -> f64 {
        150.0
    }

    /// 81-day mean F10.7 [sfu] used when neither pinned nor recorded.
    #[classattr]
    #[allow(non_snake_case)]
    fn FALLBACK_F107A() -> f64 {
        150.0
    }

    /// Daily Ap used when neither pinned nor recorded.
    #[classattr]
    #[allow(non_snake_case)]
    fn FALLBACK_AP() -> f64 {
        4.0
    }

    #[getter]
    fn f107(&self) -> Option<f64> {
        optional_index(self.settings.pinned[0])
    }

    #[getter]
    fn f107a(&self) -> Option<f64> {
        optional_index(self.settings.pinned[1])
    }

    #[getter]
    fn ap(&self) -> Option<f64> {
        optional_index(self.settings.pinned[2])
    }

    #[getter]
    fn space_weather(&self, py: Python<'_>) -> Option<Py<PySpaceWeather>> {
        self.record.as_ref().map(|record| record.clone_ref(py))
    }

    /// F10.7, F10.7A and daily Ap used at a UTC epoch.
    fn indices(&self, epoch_jd: f64) -> (f64, f64, f64) {
        let [f107, f107a, ap] = self.settings.at(epoch_jd);
        (f107, f107a, ap)
    }

    /// Return the NRLMSISE-00 mass density (kg/m^3) at a GCRF position (m) and a Julian date (UTC)
    /// with the indices of this model. f107, f107a or ap given here replace the model value for
    /// this call only. effective_density includes anomalous oxygen (the drag density) and a
    /// seven-value ap_array selects the storm-time Ap history. With a space-weather record the call
    /// can warn about indices that are outside the record or estimated.
    #[pyo3(signature = (position_inertial_m, epoch_jd, f107=None, f107a=None, ap=None, effective_density=true, ap_array=None))]
    #[allow(clippy::too_many_arguments)]
    fn density(
        slf: PyRef<'_, Self>,
        py: Python<'_>,
        position_inertial_m: &PyAny,
        epoch_jd: f64,
        f107: Option<f64>,
        f107a: Option<f64>,
        ap: Option<f64>,
        effective_density: bool,
        ap_array: Option<[f64; 7]>,
    ) -> PyResult<f64> {
        let [c107, c107a, cap] = slf.settings.at(epoch_jd);
        if slf.record.is_some() {
            // 0.2.2 warned per call; the Python helper owns the messages.
            let own = slf.settings.pinned;
            let pins = (
                f107.or(optional_index(own[0])),
                f107a.or(optional_index(own[1])),
                ap.or(optional_index(own[2])),
            );
            let model: PyObject = slf.into_py(py);
            py.import("GenADCS.backends.shared.space_weather")?
                .getattr("warn_space_weather_use")?
                .call1((model, epoch_jd, epoch_jd, pins))?;
        }
        nrlmsise00_density(
            py,
            position_inertial_m,
            epoch_jd,
            f107.unwrap_or(c107),
            f107a.unwrap_or(c107a),
            ap.unwrap_or(cap),
            effective_density,
            ap_array,
        )
    }

    /// Density at a geodetic point with explicit indices (default 150/150/4);
    /// ignores the model's settings.
    #[staticmethod]
    #[pyo3(signature = (day_of_year_utc, seconds_utc, altitude_km, latitude_deg, longitude_deg, f107=150.0, f107a=150.0, ap=4.0, effective_density=true, ap_array=None))]
    fn density_geodetic(
        day_of_year_utc: i32,
        seconds_utc: f64,
        altitude_km: f64,
        latitude_deg: f64,
        longitude_deg: f64,
        f107: f64,
        f107a: f64,
        ap: f64,
        effective_density: bool,
        ap_array: Option<[f64; 7]>,
    ) -> PyResult<f64> {
        nrlmsise00_density_geodetic(
            day_of_year_utc,
            seconds_utc,
            altitude_km,
            latitude_deg,
            longitude_deg,
            f107,
            f107a,
            ap,
            effective_density,
            ap_array,
        )
    }

    /// Return the velocity of an atmosphere that rotates rigidly with the Earth, in inertial
    /// coordinates (m/s): the cross product of angular_velocity_inertial_rad_s and the
    /// Earth-centered inertial position (m). The default angular velocity is the Earth rotation
    /// rate about the inertial z axis. epoch_jd is not used.
    #[staticmethod]
    #[pyo3(signature = (position_inertial_m, epoch_jd, angular_velocity_inertial_rad_s=None))]
    fn velocity(
        py: Python<'_>,
        position_inertial_m: &PyAny,
        epoch_jd: f64,
        angular_velocity_inertial_rad_s: Option<[f64; 3]>,
    ) -> PyResult<PyObject> {
        co_rotating_atmosphere_velocity(
            py,
            position_inertial_m,
            epoch_jd,
            angular_velocity_inertial_rad_s,
        )
    }
}
