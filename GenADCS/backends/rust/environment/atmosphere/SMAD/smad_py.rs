fn smad_float_array(
    py: Python<'_>,
    value: &Bound<'_, PyAny>,
) -> PyResult<(usize, Vec<usize>, Vec<f64>)> {
    let array = py
        .import("numpy")?
        .call_method1("asarray", (value,))?
        .call_method1("astype", ("float64",))?;
    let shape: Vec<usize> = array.getattr("shape")?.extract()?;
    let flat: Vec<f64> = array
        .call_method0("ravel")?
        .call_method0("tolist")?
        .extract()?;
    Ok((shape.len(), shape, flat))
}

fn smad_to_numpy(py: Python<'_>, values: &[f64], shape: &[usize]) -> PyResult<Py<PyAny>> {
    Ok(py
        .import("numpy")?
        .call_method1("asarray", (values.to_vec(),))?
        .call_method1("reshape", (shape.to_vec(),))?
        .into())
}

/// Tabulated atmosphere from Space Mission Analysis and Design: the density is interpolated
/// log-linearly in altitude between table nodes and decays exponentially above the last node.
///
/// Create the model from node altitudes altitude_range (km, strictly increasing) and node densities
/// rho_range (kg/m^3, positive). Either argument defaults to the SMAD table.
#[pyclass(name = "SMADAtmosphere")]
struct SMADAtmosphere {
    table: SmadTable,
}

#[pymethods]
impl SMADAtmosphere {
    #[new]
    #[pyo3(signature = (altitude_range=None, rho_range=None))]
    fn new(
        py: Python<'_>,
        altitude_range: Option<&Bound<'_, PyAny>>,
        rho_range: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let ordered = "altitude and density samples must be finite, positive, and strictly ordered";
        let altitude = match altitude_range {
            None => SMAD_ALTITUDE_KM.to_vec(),
            Some(value) => {
                let (ndim, _, flat) = smad_float_array(py, value)?;
                if ndim != 1 {
                    return Err(PyValueError::new_err(ordered));
                }
                flat
            }
        };
        let rho = match rho_range {
            None => SMAD_DENSITY_KG_M3.to_vec(),
            Some(value) => {
                let (ndim, _, flat) = smad_float_array(py, value)?;
                if ndim != 1 {
                    return Err(PyValueError::new_err(ordered));
                }
                flat
            }
        };
        let table = SmadTable::from_tables(altitude, rho).map_err(PyValueError::new_err)?;
        Ok(Self { table })
    }

    /// Density [kg/m^3] at ECI positions [m] of shape (3,) or (N, 3); the epoch is unused.
    #[pyo3(signature = (position_inertial_m, epoch_jd=None))]
    fn density(
        &self,
        py: Python<'_>,
        position_inertial_m: &Bound<'_, PyAny>,
        epoch_jd: Option<f64>,
    ) -> PyResult<Py<PyAny>> {
        let _ = epoch_jd;
        let (ndim, shape, flat) = smad_float_array(py, position_inertial_m)?;
        if !(ndim == 1 || ndim == 2) || shape[ndim - 1] != 3 {
            return Err(PyValueError::new_err(
                "position_inertial_m must have shape (3,) or (N, 3)",
            ));
        }
        let values: Vec<f64> = flat
            .chunks(3)
            .map(|p| self.table.density_inertial([p[0], p[1], p[2]]))
            .collect();
        if ndim == 1 {
            return Ok(values[0].into_py_any(py)?);
        }
        smad_to_numpy(py, &values, &shape[..1])
    }

    /// Density [kg/m^3] at one or more altitudes [km].
    fn interpolate(&self, py: Python<'_>, altitude_km: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let (ndim, shape, flat) = smad_float_array(py, altitude_km)?;
        let values: Vec<f64> = flat
            .iter()
            .map(|h| self.table.density_altitude(*h))
            .collect();
        if ndim == 0 {
            return Ok(values[0].into_py_any(py)?);
        }
        smad_to_numpy(py, &values, &shape)
    }

    #[getter]
    fn altitude_range(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let values = self.table.altitude_km();
        smad_to_numpy(py, values, &[values.len()])
    }

    #[getter]
    fn rho_range(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let values = self.table.density_kg_m3();
        smad_to_numpy(py, values, &[values.len()])
    }

    #[getter]
    fn log_density(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let values = self.table.log_density();
        smad_to_numpy(py, values, &[values.len()])
    }

    /// Return the velocity of an atmosphere that rotates rigidly with the Earth, in inertial
    /// coordinates (m/s): the cross product of angular_velocity_inertial_rad_s and the
    /// Earth-centered inertial position (m). The default angular velocity is the Earth rotation
    /// rate about the inertial z axis. epoch_jd is not used.
    #[staticmethod]
    #[pyo3(signature = (position_inertial_m, epoch_jd, angular_velocity_inertial_rad_s=None))]
    fn velocity(
        py: Python<'_>,
        position_inertial_m: &Bound<'_, PyAny>,
        epoch_jd: f64,
        angular_velocity_inertial_rad_s: Option<[f64; 3]>,
    ) -> PyResult<Py<PyAny>> {
        co_rotating_atmosphere_velocity(
            py,
            position_inertial_m,
            epoch_jd,
            angular_velocity_inertial_rad_s,
        )
    }

    fn __repr__(&self) -> String {
        format!("SMADAtmosphere(n={})", self.table.altitude_km().len())
    }
}

fn register_smad(py: Python<'_>, m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<SMADAtmosphere>()?;
    m.add(
        "SMAD_ALTITUDE_KM",
        smad_to_numpy(py, &SMAD_ALTITUDE_KM, &[25])?,
    )?;
    m.add(
        "SMAD_DENSITY_KG_M3",
        smad_to_numpy(py, &SMAD_DENSITY_KG_M3, &[25])?,
    )?;
    m.add("SMAD_EARTH_RADIUS_KM", SMAD_EARTH_RADIUS_KM)?;
    Ok(())
}
