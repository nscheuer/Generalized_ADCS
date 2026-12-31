use adcs_subsystem::state_layout::{BASE_SIZE, POSITION, VELOCITY};

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use super::sgp4_orbital_propagator::{
    check_sgp4, integrate_sgp4_from_epoch, integrate_sgp4_native, sgp4_gcrf, sgp4_orbit_at,
    sgp4_teme, Sgp4Record,
};
use super::tle;

fn value_error(error: String) -> PyErr {
    PyValueError::new_err(error)
}

fn vec3(values: Vec<f64>, name: &str) -> PyResult<[f64; 3]> {
    values
        .try_into()
        .map_err(|_| PyValueError::new_err(format!("{name} must have three components")))
}

fn classification_char(value: &str) -> PyResult<char> {
    let mut chars = value.chars();
    match (chars.next(), chars.next()) {
        (Some(c), None) => Ok(c),
        _ => Err(PyValueError::new_err(
            "classification must be 'U', 'C', or 'S'",
        )),
    }
}

/// Native SGP4 propagator holding an initialised record.
#[pyclass(name = "SGP4OrbitPropagator")]
pub(crate) struct Sgp4OrbitPropagatorPy {
    dt: f64,
    record: Sgp4Record,
}

#[pymethods]
impl Sgp4OrbitPropagatorPy {
    #[new]
    fn new(dt: f64, line1: &str, line2: &str) -> PyResult<Self> {
        if !dt.is_finite() || dt <= 0.0 {
            return Err(PyValueError::new_err(
                "dt must be finite and positive seconds",
            ));
        }
        let record = tle::tle_record(line1, line2, true).map_err(value_error)?;
        check_sgp4(record.init_error).map_err(value_error)?;
        Ok(Self { dt, record })
    }
    #[getter]
    fn dt(&self) -> f64 {
        self.dt
    }
    #[getter]
    fn epoch_jd(&self) -> f64 {
        self.record.elements.epoch_jd
    }
    /// Advance the GCRF orbit one step from a UTC Julian date.
    #[pyo3(signature=(y, julian_date, residual_s=0.0))]
    fn step(&self, y: Vec<f64>, julian_date: f64, residual_s: f64) -> PyResult<Vec<f64>> {
        if y.len() < BASE_SIZE {
            return Err(PyValueError::new_err(
                "packed state must contain at least 13 values",
            ));
        }
        let (r, v) =
            sgp4_orbit_at(&self.record, julian_date, residual_s + self.dt).map_err(value_error)?;
        let mut out = y;
        out[POSITION..VELOCITY].copy_from_slice(&r);
        out[VELOCITY..BASE_SIZE].copy_from_slice(&v);
        Ok(out)
    }
    /// Propagate the GCRF orbit for tf seconds from a UTC Julian date.
    #[pyo3(signature=(y, julian_date, tf, record_every=1, residual_s=0.0))]
    fn integrate(
        &self,
        py: Python<'_>,
        y: Vec<f64>,
        julian_date: f64,
        tf: f64,
        record_every: usize,
        residual_s: f64,
    ) -> PyResult<(Vec<f64>, Vec<Vec<f64>>)> {
        let record = self.record.clone();
        let dt = self.dt;
        py.detach(move || {
            if residual_s == 0.0 {
                integrate_sgp4_native(y, julian_date, dt, tf, record_every, &record)
            } else {
                integrate_sgp4_from_epoch(y, julian_date, residual_s, dt, tf, record_every, &record)
            }
        })
        .map_err(value_error)
    }
}

/// Return SGP4 status and TEME position (km) and velocity (km/s) at tsince minutes.
#[pyfunction]
#[pyo3(signature=(line1, line2, tsince, verify_checksum=true))]
fn sgp4_tle_teme(
    line1: &str,
    line2: &str,
    tsince: f64,
    verify_checksum: bool,
) -> PyResult<(i32, Vec<f64>, Vec<f64>)> {
    let record = tle::tle_record(line1, line2, verify_checksum).map_err(value_error)?;
    let (code, r, v) = sgp4_teme(&record, tsince);
    Ok((code, r.to_vec(), v.to_vec()))
}

/// Return SGP4 status and GCRF position (m) and velocity (m/s) at UTC Julian date jd_utc.
#[pyfunction]
fn sgp4_tle_gcrf(line1: &str, line2: &str, jd_utc: f64) -> PyResult<(i32, Vec<f64>, Vec<f64>)> {
    let record = tle::tle_record(line1, line2, true).map_err(value_error)?;
    let (code, r, v) = sgp4_gcrf(&record, jd_utc).map_err(value_error)?;
    Ok((code, r.to_vec(), v.to_vec()))
}

/// Parse two TLE lines into mean elements with a UTC Julian date epoch.
#[pyfunction]
#[pyo3(signature=(line1, line2, verify_checksum=true))]
fn parse_tle(
    py: Python<'_>,
    line1: &str,
    line2: &str,
    verify_checksum: bool,
) -> PyResult<Py<PyAny>> {
    let t = tle::parse_tle(line1, line2, verify_checksum).map_err(value_error)?;
    let out = PyDict::new(py);
    out.set_item("satnum", t.satnum)?;
    out.set_item("classification", t.classification.to_string())?;
    let e = t.elements;
    for (key, value) in [
        ("epoch_jd", e.epoch_jd),
        ("bstar", e.bstar),
        ("ndot", e.ndot),
        ("nddot", e.nddot),
        ("ecco", e.ecco),
        ("argpo", e.argpo),
        ("inclo", e.inclo),
        ("mo", e.mo),
        ("no_kozai", e.no_kozai),
        ("nodeo", e.nodeo),
    ] {
        out.set_item(key, value)?;
    }
    Ok(out.into())
}

/// Compute the checksum digit for one TLE line.
#[pyfunction]
fn tle_checksum(line: &str) -> u32 {
    tle::tle_checksum(line)
}

/// Format a B* drag term (inverse Earth radii) for a TLE.
#[pyfunction]
fn tle_bstar_field(value: f64) -> PyResult<String> {
    tle::tle_bstar_field(value).map_err(value_error)
}

/// Format a TLE from UTC Julian date, angles (rad) and mean motion (rev/day).
#[pyfunction]
#[pyo3(signature=(epoch_jd, inclination, ascending_node, eccentricity, argument_of_periapsis, mean_anomaly, mean_motion_rev_per_day, *, bstar=0.0, satellite_number=99999, classification="U"))]
fn format_tle(
    epoch_jd: f64,
    inclination: f64,
    ascending_node: f64,
    eccentricity: f64,
    argument_of_periapsis: f64,
    mean_anomaly: f64,
    mean_motion_rev_per_day: f64,
    bstar: f64,
    satellite_number: i64,
    classification: &str,
) -> PyResult<(String, String)> {
    tle::format_tle(
        epoch_jd,
        inclination,
        ascending_node,
        eccentricity,
        argument_of_periapsis,
        mean_anomaly,
        mean_motion_rev_per_day,
        bstar,
        satellite_number,
        classification_char(classification)?,
    )
    .map_err(value_error)
}

/// Estimate B* from panel areas (m^2), drag coefficients and spacecraft mass (kg).
#[pyfunction]
fn average_bstar(areas: Vec<f64>, drag_coefficients: Vec<f64>, mass: f64) -> PyResult<f64> {
    tle::average_bstar(&areas, &drag_coefficients, mass).map_err(value_error)
}

/// Fit a TLE to GCRF position (m) and velocity (m/s) at the supplied UTC Julian date.
#[pyfunction]
#[pyo3(signature=(position, velocity, julian_date, bstar=0.0, fit_iterations=20, fit_tol_m=20.0, residual_s=0.0))]
fn fit_tle(
    position: Vec<f64>,
    velocity: Vec<f64>,
    julian_date: f64,
    bstar: f64,
    fit_iterations: usize,
    fit_tol_m: f64,
    residual_s: f64,
) -> PyResult<((String, String), f64, usize)> {
    let fit = tle::fit_tle_from_epoch(
        vec3(position, "position")?,
        vec3(velocity, "velocity")?,
        julian_date,
        bstar,
        fit_iterations,
        fit_tol_m,
        residual_s,
    )
    .map_err(value_error)?;
    Ok((fit.lines, fit.residual_m, fit.passes))
}

/// Return (line1, line2), an approximate two-line element set from the osculating elements of
/// position (m) and velocity (m/s) at the UTC Julian date julian_date, with a zero drag term; it is
/// not an SGP4 fit.
#[pyfunction]
#[pyo3(signature=(position, velocity, julian_date, satellite_number=99999, classification="U"))]
fn osculating_tle(
    position: Vec<f64>,
    velocity: Vec<f64>,
    julian_date: f64,
    satellite_number: i64,
    classification: &str,
) -> PyResult<(String, String)> {
    tle::osculating_tle(
        vec3(position, "position")?,
        vec3(velocity, "velocity")?,
        julian_date,
        satellite_number,
        classification_char(classification)?,
    )
    .map_err(value_error)
}

pub(crate) fn register_sgp4(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Sgp4OrbitPropagatorPy>()?;
    m.add_function(wrap_pyfunction!(sgp4_tle_teme, m)?)?;
    m.add_function(wrap_pyfunction!(sgp4_tle_gcrf, m)?)?;
    m.add_function(wrap_pyfunction!(parse_tle, m)?)?;
    m.add_function(wrap_pyfunction!(tle_checksum, m)?)?;
    m.add_function(wrap_pyfunction!(tle_bstar_field, m)?)?;
    m.add_function(wrap_pyfunction!(format_tle, m)?)?;
    m.add_function(wrap_pyfunction!(average_bstar, m)?)?;
    m.add_function(wrap_pyfunction!(fit_tle, m)?)?;
    m.add_function(wrap_pyfunction!(osculating_tle, m)?)?;
    Ok(())
}
