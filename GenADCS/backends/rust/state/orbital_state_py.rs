use crate::attitude_state_py::{array, vector3};
use crate::orbital_state::BodyPositionError;
use crate::state_types::{KeplerianElements, Vector3};
use pyo3::exceptions::{PyKeyError, PyValueError};
use pyo3::prelude::*;
use pyo3::IntoPyObjectExt;
use std::collections::HashMap;

/// Orbital state: GCRF position and velocity or Keplerian elements, an epoch and an optional
/// ephemeris.
///
/// Create an orbital state from _position (m) and _velocity (m/s), GCRF 3-vectors or None, at
/// julian_date (UTC). ephemeris is an optional model for celestial body queries; its
/// position(body_id, epoch_jd) takes a TDB Julian date and returns km.
#[pyclass]
pub struct OrbitalState {
    pub position: Option<Vector3>,
    pub velocity: Option<Vector3>,
    pub julian_date: f64,
    pub ephemeris: Option<Py<PyAny>>,
    pub keplerian_elements: Option<KeplerianElements>,
    body_positions: HashMap<String, Py<PyAny>>,
    body_positions_source: Option<(f64, Option<Py<PyAny>>)>,
    // Standalone SGP4 keeps the public Julian date and its rounding error (s).
    #[pyo3(get, set)]
    _sgp4_epoch: Option<(f64, f64)>,
}

#[pymethods]
impl OrbitalState {
    #[new]
    #[pyo3(signature = (_position, _velocity, julian_date, ephemeris=None))]
    fn new(
        py: Python<'_>,
        _position: Option<&Bound<'_, PyAny>>,
        _velocity: Option<&Bound<'_, PyAny>>,
        julian_date: f64,
        ephemeris: Option<Py<PyAny>>,
    ) -> PyResult<Self> {
        Self::build(py, _position, _velocity, julian_date, ephemeris, None)
    }
    /// Create an orbital state from GCRF position (m) and velocity (m/s) at julian_date (UTC), with
    /// an optional ephemeris model.
    #[staticmethod]
    #[pyo3(signature = (position, velocity, julian_date, ephemeris=None))]
    pub fn from_cartesian(
        py: Python<'_>,
        position: &Bound<'_, PyAny>,
        velocity: &Bound<'_, PyAny>,
        julian_date: f64,
        ephemeris: Option<Py<PyAny>>,
    ) -> PyResult<Self> {
        Self::build(
            py,
            Some(position),
            Some(velocity),
            julian_date,
            ephemeris,
            None,
        )
    }
    /// Create an orbital state from classical elements at julian_date (UTC): semi_major_axis in m,
    /// eccentricity, and inclination, ascending_node (right ascension), argument_of_periapsis and
    /// true_anomaly in rad. Position and velocity are derived with Earth's gravitational parameter.
    #[staticmethod]
    #[pyo3(signature = (semi_major_axis, eccentricity, inclination, ascending_node, argument_of_periapsis, true_anomaly, julian_date, ephemeris=None))]
    pub fn from_keplerian(
        py: Python<'_>,
        semi_major_axis: f64,
        eccentricity: f64,
        inclination: f64,
        ascending_node: f64,
        argument_of_periapsis: f64,
        true_anomaly: f64,
        julian_date: f64,
        ephemeris: Option<Py<PyAny>>,
    ) -> PyResult<Self> {
        Self::build(
            py,
            None,
            None,
            julian_date,
            ephemeris,
            Some([
                semi_major_axis,
                eccentricity,
                inclination,
                ascending_node,
                argument_of_periapsis,
                true_anomaly,
            ]),
        )
    }
    /// Create an orbital state by evaluating a TLE with SGP4 at julian_date (UTC, default the TLE
    /// epoch). The TEME output is rotated to GCRF position (m) and velocity (m/s).
    #[staticmethod]
    #[pyo3(signature = (line1, line2, julian_date=None, ephemeris=None))]
    pub fn from_tle(
        py: Python<'_>,
        line1: &str,
        line2: &str,
        julian_date: Option<f64>,
        ephemeris: Option<Py<PyAny>>,
    ) -> PyResult<Self> {
        let core = crate::orbital_state::OrbitalState::from_tle(line1, line2, julian_date)
            .map_err(PyValueError::new_err)?;
        let _ = py;
        Ok(Self {
            position: core.position,
            velocity: core.velocity,
            julian_date: core.julian_date,
            ephemeris,
            keplerian_elements: None,
            body_positions: HashMap::new(),
            body_positions_source: None,
            _sgp4_epoch: None,
        })
    }
    /// Return (line1, line2), an approximate two-line element set of the osculating state with a
    /// zero drag term; it is not an SGP4 fit. satellite_number is the catalogue number, 0 to 99999,
    /// and classification is U, C or S.
    #[pyo3(signature = (*, satellite_number=99999, classification="U"))]
    fn to_tle(&self, satellite_number: i64, classification: &str) -> PyResult<(String, String)> {
        let mut chars = classification.chars();
        let class = match (chars.next(), chars.next()) {
            (Some(c), None) => c,
            _ => {
                return Err(PyValueError::new_err(
                    "classification must be 'U', 'C', or 'S'",
                ))
            }
        };
        let core = crate::orbital_state::OrbitalState {
            position: self.position,
            velocity: self.velocity,
            julian_date: self.julian_date,
            keplerian_elements: self.keplerian_elements,
        };
        core.to_tle(satellite_number, class)
            .map_err(PyValueError::new_err)
    }
    #[getter(_position)]
    fn get_position(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        option_vec3(py, self.position)
    }
    #[setter(_position)]
    fn set_position(&mut self, py: Python<'_>, value: Option<&Bound<'_, PyAny>>) -> PyResult<()> {
        self.position = optional_vec3(py, value, "position")?;
        Ok(())
    }
    #[getter(_velocity)]
    fn get_velocity(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        option_vec3(py, self.velocity)
    }
    #[setter(_velocity)]
    fn set_velocity(&mut self, py: Python<'_>, value: Option<&Bound<'_, PyAny>>) -> PyResult<()> {
        self.velocity = optional_vec3(py, value, "velocity")?;
        Ok(())
    }
    #[getter]
    pub fn position(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        array(py, self.cartesian_vectors()?.0)
    }
    #[getter]
    pub fn velocity(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        array(py, self.cartesian_vectors()?.1)
    }
    /// Return (semi_major_axis, eccentricity, inclination, ascending_node, argument_of_periapsis,
    /// true_anomaly) in m and rad (Vallado's RV2COE). mu is the gravitational parameter in m^3/s^2.
    #[pyo3(signature = (*, mu=crate::orbital_state::EARTH_MU))]
    pub fn to_keplerian(&self, mu: f64) -> PyResult<(f64, f64, f64, f64, f64, f64)> {
        let (position, velocity) = self.cartesian_vectors()?;
        let e = crate::orbital_state::cartesian_to_keplerian(position, velocity, mu)
            .map_err(PyValueError::new_err)?;
        Ok((e[0], e[1], e[2], e[3], e[4], e[5]))
    }
    #[getter]
    fn julian_date(&self) -> f64 {
        self.julian_date
    }
    #[setter]
    fn set_julian_date(&mut self, value: f64) {
        self.julian_date = value;
    }
    #[getter]
    fn ephemeris(&self, py: Python<'_>) -> Py<PyAny> {
        self.ephemeris
            .as_ref()
            .map_or_else(|| py.None(), |v| v.clone_ref(py))
    }
    #[setter]
    fn set_ephemeris(&mut self, value: Option<Py<PyAny>>) {
        self.ephemeris = value;
    }
    #[getter(_keplerian_elements)]
    fn get_keplerian_elements(&self, py: Python<'_>) -> Py<PyAny> {
        match &self.keplerian_elements {
            Some(values) => values
                .clone()
                .into_py_any(py)
                .expect("keplerian elements convert"),
            None => py.None(),
        }
    }
    /// Return the Earth-centered position (m) of a celestial body at the state epoch. body is sun,
    /// earth, moon or an integer body id. The UTC julian_date is converted to TDB for the ephemeris
    /// query and the result from km to m. Results are cached until julian_date or ephemeris
    /// changes.
    fn body_position(&mut self, py: Python<'_>, body: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let key = format!(
            "{}:{}",
            body.get_type().str()?.to_str()?,
            body.str()?.to_str()?
        );
        let current = self
            .body_positions_source
            .as_ref()
            .is_some_and(|(jd, source)| {
                *jd == self.julian_date
                    && source.as_ref().map(|v| v.as_ptr())
                        == self.ephemeris.as_ref().map(|v| v.as_ptr())
            });
        if !current {
            self.body_positions.clear();
            self.body_positions_source = Some((
                self.julian_date,
                self.ephemeris.as_ref().map(|v| v.clone_ref(py)),
            ));
        }
        if let Some(value) = self.body_positions.get(&key) {
            return Ok(value.clone_ref(py));
        }
        let ephemeris = self
            .ephemeris
            .as_ref()
            .ok_or_else(|| PyValueError::new_err("an ephemeris must be configured"))?;
        let body_id = if let Ok(name) = body.extract::<String>() {
            match name.to_lowercase().as_str() {
                "sun" => 0,
                "earth" => 1,
                "moon" => 2,
                other => return Err(PyKeyError::new_err(other.to_string())),
            }
        } else {
            body.extract::<i32>()?
        };
        let position = self
            .core()
            .body_position(body_id, |id, tdb_jd| {
                let value = ephemeris.bind(py).call_method1("position", (id, tdb_jd))?;
                vector3(py, &value, "body position")
            })
            .map_err(|error| match error {
                BodyPositionError::Epoch(message) => PyValueError::new_err(message),
                BodyPositionError::Ephemeris(error) => error,
            })?;
        let result = array(py, position)?;
        self.body_positions.insert(key, result.clone_ref(py));
        Ok(result)
    }
    #[getter]
    fn sun_position(&mut self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.body_position(py, &pyo3::types::PyString::new(py, "sun"))
    }
    #[getter]
    fn earth_position(&mut self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.body_position(py, &pyo3::types::PyString::new(py, "earth"))
    }
    #[getter]
    fn moon_position(&mut self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.body_position(py, &pyo3::types::PyString::new(py, "moon"))
    }
    /// Create the native state from a Python-backend OrbitalState: its vectors or Keplerian
    /// elements, epoch and ephemeris.
    #[staticmethod]
    pub fn from_python(py: Python<'_>, state: &Bound<'_, PyAny>) -> PyResult<Self> {
        let elements = state.getattr("_keplerian_elements")?;
        let jd = state.getattr("julian_date")?.extract::<f64>()?;
        let ephem = state.getattr("ephemeris")?;
        let ephem = if ephem.is_none() {
            None
        } else {
            Some(ephem.into_py_any(py)?)
        };
        let mut orbit = if elements.is_none() {
            Self::build(
                py,
                Some(&state.getattr("_position")?),
                Some(&state.getattr("_velocity")?),
                jd,
                ephem,
                None,
            )
        } else {
            let el: Vec<f64> = elements.extract()?;
            let el: KeplerianElements = el
                .try_into()
                .map_err(|_| PyValueError::new_err("expected six Keplerian elements"))?;
            Self::build(py, None, None, jd, ephem, Some(el))
        }?;
        if state.hasattr("_sgp4_epoch")? {
            orbit._sgp4_epoch = state.getattr("_sgp4_epoch")?.extract()?;
        }
        Ok(orbit)
    }
    /// Return a Python-backend OrbitalState with the same vectors or Keplerian elements, epoch and
    /// ephemeris.
    pub fn to_python(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let cls = py
            .import("GenADCS.backends.python.state")?
            .getattr("OrbitalState")?;
        let ephem = self
            .ephemeris
            .as_ref()
            .map_or_else(|| py.None(), |v| v.clone_ref(py));
        if let Some(e) = self.keplerian_elements {
            Ok(cls
                .call_method1(
                    "from_keplerian",
                    (e[0], e[1], e[2], e[3], e[4], e[5], self.julian_date, ephem),
                )?
                .into())
        } else {
            let orbit = cls.call1((
                option_vec3(py, self.position)?,
                option_vec3(py, self.velocity)?,
                self.julian_date,
                ephem,
            ))?;
            if let Some(epoch) = self._sgp4_epoch {
                orbit.setattr("_sgp4_epoch", epoch)?;
            }
            Ok(orbit.into())
        }
    }
}

impl OrbitalState {
    fn core(&self) -> crate::orbital_state::OrbitalState {
        crate::orbital_state::OrbitalState {
            position: self.position,
            velocity: self.velocity,
            julian_date: self.julian_date,
            keplerian_elements: self.keplerian_elements,
        }
    }

    fn cartesian_vectors(&self) -> PyResult<(Vector3, Vector3)> {
        self.core().cartesian().map_err(PyValueError::new_err)
    }

    fn build(
        py: Python<'_>,
        p: Option<&Bound<'_, PyAny>>,
        v: Option<&Bound<'_, PyAny>>,
        jd: f64,
        ephemeris: Option<Py<PyAny>>,
        elements: Option<KeplerianElements>,
    ) -> PyResult<Self> {
        let position = optional_vec3(py, p, "position")?;
        let velocity = optional_vec3(py, v, "velocity")?;
        let core = match elements {
            Some(elements) => crate::orbital_state::OrbitalState::new_keplerian(elements, jd),
            None => crate::orbital_state::OrbitalState::new_cartesian(position, velocity, jd),
        }
        .map_err(PyValueError::new_err)?;
        Ok(Self {
            position: core.position,
            velocity: core.velocity,
            julian_date: core.julian_date,
            ephemeris,
            keplerian_elements: core.keplerian_elements,
            body_positions: HashMap::new(),
            body_positions_source: None,
            _sgp4_epoch: None,
        })
    }
}
fn optional_vec3(
    py: Python<'_>,
    value: Option<&Bound<'_, PyAny>>,
    name: &str,
) -> PyResult<Option<Vector3>> {
    value.map(|v| vector3(py, v, name)).transpose()
}
fn option_vec3(py: Python<'_>, value: Option<Vector3>) -> PyResult<Py<PyAny>> {
    match value {
        Some(v) => array(py, v),
        None => Ok(py.None()),
    }
}

#[cfg(test)]
#[path = "../../../tests/backends/rust/state/test_orbital_state.rs"]
mod tests;
