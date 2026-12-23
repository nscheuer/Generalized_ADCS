use crate::attitude_state_py::{quaternion, vector3};
use crate::internal_state_py::InternalState;
use crate::orbital_state_py::OrbitalState;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

/// Spacecraft state: attitude, orbit and internal (wheel momentum) states.
///
/// Create a state from an AttitudeState, an OrbitalState and an optional InternalState. The default
/// internal state has no wheels.
#[pyclass]
pub struct State {
    pub attitude: Py<crate::attitude_state_py::AttitudeState>,
    pub orbit: Py<OrbitalState>,
    pub internal: Py<InternalState>,
}

#[pymethods]
impl State {
    #[new]
    #[pyo3(signature = (attitude, orbit, internal=None))]
    fn new(
        py: Python<'_>,
        attitude: Py<crate::attitude_state_py::AttitudeState>,
        orbit: Py<OrbitalState>,
        internal: Option<Py<InternalState>>,
    ) -> PyResult<Self> {
        let internal = match internal {
            Some(value) => value,
            None => Py::new(
                py,
                InternalState {
                    wheel_momentum: Vec::new(),
                },
            )?,
        };
        Ok(Self {
            attitude,
            orbit,
            internal,
        })
    }
    #[getter]
    fn attitude(&self, py: Python<'_>) -> Py<crate::attitude_state_py::AttitudeState> {
        self.attitude.clone_ref(py)
    }
    #[setter]
    fn set_attitude(&mut self, py: Python<'_>, value: Py<crate::attitude_state_py::AttitudeState>) {
        self.attitude = value.clone_ref(py);
    }
    #[getter]
    fn orbit(&self, py: Python<'_>) -> Py<OrbitalState> {
        self.orbit.clone_ref(py)
    }
    #[setter]
    fn set_orbit(&mut self, py: Python<'_>, value: Py<OrbitalState>) {
        self.orbit = value.clone_ref(py);
    }
    #[getter]
    fn internal(&self, py: Python<'_>) -> Py<InternalState> {
        self.internal.clone_ref(py)
    }
    #[setter]
    fn set_internal(&mut self, py: Python<'_>, value: Py<InternalState>) {
        self.internal = value.clone_ref(py);
    }

    /// Return a one-element structured NumPy array with the fields quaternion (unit, scalar-first,
    /// GCRF to body), rates (rad/s), position (m), velocity (m/s) and momentum (N m s).
    /// wheel_count, when given, must equal the number of wheel momenta.
    #[pyo3(signature = (wheel_count=None))]
    fn to_record(&self, py: Python<'_>, wheel_count: Option<isize>) -> PyResult<Py<PyAny>> {
        let attitude = self.attitude.borrow(py);
        let orbit = self.orbit.borrow(py);
        let internal = self.internal.borrow(py);
        let core = crate::state::State::new(
            crate::attitude_state::AttitudeState::new(attitude.orientation, attitude.rates)
                .map_err(PyValueError::new_err)?,
            match (orbit.position, orbit.velocity, orbit.keplerian_elements) {
                (Some(_), Some(_), _) | (_, _, None) => {
                    crate::orbital_state::OrbitalState::new_cartesian(
                        orbit.position,
                        orbit.velocity,
                        orbit.julian_date,
                    )
                }
                (_, _, Some(elements)) => crate::orbital_state::OrbitalState::new_keplerian(
                    elements,
                    orbit.julian_date,
                ),
            }
            .map_err(PyValueError::new_err)?,
            crate::internal_state::InternalState::new(internal.wheel_momentum.clone())
                .map_err(PyValueError::new_err)?,
        );
        if let Some(count) = wheel_count {
            if count < 0 {
                return Err(PyValueError::new_err("wheel_count must be nonnegative"));
            }
            core.validate_wheel_count(count as usize)
                .map_err(PyValueError::new_err)?;
        }
        let np = py.import("numpy")?;
        let fields = vec![
            ("quaternion", "float64", vec![4]),
            ("rates", "float64", vec![3]),
            ("position", "float64", vec![3]),
            ("velocity", "float64", vec![3]),
            ("momentum", "float64", vec![internal.wheel_momentum.len()]),
        ];
        let dtype = np.getattr("dtype")?.call1((fields,))?;
        let kwargs = pyo3::types::PyDict::new(py);
        kwargs.set_item("dtype", dtype)?;
        let record = np.call_method("empty", (1,), Some(&kwargs))?;
        record.set_item(
            "quaternion",
            vec![core
                .normalized_quaternion()
                .map_err(PyValueError::new_err)?],
        )?;
        record.set_item("rates", vec![attitude.rates])?;
        let (position, velocity) = core.cartesian_orbit().map_err(PyValueError::new_err)?;
        record.set_item("position", vec![position])?;
        record.set_item("velocity", vec![velocity])?;
        record.set_item("momentum", vec![core.internal.wheel_momentum])?;
        Ok(record.unbind())
    }

    /// Create a state from a record or one-element array made by to_record, at julian_date (UTC),
    /// with an optional ephemeris model.
    #[staticmethod]
    #[pyo3(signature = (record, julian_date, ephemeris=None))]
    fn from_record(
        py: Python<'_>,
        record: &Bound<'_, PyAny>,
        julian_date: f64,
        ephemeris: Option<Py<PyAny>>,
    ) -> PyResult<Self> {
        // NumPy structured scalars also have a dtype. Indexing one with 0
        // would select its quaternion instead of the whole record.
        let value: Bound<'_, PyAny> = if
            record.is_instance(&py.import("numpy")?.getattr("ndarray")?)?
        {
            record.get_item(0)?
        } else {
            record.clone()
        };
        let attitude = Py::new(
            py,
            crate::attitude_state_py::AttitudeState {
                orientation: quaternion(py, &value.get_item("quaternion")?)?,
                rates: vector3(py, &value.get_item("rates")?, "rates")?,
            },
        )?;
        let orbit = Py::new(
            py,
            OrbitalState::from_cartesian(
                py,
                &value.get_item("position")?,
                &value.get_item("velocity")?,
                julian_date,
                ephemeris,
            )?,
        )?;
        let momentum = crate::attitude_state_py::values(
            py,
            &value.get_item("momentum")?,
            "wheel_momentum",
            None,
        )?;
        let internal = Py::new(
            py,
            InternalState {
                wheel_momentum: momentum,
            },
        )?;
        Ok(Self {
            attitude,
            orbit,
            internal,
        })
    }
    /// Create the native state from a Python-backend State.
    #[staticmethod]
    fn from_python(py: Python<'_>, state: &Bound<'_, PyAny>) -> PyResult<Self> {
        let attitude = Py::new(
            py,
            crate::attitude_state_py::AttitudeState::from_python(py, &state.getattr("attitude")?)?,
        )?;
        let orbit = Py::new(py, OrbitalState::from_python(py, &state.getattr("orbit")?)?)?;
        let internal = Py::new(
            py,
            InternalState::from_python(py, &state.getattr("internal")?)?,
        )?;
        Ok(Self {
            attitude,
            orbit,
            internal,
        })
    }
    /// Return a Python-backend State with the same attitude, orbit and internal states.
    fn to_python(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let cls = py
            .import("GenADCS.backends.python.state")?
            .getattr("State")?;
        Ok(cls
            .call1((
                self.attitude.borrow(py).to_python(py)?,
                self.orbit.borrow(py).to_python(py)?,
                self.internal.borrow(py).to_python(py)?,
            ))?
            .into())
    }
}

#[cfg(test)]
#[path = "../../../tests/backends/rust/state/test_state.rs"]
mod tests;
