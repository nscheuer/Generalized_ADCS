use crate::attitude_state_py::{array, values};
use pyo3::prelude::*;

/// Internal actuator state: the angular momentum of each reaction wheel.
///
/// Create the state from wheel_momentum, a finite 1D array with one reaction-wheel angular momentum
/// per wheel in N m s. The default is no wheels.
#[pyclass(subclass)]
pub struct InternalState {
    pub wheel_momentum: Vec<f64>,
}

#[pymethods]
impl InternalState {
    #[new]
    #[pyo3(signature = (wheel_momentum=None))]
    fn new(py: Python<'_>, wheel_momentum: Option<&Bound<'_, PyAny>>) -> PyResult<Self> {
        let wheel_momentum = wheel_momentum
            .map(|v| values(py, v, "wheel_momentum", None))
            .transpose()?
            .unwrap_or_default();
        let core = crate::internal_state::InternalState::new(wheel_momentum)
            .map_err(pyo3::exceptions::PyValueError::new_err)?;
        Ok(Self {
            wheel_momentum: core.wheel_momentum,
        })
    }
    /// Read-only momenta in N m s. Assign the complete vector to replace them.
    #[getter]
    fn wheel_momentum(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let momentum = array(py, self.wheel_momentum.clone())?;
        momentum.call_method1(py, "setflags", (false,))?;
        Ok(momentum)
    }
    #[setter]
    fn set_wheel_momentum(&mut self, py: Python<'_>, value: &Bound<'_, PyAny>) -> PyResult<()> {
        self.wheel_momentum = values(py, value, "wheel_momentum", None)?;
        Ok(())
    }
    /// Create the native state from the wheel_momentum (N m s) of a Python-backend InternalState.
    #[staticmethod]
    pub fn from_python(py: Python<'_>, state: &Bound<'_, PyAny>) -> PyResult<Self> {
        Self::new(py, Some(&state.getattr("wheel_momentum")?))
    }
    /// Return a Python-backend InternalState with the same wheel momenta (N m s).
    pub fn to_python(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let cls = py
            .import("GenADCS.backends.python.state")?
            .getattr("InternalState")?;
        Ok(cls
            .call1((array(py, self.wheel_momentum.clone())?,))?
            .into())
    }
}

/// Internal state initialized with one angular momentum per reaction wheel.
///
/// Create the state from a subsystem or from wheel_momentum in N m s, not both. With a subsystem,
/// each wheel's stored h is copied if present and the wheel starts at rest otherwise. wheel_speed
/// (rad/s, one value per wheel, needs a subsystem) takes precedence and gives rotational_inertia
/// times speed for each wheel.
#[pyclass(extends=InternalState)]
pub struct WheelMomentumState;

#[pymethods]
impl WheelMomentumState {
    #[new]
    #[pyo3(signature = (subsystem=None, *, wheel_momentum=None, wheel_speed=None))]
    fn new(
        py: Python<'_>,
        subsystem: Option<&Bound<'_, PyAny>>,
        wheel_momentum: Option<&Bound<'_, PyAny>>,
        wheel_speed: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PyClassInitializer<Self>> {
        if subsystem.is_some() && wheel_momentum.is_some() {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "provide subsystem or wheel_momentum, not both",
            ));
        }
        if wheel_speed.is_some() && subsystem.is_none() {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "wheel_speed requires a subsystem",
            ));
        }
        let values = if let Some(source) = subsystem {
            let wheels = pyo3::types::PyIterator::from_object(
                &source.getattr("reaction_wheels")?,
            )?
            .collect::<PyResult<Vec<_>>>()?;
            let speed = wheel_speed
                .map(|v| values(py, v, "wheel_speed", None))
                .transpose()?;
            if let Some(speeds) = &speed {
                if speeds.len() != wheels.len() {
                    return Err(pyo3::exceptions::PyValueError::new_err(
                        "wheel_speed must have one value per reaction wheel",
                    ));
                }
            }
            // Copy legacy momentum unless explicit speeds override it.
            let mut result = Vec::with_capacity(wheels.len());
            for (i, wheel) in wheels.into_iter().enumerate() {
                if speed.is_none() && wheel.hasattr("h")? {
                    result.push(wheel.getattr("h")?.extract::<f64>()?);
                } else {
                    let inertia = wheel.getattr("rotational_inertia")?.extract::<f64>()?;
                    result.push(speed.as_ref().map_or(0.0, |speeds| inertia * speeds[i]));
                }
            }
            result
        } else if let Some(momentum) = wheel_momentum {
            values(py, momentum, "wheel_momentum", None)?
        } else {
            Vec::new()
        };
        let state = crate::internal_state::InternalState::new(values)
            .map_err(pyo3::exceptions::PyValueError::new_err)?;
        Ok(PyClassInitializer::from(InternalState {
            wheel_momentum: state.wheel_momentum,
        })
        .add_subclass(Self))
    }
    /// Create the native state from the wheel_momentum (N m s) of a Python-backend state.
    #[staticmethod]
    fn from_python(py: Python<'_>, state: &Bound<'_, PyAny>) -> PyResult<Py<Self>> {
        let state = crate::internal_state::InternalState::new(values(
            py,
            &state.getattr("wheel_momentum")?,
            "wheel_momentum",
            None,
        )?)
        .map_err(pyo3::exceptions::PyValueError::new_err)?;
        Py::new(
            py,
            PyClassInitializer::from(InternalState {
                wheel_momentum: state.wheel_momentum,
            })
            .add_subclass(Self),
        )
    }
    /// Return a Python-backend WheelMomentumState with the same wheel momenta (N m s).
    fn to_python(slf: PyRef<'_, Self>, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let base = slf.into_super();
        let cls = py
            .import("GenADCS.backends.python.state")?
            .getattr("WheelMomentumState")?;
        let kwargs = pyo3::types::PyDict::new(py);
        kwargs.set_item("wheel_momentum", base.wheel_momentum.clone())?;
        Ok(cls.call((), Some(&kwargs))?.unbind())
    }
}

#[cfg(test)]
#[path = "../../../tests/backends/rust/state/test_internal_state.rs"]
mod tests;
