use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyTuple};
use pyo3::PyTypeInfo;

use super::adcs_subsystem::ADCSSubsystem as NativeADCSSubsystem;
use super::estimator::attitude_estimator::PyAttitudeEstimator;
use super::estimator::orbit_estimator::PyOrbitEstimator;

fn positive_integer(value: &PyAny) -> PyResult<usize> {
    if value.is_instance_of::<PyBool>() {
        return Err(PyValueError::new_err("N must be a positive integer"));
    }
    let value = value
        .extract::<i64>()
        .map_err(|_| PyValueError::new_err("N must be a positive integer"))?;
    if value < 1 {
        return Err(PyValueError::new_err("N must be a positive integer"));
    }
    usize::try_from(value).map_err(|_| PyValueError::new_err("N must be a positive integer"))
}

/// Sensors, actuators, estimators and controller of one spacecraft.
///
/// Create the subsystem from sequences of reaction wheels, magnetorquers, thrusters and sensors;
/// their order sets the order of the readings and commands. N is the number of solver steps between
/// ADCS ticks (a positive integer). estimator and controller are the subsystem defaults, and
/// state_machine can select others by mode. orbit_estimator requires a GNSS sensor; with
/// use_estimated_orbit true (default), attitude references use its orbit estimate.
#[pyclass(name = "ADCSSubsystem")]
pub struct ADCSSubsystem {
    inner: NativeADCSSubsystem<PyObject, PyObject, PyObject, PyObject, PyObject, PyObject, PyObject, PyObject>,
    estimator_object: Option<PyObject>,
    state_machine_object: Option<PyObject>,
    controller_object: Option<PyObject>,
}

fn check_orbit_estimator(py: Python<'_>, value: Option<&PyObject>, sensors: &[PyObject]) -> PyResult<()> {
    let Some(object) = value else {
        return Ok(());
    };
    if !object.as_ref(py).is_instance(PyOrbitEstimator::type_object(py))? {
        return Err(PyTypeError::new_err("orbit_estimator must be an OrbitEstimator"));
    }
    for sensor in sensors {
        if sensor.as_ref(py).get_type().name()? == "GNSS" {
            return Ok(());
        }
    }
    Err(PyValueError::new_err("an orbit estimator requires at least one GNSS sensor"))
}

#[pymethods]
impl ADCSSubsystem {
    #[new]
    #[pyo3(signature = (reaction_wheels=None, magnetorquers=None, thrusters=None, sensors=None, N=1, estimator=None, state_machine=None, controller=None, orbit_estimator=None, use_estimated_orbit=true))]
    #[allow(non_snake_case)]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        reaction_wheels: Option<Vec<PyObject>>,
        magnetorquers: Option<Vec<PyObject>>,
        thrusters: Option<Vec<PyObject>>,
        sensors: Option<Vec<PyObject>>,
        #[pyo3(from_py_with = "positive_integer")] N: usize,
        estimator: Option<PyObject>,
        state_machine: Option<PyObject>,
        controller: Option<PyObject>,
        orbit_estimator: Option<PyObject>,
        use_estimated_orbit: bool,
    ) -> PyResult<Self> {
        let n = N;
        if let Some(ref object) = estimator {
            if !object
                .as_ref(py)
                .is_instance(PyAttitudeEstimator::type_object(py))?
            {
                return Err(PyTypeError::new_err(
                    "estimator must be an AttitudeEstimator",
                ));
            }
        }
        let sensor_items = sensors.unwrap_or_default();
        let orbit_estimator = orbit_estimator.filter(|value| !value.is_none(py));
        check_orbit_estimator(py, orbit_estimator.as_ref(), &sensor_items)?;
        let inner = NativeADCSSubsystem::with_full_components(
            reaction_wheels.unwrap_or_default(),
            magnetorquers.unwrap_or_default(),
            thrusters.unwrap_or_default(),
            sensor_items,
            n,
            estimator.as_ref().map(|value| value.clone_ref(py)),
            state_machine.as_ref().map(|value| value.clone_ref(py)),
            controller.as_ref().map(|value| value.clone_ref(py)),
        )
        .map_err(PyValueError::new_err)?
        .with_orbit_estimator(orbit_estimator, use_estimated_orbit);
        Ok(Self {
            inner,
            estimator_object: estimator,
            state_machine_object: state_machine,
            controller_object: controller,
        })
    }

    #[getter]
    fn reaction_wheels(&self, py: Python<'_>) -> PyObject {
        PyTuple::new(py, &self.inner.reaction_wheels).into()
    }
    #[setter]
    fn set_reaction_wheels(&mut self, value: Vec<PyObject>) {
        self.inner.reaction_wheels = value;
    }

    #[getter]
    fn magnetorquers(&self, py: Python<'_>) -> PyObject {
        PyTuple::new(py, &self.inner.magnetorquers).into()
    }
    #[setter]
    fn set_magnetorquers(&mut self, value: Vec<PyObject>) {
        self.inner.magnetorquers = value;
    }

    #[getter]
    fn thrusters(&self, py: Python<'_>) -> PyObject {
        PyTuple::new(py, &self.inner.thrusters).into()
    }
    #[setter]
    fn set_thrusters(&mut self, value: Vec<PyObject>) {
        self.inner.thrusters = value;
    }

    #[getter]
    fn sensors(&self, py: Python<'_>) -> PyObject {
        PyTuple::new(py, &self.inner.sensors).into()
    }
    #[setter]
    fn set_sensors(&mut self, value: Vec<PyObject>) {
        self.inner.sensors = value;
    }

    #[getter]
    #[allow(non_snake_case)]
    fn N(&self) -> usize {
        self.inner.N
    }
    #[setter]
    #[allow(non_snake_case)]
    fn set_N(&mut self, value: &PyAny) -> PyResult<()> {
        self.inner.N = positive_integer(value)?;
        Ok(())
    }

    #[getter]
    fn estimator(&self, py: Python<'_>) -> PyObject {
        self.estimator_object
            .as_ref()
            .map(|value| value.clone_ref(py))
            .unwrap_or_else(|| py.None())
    }
    #[setter]
    fn set_estimator(&mut self, py: Python<'_>, value: &PyAny) {
        self.estimator_object = if value.is_none() {
            None
        } else {
            Some(value.into_py(py))
        };
        self.inner.estimator = self
            .estimator_object
            .as_ref()
            .map(|object| object.clone_ref(py));
    }

    #[getter]
    fn orbit_estimator(&self, py: Python<'_>) -> PyObject {
        self.inner
            .orbit_estimator
            .as_ref()
            .map(|value| value.clone_ref(py))
            .unwrap_or_else(|| py.None())
    }
    #[setter]
    fn set_orbit_estimator(&mut self, py: Python<'_>, value: &PyAny) -> PyResult<()> {
        let object = if value.is_none() { None } else { Some(value.into_py(py)) };
        check_orbit_estimator(py, object.as_ref(), &self.inner.sensors)?;
        self.inner.orbit_estimator = object;
        Ok(())
    }

    #[getter]
    fn use_estimated_orbit(&self) -> bool {
        self.inner.use_estimated_orbit
    }
    #[setter]
    fn set_use_estimated_orbit(&mut self, value: bool) {
        self.inner.use_estimated_orbit = value;
    }

    #[getter]
    fn state_machine(&self, py: Python<'_>) -> PyObject {
        self.state_machine_object
            .as_ref()
            .map(|value| value.clone_ref(py))
            .unwrap_or_else(|| py.None())
    }
    #[setter]
    fn set_state_machine(&mut self, py: Python<'_>, value: &PyAny) {
        self.state_machine_object = if value.is_none() {
            None
        } else {
            Some(value.into_py(py))
        };
        self.inner.state_machine = self
            .state_machine_object
            .as_ref()
            .map(|object| object.clone_ref(py));
    }

    #[getter]
    fn controller(&self, py: Python<'_>) -> PyObject {
        self.controller_object
            .as_ref()
            .map(|value| value.clone_ref(py))
            .unwrap_or_else(|| py.None())
    }
    #[setter]
    fn set_controller(&mut self, py: Python<'_>, value: &PyAny) {
        self.controller_object = if value.is_none() {
            None
        } else {
            Some(value.into_py(py))
        };
        self.inner.controller = self
            .controller_object
            .as_ref()
            .map(|object| object.clone_ref(py));
    }
}
