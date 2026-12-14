use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyList};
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

fn collection(py: Python<'_>, value: Option<PyObject>) -> PyResult<PyObject> {
    match value {
        Some(values) => {
            let items: Vec<PyObject> = values.as_ref(py).extract()?;
            Ok(PyList::new(py, items).into())
        }
        None => Ok(PyList::empty(py).into()),
    }
}

fn items(py: Python<'_>, value: &PyObject) -> PyResult<Vec<PyObject>> {
    value.as_ref(py).extract()
}

#[pyclass(name = "ADCSSubsystem")]
pub struct ADCSSubsystem {
    inner: NativeADCSSubsystem<PyObject, PyObject, PyObject, PyObject, PyObject, PyObject, PyObject, PyObject>,
    reaction_wheels: PyObject,
    magnetorquers: PyObject,
    thrusters: PyObject,
    sensors: PyObject,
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
        reaction_wheels: Option<PyObject>,
        magnetorquers: Option<PyObject>,
        thrusters: Option<PyObject>,
        sensors: Option<PyObject>,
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
        let reaction_wheels = collection(py, reaction_wheels)?;
        let magnetorquers = collection(py, magnetorquers)?;
        let thrusters = collection(py, thrusters)?;
        let sensors = collection(py, sensors)?;
        let wheel_items = items(py, &reaction_wheels)?;
        let torquer_items = items(py, &magnetorquers)?;
        let thruster_items = items(py, &thrusters)?;
        let sensor_items = items(py, &sensors)?;
        let orbit_estimator = orbit_estimator.filter(|value| !value.is_none(py));
        check_orbit_estimator(py, orbit_estimator.as_ref(), &sensor_items)?;
        let inner = NativeADCSSubsystem::with_full_components(
            wheel_items,
            torquer_items,
            thruster_items,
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
            reaction_wheels,
            magnetorquers,
            thrusters,
            sensors,
            estimator_object: estimator,
            state_machine_object: state_machine,
            controller_object: controller,
        })
    }

    #[getter]
    fn reaction_wheels(&self, py: Python<'_>) -> PyObject {
        PyList::new(py, items(py, &self.reaction_wheels).unwrap_or_default()).into()
    }
    #[setter]
    fn set_reaction_wheels(&mut self, py: Python<'_>, value: PyObject) -> PyResult<()> {
        self.inner.reaction_wheels = items(py, &value)?;
        self.reaction_wheels = value;
        Ok(())
    }

    #[getter]
    fn magnetorquers(&self, py: Python<'_>) -> PyObject {
        PyList::new(py, items(py, &self.magnetorquers).unwrap_or_default()).into()
    }
    #[setter]
    fn set_magnetorquers(&mut self, py: Python<'_>, value: PyObject) -> PyResult<()> {
        self.inner.magnetorquers = items(py, &value)?;
        self.magnetorquers = value;
        Ok(())
    }

    #[getter]
    fn thrusters(&self, py: Python<'_>) -> PyObject {
        PyList::new(py, items(py, &self.thrusters).unwrap_or_default()).into()
    }
    #[setter]
    fn set_thrusters(&mut self, py: Python<'_>, value: PyObject) -> PyResult<()> {
        self.inner.thrusters = items(py, &value)?;
        self.thrusters = value;
        Ok(())
    }

    #[getter]
    fn sensors(&self, py: Python<'_>) -> PyObject {
        PyList::new(py, items(py, &self.sensors).unwrap_or_default()).into()
    }
    #[setter]
    fn set_sensors(&mut self, py: Python<'_>, value: PyObject) -> PyResult<()> {
        self.inner.sensors = items(py, &value)?;
        self.sensors = value;
        Ok(())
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
