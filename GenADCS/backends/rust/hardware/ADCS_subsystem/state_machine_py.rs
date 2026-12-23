use std::collections::BTreeMap;
use std::sync::Arc;

use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::IntoPyObjectExt;
use pyo3::types::{PyDict, PyTuple};

use super::controllers::{Controller, NoController};
use super::controllers::controllers_py::{
    PyAttitudeController, PyBCross, PyBDot, PyLovera, PyMagSpin, PyNoController, PyWisniewski,
    PyWisniewskiPD,
};
use crate::estimator::attitude_estimator::PyAttitudeEstimator;
use super::goals::{Goal, NoGoal};
use super::state_machine::{
    ADCSMode as NativeADCSMode, ADCSStateMachine as NativeADCSStateMachine, ADCSTimelineTarget,
    DeviceMaskSpec, GOAL_NONE, GOAL_PARAM_WIDTH,
};

fn parse_mask(val: &Bound<'_, PyAny>) -> PyResult<DeviceMaskSpec> {
    let mut map = BTreeMap::new();
    if val.is_none() {
        return Ok(map);
    }
    let dict = val.cast::<PyDict>()?;
    for (k, v) in dict.iter() {
        map.insert(k.extract::<String>()?, v.extract::<bool>()?);
    }
    Ok(map)
}

/// One ADCS operating mode: a goal, a controller, an optional estimator and device switches.
///
/// Create a mode with a nonempty name. goal defaults to NoGoal and controller to NoController.
/// estimator, when given, is the attitude estimator of this mode; with reset_estimator true it
/// starts from its own prior when the mode is entered. sensors and actuators map a device key (for
/// example a device name or a class name) to True (switch on) or False (switch off); devices that
/// are not named keep their state. MagSpin with a QuaternionGoal raises ValueError.
#[pyclass(name = "ADCSMode")]
pub struct PyADCSMode {
    pub(crate) inner: NativeADCSMode,
    goal_py: Py<PyAny>,
    controller_py: Py<PyAny>,
    estimator_py: Py<PyAny>,
    sensors_py: Py<PyAny>,
    actuators_py: Py<PyAny>,
}

#[pymethods]
impl PyADCSMode {
    #[new]
    #[pyo3(signature = (name, goal=None, controller=None, estimator=None, reset_estimator=false, sensors=None, actuators=None))]
    fn new(
        py: Python<'_>,
        name: String,
        goal: Option<Py<PyAny>>,
        controller: Option<Py<PyAny>>,
        estimator: Option<Py<PyAny>>,
        reset_estimator: bool,
        sensors: Option<Py<PyAny>>,
        actuators: Option<Py<PyAny>>,
    ) -> PyResult<Self> {
        let goal_py = match goal {
            Some(g) => g,
            None => py
                .import("GenADCS.backends.rust.hardware.ADCS_subsystem.goals")?
                .getattr("NoGoal")?
                .call0()?
                .into_py_any(py)?,
        };
        let ctrl_py = match controller {
            Some(c) => {
                let c_ref = c.bind(py);
                let is_ctrl = c_ref.extract::<PyRef<PyNoController>>().is_ok()
                    || c_ref.extract::<PyRef<PyBDot>>().is_ok()
                    || c_ref.extract::<PyRef<PyBCross>>().is_ok()
                    || c_ref.extract::<PyRef<PyLovera>>().is_ok()
                    || c_ref.extract::<PyRef<PyWisniewski>>().is_ok()
                    || c_ref.extract::<PyRef<PyWisniewskiPD>>().is_ok()
                    || c_ref.extract::<PyRef<PyMagSpin>>().is_ok()
                    || c_ref.extract::<PyRef<PyAttitudeController>>().is_ok();
                if !is_ctrl {
                    return Err(PyTypeError::new_err(
                        "ADCSMode controller must be a Controller instance",
                    ));
                }
                if c_ref.extract::<PyRef<PyMagSpin>>().is_ok()
                    && goal_py.bind(py).get_type().name()? == "QuaternionGoal"
                {
                    return Err(PyValueError::new_err(
                        "MagSpin is a vector-pointing controller and cannot be used with QuaternionGoal",
                    ));
                }
                c
            }
            None => Py::new(py, PyNoController::new())?.into_py_any(py)?,
        };
        let estimator_py = match estimator {
            Some(e) => {
                let e_ref = e.bind(py);
                if !e_ref.is_none() && e_ref.extract::<PyRef<PyAttitudeEstimator>>().is_err() {
                    return Err(PyTypeError::new_err(
                        "ADCSMode estimator must be an AttitudeEstimator instance",
                    ));
                }
                e
            }
            None => py.None(),
        };
        let mission = py.import("GenADCS.backends.shared.mission")?;
        let sensors = mission.call_method1("freeze_mask", (sensors,))?;
        let actuators = mission.call_method1("freeze_mask", (actuators,))?;
        let g_native: Arc<dyn Goal + Send + Sync> = Arc::new(NoGoal);
        let c_native: Arc<dyn Controller> = Arc::new(NoController);
        let inner = NativeADCSMode::new(
            name,
            Some(g_native),
            GOAL_NONE,
            [0.0; GOAL_PARAM_WIDTH],
            "NoGoal".to_string(),
            Some(c_native),
            parse_mask(&sensors)?,
            parse_mask(&actuators)?,
        )
        .map_err(PyValueError::new_err)?
        .with_estimator(None, reset_estimator);
        Ok(Self {
            inner,
            goal_py,
            controller_py: ctrl_py,
            estimator_py,
            sensors_py: sensors.into_py_any(py)?,
            actuators_py: actuators.into_py_any(py)?,
        })
    }

    #[getter]
    fn name(&self) -> String {
        self.inner.name.clone()
    }

    #[getter]
    fn goal(&self, py: Python<'_>) -> Py<PyAny> {
        self.goal_py.clone_ref(py)
    }

    #[getter]
    fn controller(&self, py: Python<'_>) -> Py<PyAny> {
        self.controller_py.clone_ref(py)
    }

    #[getter]
    fn estimator(&self, py: Python<'_>) -> Py<PyAny> {
        self.estimator_py.clone_ref(py)
    }

    #[getter]
    fn reset_estimator(&self) -> bool {
        self.inner.reset_estimator
    }

    #[getter]
    fn sensors(&self, py: Python<'_>) -> Py<PyAny> {
        self.sensors_py.clone_ref(py)
    }

    #[getter]
    fn actuators(&self, py: Python<'_>) -> Py<PyAny> {
        self.actuators_py.clone_ref(py)
    }
}

/// ADCS state machine of one spacecraft: a set of ADCSMode entries, the initial mode and an
/// optional timeline.
///
/// Create the state machine. initial names one of modes, whose names must be unique. timeline is an
/// optional sequence of (time, target) pairs, with time in elapsed seconds (finite, not negative)
/// and target a mode name or a Goal.
#[pyclass(name = "ADCSStateMachine")]
pub struct PyADCSStateMachine {
    pub(crate) inner: NativeADCSStateMachine,
    modes_py: Vec<Py<PyADCSMode>>,
    timeline_py: Py<PyAny>,
}

#[pymethods]
impl PyADCSStateMachine {
    #[new]
    #[pyo3(signature = (initial, modes, timeline=None))]
    fn new(
        py: Python<'_>,
        initial: String,
        modes: Vec<Py<PyADCSMode>>,
        timeline: Option<Py<PyAny>>,
    ) -> PyResult<Self> {
        let timeline = py
            .import("GenADCS.backends.shared.mission")?
            .call_method1("adcs_timeline", (timeline,))?;
        let mut native_tl = Vec::new();
        for item in timeline.try_iter()? {
            let item = item?;
            let tup = item.cast::<PyTuple>()?;
            if tup.len() != 2 {
                return Err(PyValueError::new_err(
                    "ADCS timeline entries must be (time, mode_or_goal)",
                ));
            }
            let t: f64 = tup.get_item(0)?.extract()?;
            if let Ok(m_name) = tup.get_item(1)?.extract::<String>() {
                native_tl.push((t, ADCSTimelineTarget::ModeName(m_name)));
            } else {
                native_tl.push((
                    t,
                    ADCSTimelineTarget::GoalSpec {
                        goal: Arc::new(NoGoal),
                        kind: GOAL_NONE,
                        params: [0.0; GOAL_PARAM_WIDTH],
                        label: "Goal".to_string(),
                    },
                ));
            }
        }
        let native_modes: Vec<NativeADCSMode> =
            modes.iter().map(|m| m.borrow(py).inner.clone()).collect();
        let inner = NativeADCSStateMachine::new(initial, native_modes, native_tl)
            .map_err(PyValueError::new_err)?;
        Ok(Self {
            inner,
            modes_py: modes,
            timeline_py: timeline.into_py_any(py)?,
        })
    }

    #[getter]
    fn initial(&self) -> String {
        self.inner.initial.clone()
    }

    #[getter]
    fn modes(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        Ok(PyTuple::new(py, &self.modes_py)?.into_any().unbind())
    }

    #[getter]
    fn timeline(&self, py: Python<'_>) -> Py<PyAny> {
        self.timeline_py.clone_ref(py)
    }
}

pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyADCSMode>()?;
    module.add_class::<PyADCSStateMachine>()?;
    Ok(())
}
