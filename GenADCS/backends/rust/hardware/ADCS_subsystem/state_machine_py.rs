use std::collections::BTreeMap;
use std::sync::Arc;

use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};

use super::controllers::{Controller, NoController};
use super::controllers::controllers_py::{
    PyAttitudeController, PyBCross, PyBDot, PyLovera, PyMagSpin, PyNoController, PyWisniewski,
};
use crate::estimator::attitude_estimator::PyAttitudeEstimator;
use super::goals::{Goal, NoGoal};
use super::state_machine::{
    ADCSMode as NativeADCSMode, ADCSStateMachine as NativeADCSStateMachine, ADCSTimelineTarget,
    DeviceMaskSpec, GOAL_NONE, GOAL_PARAM_WIDTH,
};

fn parse_mask(obj: Option<&PyAny>) -> PyResult<DeviceMaskSpec> {
    let mut map = BTreeMap::new();
    let Some(val) = obj else {
        return Ok(map);
    };
    if val.is_none() {
        return Ok(map);
    }
    let dict = val.downcast::<PyDict>()?;
    for (k, v) in dict.iter() {
        map.insert(k.extract::<String>()?, v.extract::<bool>()?);
    }
    Ok(map)
}

#[pyclass(name = "ADCSMode")]
#[derive(Clone)]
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
                .into_py(py),
        };
        let ctrl_py = match controller {
            Some(c) => {
                let c_ref = c.as_ref(py);
                let is_ctrl = c_ref.extract::<PyRef<PyNoController>>().is_ok()
                    || c_ref.extract::<PyRef<PyBDot>>().is_ok()
                    || c_ref.extract::<PyRef<PyBCross>>().is_ok()
                    || c_ref.extract::<PyRef<PyLovera>>().is_ok()
                    || c_ref.extract::<PyRef<PyWisniewski>>().is_ok()
                    || c_ref.extract::<PyRef<PyMagSpin>>().is_ok()
                    || c_ref.extract::<PyRef<PyAttitudeController>>().is_ok();
                if !is_ctrl {
                    return Err(PyTypeError::new_err(
                        "ADCSMode controller must be a Controller instance",
                    ));
                }
                if c_ref.extract::<PyRef<PyMagSpin>>().is_ok()
                    && goal_py.as_ref(py).get_type().name()? == "QuaternionGoal"
                {
                    return Err(PyValueError::new_err(
                        "MagSpin is a vector-pointing controller and cannot be used with QuaternionGoal",
                    ));
                }
                c
            }
            None => Py::new(py, PyNoController::new())?.into_py(py),
        };
        let estimator_py = match estimator {
            Some(e) => {
                let e_ref = e.as_ref(py);
                if !e_ref.is_none() && e_ref.extract::<PyRef<PyAttitudeEstimator>>().is_err() {
                    return Err(PyTypeError::new_err(
                        "ADCSMode estimator must be an AttitudeEstimator instance",
                    ));
                }
                e
            }
            None => py.None(),
        };
        let sensors_ref = sensors.as_ref().map(|o| o.as_ref(py));
        let actuators_ref = actuators.as_ref().map(|o| o.as_ref(py));
        let g_native: Arc<dyn Goal + Send + Sync> = Arc::new(NoGoal);
        let c_native: Arc<dyn Controller> = Arc::new(NoController);
        let inner = NativeADCSMode::new(
            name,
            Some(g_native),
            GOAL_NONE,
            [0.0; GOAL_PARAM_WIDTH],
            "NoGoal".to_string(),
            Some(c_native),
            parse_mask(sensors_ref)?,
            parse_mask(actuators_ref)?,
        )
        .map_err(PyValueError::new_err)?
        .with_estimator(None, reset_estimator);
        Ok(Self {
            inner,
            goal_py,
            controller_py: ctrl_py,
            estimator_py,
            sensors_py: sensors.unwrap_or_else(|| py.None()),
            actuators_py: actuators.unwrap_or_else(|| py.None()),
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

#[pyclass(name = "ADCSStateMachine")]
pub struct PyADCSStateMachine {
    pub(crate) inner: NativeADCSStateMachine,
    modes_py: Vec<PyADCSMode>,
    timeline_py: Py<PyAny>,
}

#[pymethods]
impl PyADCSStateMachine {
    #[new]
    #[pyo3(signature = (initial, modes, timeline=None))]
    fn new(
        py: Python<'_>,
        initial: String,
        modes: Vec<PyADCSMode>,
        timeline: Option<Py<PyAny>>,
    ) -> PyResult<Self> {
        let mut native_tl = Vec::new();
        if let Some(ref tl_obj) = timeline {
            let tl = tl_obj.as_ref(py);
            if !tl.is_none() {
                for item in tl.iter()? {
                    let tup = item?.downcast::<PyTuple>()?;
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
            }
        }
        let native_modes: Vec<NativeADCSMode> = modes.iter().map(|m| m.inner.clone()).collect();
        let inner = NativeADCSStateMachine::new(initial, native_modes, native_tl)
            .map_err(PyValueError::new_err)?;
        Ok(Self {
            inner,
            modes_py: modes,
            timeline_py: timeline.unwrap_or_else(|| py.None()),
        })
    }

    #[getter]
    fn initial(&self) -> String {
        self.inner.initial.clone()
    }

    #[getter]
    fn modes(&self) -> Vec<PyADCSMode> {
        self.modes_py.clone()
    }

    #[getter]
    fn timeline(&self, py: Python<'_>) -> Py<PyAny> {
        self.timeline_py.clone_ref(py)
    }
}

pub fn register(module: &PyModule) -> PyResult<()> {
    module.add_class::<PyADCSMode>()?;
    module.add_class::<PyADCSStateMachine>()?;
    Ok(())
}
