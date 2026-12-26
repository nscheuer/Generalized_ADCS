use std::collections::BTreeMap;
use std::sync::Arc;

use adcs_subsystem::goals::goals_py::altitude_km;
use adcs_subsystem::goals::{Goal, NoGoal};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyInt, PyIterator, PyTuple};
use pyo3::IntoPyObjectExt;

use super::fdir::{
    ACEMonitor as NativeACEMonitor, AngularRateMonitor as NativeAngularRateMonitor,
    CovarianceMonitor as NativeCovarianceMonitor, FdirMonitorSpec,
    WheelSaturationMonitor as NativeWheelSaturationMonitor, FDIR as NativeFDIR,
};
use super::obc_subsystem::OBCSubsystem as NativeOBCSubsystem;
use super::state_machine::{
    ADCSBinding, After as NativeAfter, And as NativeAnd, Completion as NativeCompletion,
    EstimatorFailed as NativeEstimatorFailed, EstimatorValid as NativeEstimatorValid,
    FDIRTriggered as NativeFDIRTriggered,
    GroundStationElevationAbove as NativeGroundStationElevationAbove, HardwareMaskSpec,
    HoldFor as NativeHoldFor, InEclipse as NativeInEclipse, InFOV as NativeInFOV,
    MissionTimeAfter as NativeMissionTimeAfter, Mode as NativeMode, ModeBindings, Not as NativeNot,
    Or as NativeOr, StateMachine as NativeStateMachine, SunAngleAbove as NativeSunAngleAbove,
    SunAngleBelow as NativeSunAngleBelow, Telecommand as NativeTelecommand,
    ThresholdTrigger as NativeThresholdTrigger, TimelineEntry, Transition as NativeTransition,
    Trigger as NativeTrigger, Unavailable as NativeUnavailable,
};

fn parse_mask(val: &Bound<'_, PyAny>) -> PyResult<Option<HardwareMaskSpec>> {
    if val.is_none() {
        return Ok(None);
    }
    let dict = val.cast::<PyDict>()?;
    let mut map = BTreeMap::new();
    for (k, v) in dict.iter() {
        map.insert(k.extract::<String>()?, v.extract::<bool>()?);
    }
    Ok(Some(map))
}

fn parse_goal_placeholder(goal: Option<Py<PyAny>>) -> Option<Arc<dyn Goal + Send + Sync>> {
    goal.map(|_| Arc::new(NoGoal) as Arc<dyn Goal + Send + Sync>)
}

// Keep one editable schedule on the Python object. The native constructor
// checks the initial entries. Simulation preparation reads the getter again.
fn parse_timeline(
    py: Python<'_>,
    value: Option<Py<PyAny>>,
) -> PyResult<(Py<PyAny>, Vec<TimelineEntry>)> {
    let timeline = py
        .import("GenADCS.backends.shared.mission")?
        .call_method1("command_timeline", (value,))?;
    let mut out = Vec::new();
    for item in PyIterator::from_object(&timeline)? {
        let item = item?;
        let tup = item.cast::<PyTuple>()?;
        if tup.len() != 2 && tup.len() != 3 {
            return Err(PyValueError::new_err(
                "timeline entries must be (time, command) or (time, command, goal)",
            ));
        }
        let t: f64 = tup.get_item(0)?.extract()?;
        let cmd: String = tup.get_item(1)?.extract()?;
        let g = if tup.len() == 3 && !tup.get_item(2)?.is_none() {
            Some(Arc::new(NoGoal) as Arc<dyn Goal + Send + Sync>)
        } else {
            None
        };
        out.push((t, cmd, g));
    }
    Ok((timeline.into_py_any(py)?, out))
}

/// Base class of the FDIR monitors.
#[pyclass(name = "FDIRMonitor", subclass)]
pub struct PyFDIRMonitor;

/// FDIR monitor that trips when the onboard body angular rate magnitude exceeds max_rate.
///
/// Create the monitor with max_rate in rad/s (finite and positive) and a nonempty name that is
/// unique in its FDIR. target_mode names the mode entered when the monitor trips; None selects the
/// FDIR safe_mode.
#[pyclass(name = "AngularRateMonitor", extends = PyFDIRMonitor)]
pub struct PyAngularRateMonitor {
    pub(crate) inner: NativeAngularRateMonitor,
}

#[pymethods]
impl PyAngularRateMonitor {
    #[new]
    #[pyo3(signature = (max_rate, name="angular_rate".to_string(), target_mode=None))]
    fn new(
        max_rate: f64,
        name: String,
        target_mode: Option<String>,
    ) -> PyResult<(Self, PyFDIRMonitor)> {
        let inner = NativeAngularRateMonitor::new(max_rate, Some(name), target_mode)
            .map_err(PyValueError::new_err)?;
        Ok((Self { inner }, PyFDIRMonitor))
    }

    #[getter]
    fn max_rate(&self) -> f64 {
        self.inner.max_rate
    }

    #[getter]
    fn name(&self) -> String {
        self.inner.name.clone()
    }

    #[getter]
    fn target_mode(&self) -> Option<String> {
        self.inner.target_mode.clone()
    }
}

/// FDIR monitor that trips when the momentum magnitude of any reaction wheel exceeds max_fraction
/// of its momentum limit.
///
/// Create the monitor with max_fraction as a ratio of wheel momentum to the wheel momentum limit
/// (finite and positive) and a nonempty name that is unique in its FDIR. target_mode names the mode
/// entered when the monitor trips; None selects the FDIR safe_mode.
#[pyclass(name = "WheelSaturationMonitor", extends = PyFDIRMonitor)]
pub struct PyWheelSaturationMonitor {
    pub(crate) inner: NativeWheelSaturationMonitor,
}

#[pymethods]
impl PyWheelSaturationMonitor {
    #[new]
    #[pyo3(signature = (max_fraction, name="wheel_saturation".to_string(), target_mode=None))]
    fn new(
        max_fraction: f64,
        name: String,
        target_mode: Option<String>,
    ) -> PyResult<(Self, PyFDIRMonitor)> {
        let inner = NativeWheelSaturationMonitor::new(max_fraction, Some(name), target_mode)
            .map_err(PyValueError::new_err)?;
        Ok((Self { inner }, PyFDIRMonitor))
    }

    #[getter]
    fn max_fraction(&self) -> f64 {
        self.inner.max_fraction
    }

    #[getter]
    fn name(&self) -> String {
        self.inner.name.clone()
    }

    #[getter]
    fn target_mode(&self) -> Option<String> {
        self.inner.target_mode.clone()
    }
}

/// FDIR monitor that trips when the attitude control error exceeds max_ace.
///
/// Create the monitor with max_ace in rad (finite and positive). duration is the time in seconds
/// the error must stay above max_ace before the monitor trips; 0 trips on the first tick above it.
/// modes restricts the monitor to the named OBC modes; None evaluates it in every mode. target_mode
/// names the mode entered when the monitor trips; None selects the FDIR safe_mode.
#[pyclass(name = "ACEMonitor", extends = PyFDIRMonitor)]
pub struct PyACEMonitor {
    pub(crate) inner: NativeACEMonitor,
}

#[pymethods]
impl PyACEMonitor {
    #[new]
    #[pyo3(signature = (max_ace, name="ace".to_string(), target_mode=None, duration=0.0, modes=None))]
    fn new(
        max_ace: f64,
        name: String,
        target_mode: Option<String>,
        duration: f64,
        modes: Option<Vec<String>>,
    ) -> PyResult<(Self, PyFDIRMonitor)> {
        let inner = NativeACEMonitor::with_scope(max_ace, Some(name), target_mode, duration, modes)
            .map_err(PyValueError::new_err)?;
        Ok((Self { inner }, PyFDIRMonitor))
    }

    #[getter]
    fn max_ace(&self) -> f64 {
        self.inner.max_ace
    }

    #[getter]
    fn name(&self) -> String {
        self.inner.name.clone()
    }

    #[getter]
    fn target_mode(&self) -> Option<String> {
        self.inner.target_mode.clone()
    }

    #[getter]
    fn duration(&self) -> f64 {
        self.inner.duration
    }

    #[getter]
    fn modes(&self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        self.inner
            .modes
            .as_ref()
            .map(|modes| PyTuple::new(py, modes).map(|t| t.into_any().unbind()))
            .transpose()
    }
}

/// FDIR monitor that trips when the trace of the estimator covariance exceeds max_trace.
///
/// Create the monitor with max_trace, a finite and positive limit on trace(P), and a nonempty name
/// that is unique in its FDIR. target_mode names the mode entered when the monitor trips; None
/// selects the FDIR safe_mode.
#[pyclass(name = "CovarianceMonitor", extends = PyFDIRMonitor)]
pub struct PyCovarianceMonitor {
    pub(crate) inner: NativeCovarianceMonitor,
}

#[pymethods]
impl PyCovarianceMonitor {
    #[new]
    #[pyo3(signature = (max_trace, name="covariance".to_string(), target_mode=None))]
    fn new(
        max_trace: f64,
        name: String,
        target_mode: Option<String>,
    ) -> PyResult<(Self, PyFDIRMonitor)> {
        let inner = NativeCovarianceMonitor::new(max_trace, Some(name), target_mode)
            .map_err(PyValueError::new_err)?;
        Ok((Self { inner }, PyFDIRMonitor))
    }

    #[getter]
    fn max_trace(&self) -> f64 {
        self.inner.max_trace
    }

    #[getter]
    fn name(&self) -> String {
        self.inner.name.clone()
    }

    #[getter]
    fn target_mode(&self) -> Option<String> {
        self.inner.target_mode.clone()
    }
}

/// Fault detection, isolation and recovery supervisor that evaluates its monitors on the OBC and
/// commands a recovery mode when one trips.
///
/// Create the supervisor from monitors with unique names. safe_mode names the mode entered when a
/// monitor without target_mode trips. Set inhibit_adcs_timeline to discard scheduled ADCS modes
/// and goals while the fault is latched.
#[pyclass(name = "FDIR")]
pub struct PyFDIR {
    pub(crate) inner: NativeFDIR,
    monitors_py: Vec<Py<PyAny>>,
}

#[pymethods]
impl PyFDIR {
    #[new]
    #[pyo3(signature = (monitors=Vec::new(), safe_mode="safe_mode".to_string(), inhibit_adcs_timeline=false))]
    fn new(
        py: Python<'_>,
        monitors: Vec<Py<PyAny>>,
        safe_mode: String,
        inhibit_adcs_timeline: bool,
    ) -> PyResult<Self> {
        let mut specs = Vec::with_capacity(monitors.len());
        for m in &monitors {
            if let Ok(arm) = m.extract::<PyRef<PyAngularRateMonitor>>(py) {
                specs.push(FdirMonitorSpec::AngularRate(arm.inner.clone()));
            } else if let Ok(wsm) = m.extract::<PyRef<PyWheelSaturationMonitor>>(py) {
                specs.push(FdirMonitorSpec::WheelSaturation(wsm.inner.clone()));
            } else if let Ok(acm) = m.extract::<PyRef<PyACEMonitor>>(py) {
                specs.push(FdirMonitorSpec::ACE(acm.inner.clone()));
            } else if let Ok(cvm) = m.extract::<PyRef<PyCovarianceMonitor>>(py) {
                specs.push(FdirMonitorSpec::Covariance(cvm.inner.clone()));
            } else {
                return Err(PyTypeError::new_err("unsupported FDIR monitor"));
            }
        }
        let mut inner =
            NativeFDIR::from_specs(specs, Some(safe_mode)).map_err(PyValueError::new_err)?;
        inner.inhibit_adcs_timeline = inhibit_adcs_timeline;
        Ok(Self {
            inner,
            monitors_py: monitors,
        })
    }

    #[getter]
    fn monitors(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        Ok(PyTuple::new(py, &self.monitors_py)?.into_any().unbind())
    }

    #[getter]
    fn inhibit_adcs_timeline(&self) -> bool {
        self.inner.inhibit_adcs_timeline
    }

    #[getter]
    fn safe_mode(&self) -> String {
        self.inner.safe_mode.clone()
    }
}

/// Base class of the triggers of OBC state-machine transitions.
#[pyclass(name = "Trigger", subclass)]
pub struct PyTrigger;

fn extract_trigger(t_ref: &Bound<'_, PyAny>) -> PyResult<NativeTrigger> {
    if let Ok(tc) = t_ref.extract::<PyRef<PyTelecommand>>() {
        Ok(NativeTrigger::Telecommand(tc.inner.clone()))
    } else if let Ok(fov) = t_ref.extract::<PyRef<PyInFOV>>() {
        Ok(NativeTrigger::InFOV(fov.inner.clone()))
    } else if t_ref.extract::<PyRef<PyCompletion>>().is_ok() {
        Ok(NativeTrigger::Completion(NativeCompletion))
    } else if let Ok(after) = t_ref.extract::<PyRef<PyAfter>>() {
        Ok(NativeTrigger::After(after.inner))
    } else if let Ok(fdir) = t_ref.extract::<PyRef<PyFDIRTriggered>>() {
        Ok(NativeTrigger::FDIRTriggered(fdir.inner.clone()))
    } else if let Ok(and_tr) = t_ref.extract::<PyRef<PyAnd>>() {
        Ok(NativeTrigger::And(and_tr.inner.clone()))
    } else if let Ok(or_tr) = t_ref.extract::<PyRef<PyOr>>() {
        Ok(NativeTrigger::Or(or_tr.inner.clone()))
    } else if let Ok(not_tr) = t_ref.extract::<PyRef<PyNot>>() {
        Ok(NativeTrigger::Not(not_tr.inner.clone()))
    } else if let Ok(tr) = t_ref.extract::<PyRef<PyUnavailable>>() {
        Ok(NativeTrigger::Unavailable(tr.inner.clone()))
    } else if let Ok(tr) = t_ref.extract::<PyRef<PyRateBelow>>() {
        Ok(NativeTrigger::RateBelow(tr.inner))
    } else if let Ok(tr) = t_ref.extract::<PyRef<PyRateAbove>>() {
        Ok(NativeTrigger::RateAbove(tr.inner))
    } else if let Ok(tr) = t_ref.extract::<PyRef<PyACEBelow>>() {
        Ok(NativeTrigger::ACEBelow(tr.inner))
    } else if let Ok(tr) = t_ref.extract::<PyRef<PyACEAbove>>() {
        Ok(NativeTrigger::ACEAbove(tr.inner))
    } else if let Ok(tr) = t_ref.extract::<PyRef<PyWheelAbove>>() {
        Ok(NativeTrigger::WheelAbove(tr.inner))
    } else if let Ok(tr) = t_ref.extract::<PyRef<PyWheelBelow>>() {
        Ok(NativeTrigger::WheelBelow(tr.inner))
    } else if let Ok(tr) = t_ref.extract::<PyRef<PyCovarianceAbove>>() {
        Ok(NativeTrigger::CovarianceAbove(tr.inner))
    } else if let Ok(tr) = t_ref.extract::<PyRef<PyCovarianceBelow>>() {
        Ok(NativeTrigger::CovarianceBelow(tr.inner))
    } else if let Ok(tr) = t_ref.extract::<PyRef<PyInEclipse>>() {
        Ok(NativeTrigger::InEclipse(tr.inner))
    } else if let Ok(tr) = t_ref.extract::<PyRef<PyHoldFor>>() {
        Ok(NativeTrigger::HoldFor(tr.inner.clone()))
    } else if let Ok(tr) = t_ref.extract::<PyRef<PyMissionTimeAfter>>() {
        Ok(NativeTrigger::MissionTimeAfter(tr.inner))
    } else if let Ok(tr) = t_ref.extract::<PyRef<PyGroundStationElevationAbove>>() {
        Ok(NativeTrigger::GroundStationElevationAbove(tr.inner))
    } else if let Ok(tr) = t_ref.extract::<PyRef<PySunAngleBelow>>() {
        Ok(NativeTrigger::SunAngleBelow(tr.inner))
    } else if let Ok(tr) = t_ref.extract::<PyRef<PySunAngleAbove>>() {
        Ok(NativeTrigger::SunAngleAbove(tr.inner))
    } else if let Ok(tr) = t_ref.extract::<PyRef<PyAltitudeBelow>>() {
        Ok(NativeTrigger::AltitudeBelow(tr.inner))
    } else if let Ok(tr) = t_ref.extract::<PyRef<PyAltitudeAbove>>() {
        Ok(NativeTrigger::AltitudeAbove(tr.inner))
    } else if let Ok(tr) = t_ref.extract::<PyRef<PyWheelSaturationBelow>>() {
        Ok(NativeTrigger::WheelSaturationBelow(tr.inner))
    } else if let Ok(tr) = t_ref.extract::<PyRef<PyWheelSaturationAbove>>() {
        Ok(NativeTrigger::WheelSaturationAbove(tr.inner))
    } else if let Ok(tr) = t_ref.extract::<PyRef<PyRateErrorBelow>>() {
        Ok(NativeTrigger::RateErrorBelow(tr.inner))
    } else if let Ok(tr) = t_ref.extract::<PyRef<PyRateErrorAbove>>() {
        Ok(NativeTrigger::RateErrorAbove(tr.inner))
    } else if let Ok(tr) = t_ref.extract::<PyRef<PyEstimatorFailed>>() {
        Ok(NativeTrigger::EstimatorFailed(tr.inner))
    } else if let Ok(tr) = t_ref.extract::<PyRef<PyEstimatorValid>>() {
        Ok(NativeTrigger::EstimatorValid(tr.inner))
    } else {
        Err(PyTypeError::new_err("invalid trigger"))
    }
}

#[pymethods]
impl PyTrigger {
    fn __and__(
        slf: &Bound<'_, PyTrigger>,
        py: Python<'_>,
        other: Py<PyAny>,
    ) -> PyResult<Py<PyAnd>> {
        PyAnd::from_pair(py, slf.clone().into_any().unbind(), other)
    }

    fn __or__(slf: &Bound<'_, PyTrigger>, py: Python<'_>, other: Py<PyAny>) -> PyResult<Py<PyOr>> {
        PyOr::from_pair(py, slf.clone().into_any().unbind(), other)
    }

    fn __invert__(slf: &Bound<'_, PyTrigger>, py: Python<'_>) -> PyResult<Py<PyNot>> {
        PyNot::from_obj(py, slf.clone().into_any().unbind())
    }
}

/// Trigger that fires when the named telecommand arrives.
///
/// Create the trigger for the telecommand named command (nonempty). goal, when given, is the
/// pointing goal sent to the ADCS on arrival. sensors and actuators are optional mappings from a
/// device key to True or False that enable or disable hardware on arrival.
#[pyclass(name = "Telecommand", extends = PyTrigger)]
pub struct PyTelecommand {
    pub(crate) inner: NativeTelecommand,
    goal_py: Option<Py<PyAny>>,
    sensors_py: Py<PyAny>,
    actuators_py: Py<PyAny>,
}

#[pymethods]
impl PyTelecommand {
    #[new]
    #[pyo3(signature = (command, goal=None, sensors=None, actuators=None))]
    fn new(
        py: Python<'_>,
        command: String,
        goal: Option<Py<PyAny>>,
        sensors: Option<Py<PyAny>>,
        actuators: Option<Py<PyAny>>,
    ) -> PyResult<(Self, PyTrigger)> {
        let mission = py.import("GenADCS.backends.shared.mission")?;
        let sensors = mission.call_method1("freeze_mask", (sensors,))?;
        let actuators = mission.call_method1("freeze_mask", (actuators,))?;
        let s_mask = parse_mask(&sensors)?;
        let a_mask = parse_mask(&actuators)?;
        let g_native = parse_goal_placeholder(goal.as_ref().map(|g| g.clone_ref(py)));
        let inner = NativeTelecommand::new(command, g_native, s_mask, a_mask)
            .map_err(PyValueError::new_err)?;
        Ok((
            Self {
                inner,
                goal_py: goal,
                sensors_py: sensors.into_py_any(py)?,
                actuators_py: actuators.into_py_any(py)?,
            },
            PyTrigger,
        ))
    }

    #[getter]
    fn command(&self) -> String {
        self.inner.command.clone()
    }

    #[getter]
    fn goal(&self, py: Python<'_>) -> Py<PyAny> {
        match &self.goal_py {
            Some(g) => g.clone_ref(py),
            None => py.None(),
        }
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

/// Latitude and longitude are in degrees. alt_km is height above the WGS84 ellipsoid in km.
///
/// Create the trigger for a ground target at geodetic lat and lon in degrees and height alt_km
/// above the WGS84 ellipsoid in km. It holds while the target is within max_off_nadir_deg degrees
/// of nadir and the spacecraft is at or above the local horizon of the target; negate inverts the
/// test. goal is the pointing goal sent to the ADCS when the transition fires; without one, a
/// trigger that is not negated sends a CoordinateGoal for the target. alt is the former name of
/// alt_km and emits a DeprecationWarning.
#[pyclass(name = "InFOV", extends = PyTrigger)]
pub struct PyInFOV {
    pub(crate) inner: NativeInFOV,
    goal_py: Option<Py<PyAny>>,
}

#[pymethods]
impl PyInFOV {
    #[new]
    #[pyo3(signature = (lat, lon, alt_km=0.0, max_off_nadir_deg=45.0, negate=false, goal=None, *, alt=None))]
    fn new(
        py: Python<'_>,
        lat: f64,
        lon: f64,
        alt_km: f64,
        max_off_nadir_deg: f64,
        negate: bool,
        goal: Option<Py<PyAny>>,
        alt: Option<f64>,
    ) -> PyResult<(Self, PyTrigger)> {
        let alt_km = altitude_km(py, alt_km, alt)?;
        let g_native = parse_goal_placeholder(goal.as_ref().map(|g| g.clone_ref(py)));
        let inner = NativeInFOV::new(lat, lon, alt_km, max_off_nadir_deg, negate, g_native)
            .map_err(PyValueError::new_err)?;
        Ok((
            Self {
                inner,
                goal_py: goal,
            },
            PyTrigger,
        ))
    }

    fn __invert__(&self, py: Python<'_>) -> PyResult<Py<PyInFOV>> {
        Py::new(
            py,
            (
                Self {
                    inner: self.inner.inverted(),
                    goal_py: None,
                },
                PyTrigger,
            ),
        )
    }

    #[getter]
    fn lat(&self) -> f64 {
        self.inner.lat
    }

    #[getter]
    fn lon(&self) -> f64 {
        self.inner.lon
    }

    #[getter]
    fn alt_km(&self) -> f64 {
        self.inner.alt_km
    }

    #[getter]
    fn max_off_nadir_deg(&self) -> f64 {
        self.inner.max_off_nadir_deg
    }

    #[getter]
    fn negate(&self) -> bool {
        self.inner.negate
    }

    #[getter]
    fn goal(&self, py: Python<'_>) -> Py<PyAny> {
        match &self.goal_py {
            Some(g) => g.clone_ref(py),
            None => py.None(),
        }
    }
}

/// Trigger that fires when the duration of the source mode has elapsed.
///
/// Create the trigger. The source mode needs a duration; from a parent mode the duration of the
/// parent is used, counted from the entry of the parent.
#[pyclass(name = "Completion", extends = PyTrigger)]
pub struct PyCompletion;

#[pymethods]
impl PyCompletion {
    #[new]
    fn new() -> (Self, PyTrigger) {
        (Self, PyTrigger)
    }
}

/// Trigger that fires after the source mode has been active for duration seconds.
///
/// Create the trigger with duration in seconds (finite and positive). The clock starts when the
/// source mode is entered.
#[pyclass(name = "After", extends = PyTrigger)]
pub struct PyAfter {
    pub(crate) inner: NativeAfter,
}

#[pymethods]
impl PyAfter {
    #[new]
    fn new(duration: f64) -> PyResult<(Self, PyTrigger)> {
        let inner = NativeAfter::new(duration).map_err(PyValueError::new_err)?;
        Ok((Self { inner }, PyTrigger))
    }

    #[getter]
    fn duration(&self) -> f64 {
        self.inner.duration
    }
}

/// Trigger that selects the target mode when an FDIR monitor trips in the source mode.
///
/// Create the trigger. monitor is the name of the FDIR monitor it applies to; None applies to every
/// monitor.
#[pyclass(name = "FDIRTriggered", extends = PyTrigger)]
pub struct PyFDIRTriggered {
    pub(crate) inner: NativeFDIRTriggered,
}

#[pymethods]
impl PyFDIRTriggered {
    #[new]
    #[pyo3(signature = (monitor=None))]
    fn new(monitor: Option<String>) -> (Self, PyTrigger) {
        (
            Self {
                inner: NativeFDIRTriggered { monitor },
            },
            PyTrigger,
        )
    }

    #[getter]
    fn monitor(&self) -> Option<String> {
        self.inner.monitor.clone()
    }
}

// Accept a sequence (including triggers=...) and the existing Rust variadic form.
fn trigger_items<'py>(
    first: &Bound<'py, PyAny>,
    rest: &Bound<'py, PyTuple>,
) -> PyResult<Vec<Bound<'py, PyAny>>> {
    if rest.is_empty() && !first.is_instance_of::<PyTrigger>() {
        first.try_iter()?.collect()
    } else {
        Ok(std::iter::once(first.clone()).chain(rest.iter()).collect())
    }
}

/// Trigger that holds when all of its condition triggers hold.
///
/// Create the conjunction of at least two condition triggers, given as one sequence or as separate
/// arguments. A nested And is flattened. Telecommand, Completion and FDIRTriggered cannot be
/// combined.
#[pyclass(name = "And", extends = PyTrigger)]
pub struct PyAnd {
    pub(crate) inner: NativeAnd,
    triggers_py: Vec<Py<PyAny>>,
}

impl PyAnd {
    fn from_pair(py: Python<'_>, a: Py<PyAny>, b: Py<PyAny>) -> PyResult<Py<PyAnd>> {
        let mut flat_native = Vec::new();
        let mut flat_py = Vec::new();
        for item in [a, b] {
            let r = item.bind(py);
            if let Ok(and_ref) = r.extract::<PyRef<PyAnd>>() {
                flat_native.extend(and_ref.inner.triggers.clone());
                for sub in &and_ref.triggers_py {
                    flat_py.push(sub.clone_ref(py));
                }
            } else {
                flat_native.push(extract_trigger(r)?);
                flat_py.push(item.clone_ref(py));
            }
        }
        let inner = NativeAnd::new(flat_native).map_err(PyValueError::new_err)?;
        Py::new(
            py,
            (
                Self {
                    inner,
                    triggers_py: flat_py,
                },
                PyTrigger,
            ),
        )
    }
}

#[pymethods]
impl PyAnd {
    #[new]
    #[pyo3(signature = (triggers, *rest))]
    fn new(
        py: Python<'_>,
        triggers: &Bound<'_, PyAny>,
        rest: &Bound<'_, PyTuple>,
    ) -> PyResult<(Self, PyTrigger)> {
        let mut flat_native = Vec::new();
        let mut flat_py = Vec::new();
        for item in trigger_items(triggers, rest)? {
            if let Ok(and_ref) = item.extract::<PyRef<PyAnd>>() {
                flat_native.extend(and_ref.inner.triggers.clone());
                for sub in &and_ref.triggers_py {
                    flat_py.push(sub.clone_ref(py));
                }
            } else {
                flat_native.push(extract_trigger(&item)?);
                flat_py.push(item.into_py_any(py)?);
            }
        }
        let inner = NativeAnd::new(flat_native).map_err(PyValueError::new_err)?;
        Ok((
            Self {
                inner,
                triggers_py: flat_py,
            },
            PyTrigger,
        ))
    }

    #[getter]
    fn triggers(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        Ok(PyTuple::new(py, &self.triggers_py)?.into_any().unbind())
    }
}

/// Trigger that holds when any of its condition triggers holds.
///
/// Create the disjunction of at least two condition triggers, given as one sequence or as separate
/// arguments. A nested Or is flattened. Telecommand, Completion and FDIRTriggered cannot be
/// combined.
#[pyclass(name = "Or", extends = PyTrigger)]
pub struct PyOr {
    pub(crate) inner: NativeOr,
    triggers_py: Vec<Py<PyAny>>,
}

impl PyOr {
    fn from_pair(py: Python<'_>, a: Py<PyAny>, b: Py<PyAny>) -> PyResult<Py<PyOr>> {
        let mut flat_native = Vec::new();
        let mut flat_py = Vec::new();
        for item in [a, b] {
            let r = item.bind(py);
            if let Ok(or_ref) = r.extract::<PyRef<PyOr>>() {
                flat_native.extend(or_ref.inner.triggers.clone());
                for sub in &or_ref.triggers_py {
                    flat_py.push(sub.clone_ref(py));
                }
            } else {
                flat_native.push(extract_trigger(r)?);
                flat_py.push(item.clone_ref(py));
            }
        }
        let inner = NativeOr::new(flat_native).map_err(PyValueError::new_err)?;
        Py::new(
            py,
            (
                Self {
                    inner,
                    triggers_py: flat_py,
                },
                PyTrigger,
            ),
        )
    }
}

#[pymethods]
impl PyOr {
    #[new]
    #[pyo3(signature = (triggers, *rest))]
    fn new(
        py: Python<'_>,
        triggers: &Bound<'_, PyAny>,
        rest: &Bound<'_, PyTuple>,
    ) -> PyResult<(Self, PyTrigger)> {
        let mut flat_native = Vec::new();
        let mut flat_py = Vec::new();
        for item in trigger_items(triggers, rest)? {
            if let Ok(or_ref) = item.extract::<PyRef<PyOr>>() {
                flat_native.extend(or_ref.inner.triggers.clone());
                for sub in &or_ref.triggers_py {
                    flat_py.push(sub.clone_ref(py));
                }
            } else {
                flat_native.push(extract_trigger(&item)?);
                flat_py.push(item.into_py_any(py)?);
            }
        }
        let inner = NativeOr::new(flat_native).map_err(PyValueError::new_err)?;
        Ok((
            Self {
                inner,
                triggers_py: flat_py,
            },
            PyTrigger,
        ))
    }

    #[getter]
    fn triggers(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        Ok(PyTuple::new(py, &self.triggers_py)?.into_any().unbind())
    }
}

/// Trigger that holds when its condition trigger does not hold.
///
/// Create the negation of trigger, a condition trigger. Telecommand, Completion and FDIRTriggered
/// cannot be negated.
#[pyclass(name = "Not", extends = PyTrigger)]
pub struct PyNot {
    pub(crate) inner: NativeNot,
    trigger_py: Py<PyAny>,
}

impl PyNot {
    fn from_obj(py: Python<'_>, trigger: Py<PyAny>) -> PyResult<Py<PyNot>> {
        let nat = extract_trigger(trigger.bind(py))?;
        let inner = NativeNot::new(nat).map_err(PyValueError::new_err)?;
        Py::new(
            py,
            (
                Self {
                    inner,
                    trigger_py: trigger,
                },
                PyTrigger,
            ),
        )
    }
}

#[pymethods]
impl PyNot {
    #[new]
    fn new(py: Python<'_>, trigger: Py<PyAny>) -> PyResult<(Self, PyTrigger)> {
        let nat = extract_trigger(trigger.bind(py))?;
        let inner = NativeNot::new(nat).map_err(PyValueError::new_err)?;
        Ok((
            Self {
                inner,
                trigger_py: trigger,
            },
            PyTrigger,
        ))
    }

    #[getter]
    fn trigger(&self, py: Python<'_>) -> Py<PyAny> {
        self.trigger_py.clone_ref(py)
    }
}

/// Trigger that holds only when the enclosed condition has no definite result on this tick.
#[pyclass(name = "Unavailable", extends = PyTrigger)]
pub struct PyUnavailable {
    pub(crate) inner: NativeUnavailable,
    trigger_py: Py<PyAny>,
}

#[pymethods]
impl PyUnavailable {
    #[new]
    fn new(py: Python<'_>, trigger: Py<PyAny>) -> PyResult<(Self, PyTrigger)> {
        let nat = extract_trigger(trigger.bind(py))?;
        let inner = NativeUnavailable::new(nat).map_err(PyValueError::new_err)?;
        Ok((
            Self {
                inner,
                trigger_py: trigger,
            },
            PyTrigger,
        ))
    }

    #[getter]
    fn trigger(&self, py: Python<'_>) -> Py<PyAny> {
        self.trigger_py.clone_ref(py)
    }
}

macro_rules! def_threshold_py {
    ($(#[doc = $doc:tt])* $pyname:ident, $cls_str:literal) => {
        $(#[doc = $doc])*
        #[pyclass(name = $cls_str, extends = PyTrigger)]
        pub struct $pyname {
            pub(crate) inner: NativeThresholdTrigger,
        }

        #[pymethods]
        impl $pyname {
            #[new]
            fn new(threshold: f64) -> PyResult<(Self, PyTrigger)> {
                let inner =
                    NativeThresholdTrigger::new(threshold, $cls_str).map_err(PyValueError::new_err)?;
                Ok((Self { inner }, PyTrigger))
            }

            #[getter]
            fn threshold(&self) -> f64 {
                self.inner.threshold
            }
        }
    };
}

def_threshold_py!(
    /// Trigger that holds while the onboard body angular rate magnitude is below threshold.
    ///
    /// Create the trigger with threshold in rad/s (finite and nonnegative). The comparison is
    /// strict.
    PyRateBelow,
    "RateBelow"
);
def_threshold_py!(
    /// Trigger that holds while the onboard body angular rate magnitude is above threshold.
    ///
    /// Create the trigger with threshold in rad/s (finite and nonnegative). The comparison is
    /// strict.
    PyRateAbove,
    "RateAbove"
);
def_threshold_py!(
    /// Trigger that holds while the attitude control error is below threshold.
    ///
    /// Create the trigger with threshold in rad (finite and nonnegative). The comparison is strict.
    PyACEBelow,
    "ACEBelow"
);
def_threshold_py!(
    /// Trigger that holds while the attitude control error is above threshold.
    ///
    /// Create the trigger with threshold in rad (finite and nonnegative). The comparison is strict.
    PyACEAbove,
    "ACEAbove"
);
def_threshold_py!(
    /// Trigger that holds while the norm of the reaction-wheel momenta is above threshold. It
    /// cannot be evaluated, and does not fire, when the state has no wheel momenta.
    ///
    /// Create the trigger with threshold in N m s (finite and nonnegative). The comparison is
    /// strict.
    PyWheelAbove,
    "WheelAbove"
);
def_threshold_py!(
    /// Trigger that holds while the norm of the reaction-wheel momenta is below threshold. It
    /// cannot be evaluated, and does not fire, when the state has no wheel momenta.
    ///
    /// Create the trigger with threshold in N m s (finite and nonnegative). The comparison is
    /// strict.
    PyWheelBelow,
    "WheelBelow"
);
def_threshold_py!(
    /// Trigger that holds while the trace of the estimator covariance is above threshold.
    ///
    /// Create the trigger with threshold, a finite and nonnegative limit on trace(P). The
    /// comparison is strict.
    PyCovarianceAbove,
    "CovarianceAbove"
);
def_threshold_py!(
    /// Trigger that holds while the trace of the estimator covariance is below threshold.
    ///
    /// Create the trigger with threshold, a finite and nonnegative limit on trace(P). The
    /// comparison is strict.
    PyCovarianceBelow,
    "CovarianceBelow"
);

/// Trigger that holds while the spacecraft is in the shadow of the Earth (umbra or penumbra).
///
/// Create the trigger. negate inverts the test.
#[pyclass(name = "InEclipse", extends = PyTrigger)]
pub struct PyInEclipse {
    pub(crate) inner: NativeInEclipse,
}

#[pymethods]
impl PyInEclipse {
    #[new]
    #[pyo3(signature = (negate=false))]
    fn new(negate: bool) -> (Self, PyTrigger) {
        (
            Self {
                inner: NativeInEclipse::new(negate),
            },
            PyTrigger,
        )
    }

    fn __invert__(&self, py: Python<'_>) -> PyResult<Py<PyInEclipse>> {
        Py::new(
            py,
            (
                Self {
                    inner: self.inner.inverted(),
                },
                PyTrigger,
            ),
        )
    }

    #[getter]
    fn negate(&self) -> bool {
        self.inner.negate
    }
}

/// Trigger that holds once a condition trigger has stayed true for duration seconds without
/// interruption.
///
/// Create the trigger from trigger, a condition trigger, and duration in seconds (finite and
/// positive).
#[pyclass(name = "HoldFor", extends = PyTrigger)]
pub struct PyHoldFor {
    pub(crate) inner: NativeHoldFor,
    trigger_py: Py<PyAny>,
}

#[pymethods]
impl PyHoldFor {
    #[new]
    fn new(py: Python<'_>, trigger: Py<PyAny>, duration: f64) -> PyResult<(Self, PyTrigger)> {
        let native_tr = extract_trigger(trigger.bind(py))?;
        let inner = NativeHoldFor::new(native_tr, duration).map_err(PyValueError::new_err)?;
        Ok((
            Self {
                inner,
                trigger_py: trigger,
            },
            PyTrigger,
        ))
    }

    #[getter]
    fn trigger(&self, py: Python<'_>) -> Py<PyAny> {
        self.trigger_py.clone_ref(py)
    }

    #[getter]
    fn duration(&self) -> f64 {
        self.inner.duration
    }
}

/// Trigger that holds once the elapsed simulation time reaches time_s.
///
/// Create the trigger with time_s in elapsed seconds (finite and nonnegative).
#[pyclass(name = "MissionTimeAfter", extends = PyTrigger)]
pub struct PyMissionTimeAfter {
    pub(crate) inner: NativeMissionTimeAfter,
}

#[pymethods]
impl PyMissionTimeAfter {
    #[new]
    fn new(time_s: f64) -> PyResult<(Self, PyTrigger)> {
        let inner = NativeMissionTimeAfter::new(time_s).map_err(PyValueError::new_err)?;
        Ok((Self { inner }, PyTrigger))
    }

    #[getter]
    fn time_s(&self) -> f64 {
        self.inner.time_s
    }
}

/// Latitude and longitude are in degrees. alt_km is height above the WGS84 ellipsoid in km.
///
/// Create the trigger for a ground station at geodetic lat and lon in degrees and height alt_km
/// above the WGS84 ellipsoid in km. It holds while the elevation of the spacecraft above the local
/// tangent plane of the station is at least min_el_deg degrees; negate inverts the test. alt is the
/// former name of alt_km and emits a DeprecationWarning.
#[pyclass(name = "GroundStationElevationAbove", extends = PyTrigger)]
pub struct PyGroundStationElevationAbove {
    pub(crate) inner: NativeGroundStationElevationAbove,
}

#[pymethods]
impl PyGroundStationElevationAbove {
    #[new]
    #[pyo3(signature = (lat, lon, alt_km=0.0, min_el_deg=5.0, negate=false, *, alt=None))]
    fn new(
        py: Python<'_>,
        lat: f64,
        lon: f64,
        alt_km: f64,
        min_el_deg: f64,
        negate: bool,
        alt: Option<f64>,
    ) -> PyResult<(Self, PyTrigger)> {
        let alt_km = altitude_km(py, alt_km, alt)?;
        let inner = NativeGroundStationElevationAbove::new(lat, lon, alt_km, min_el_deg, negate)
            .map_err(PyValueError::new_err)?;
        Ok((Self { inner }, PyTrigger))
    }

    fn __invert__(&self, py: Python<'_>) -> PyResult<Py<PyGroundStationElevationAbove>> {
        Py::new(
            py,
            (
                Self {
                    inner: self.inner.inverted(),
                },
                PyTrigger,
            ),
        )
    }

    #[getter]
    fn lat(&self) -> f64 {
        self.inner.lat
    }

    #[getter]
    fn lon(&self) -> f64 {
        self.inner.lon
    }

    #[getter]
    fn alt_km(&self) -> f64 {
        self.inner.alt_km
    }

    #[getter]
    fn min_el_deg(&self) -> f64 {
        self.inner.min_el_deg
    }

    #[getter]
    fn negate(&self) -> bool {
        self.inner.negate
    }
}

/// Trigger that holds while the angle between a boresight fixed in the body and the direction from
/// the spacecraft to the Sun is below max_deg.
///
/// Create the trigger with boresight, a nonzero 3-vector in body axes, and max_deg in degrees from
/// 0 to 180.
#[pyclass(name = "SunAngleBelow", extends = PyTrigger)]
pub struct PySunAngleBelow {
    pub(crate) inner: NativeSunAngleBelow,
}

#[pymethods]
impl PySunAngleBelow {
    #[new]
    fn new(boresight: [f64; 3], max_deg: f64) -> PyResult<(Self, PyTrigger)> {
        let inner = NativeSunAngleBelow::new(boresight, max_deg).map_err(PyValueError::new_err)?;
        Ok((Self { inner }, PyTrigger))
    }

    #[getter]
    fn boresight(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        Ok(PyTuple::new(py, self.inner.boresight)?.into_any().unbind())
    }

    #[getter]
    fn max_deg(&self) -> f64 {
        self.inner.max_deg
    }
}

/// Trigger that holds while the angle between a boresight fixed in the body and the direction from
/// the spacecraft to the Sun is above min_deg.
///
/// Create the trigger with boresight, a nonzero 3-vector in body axes, and min_deg in degrees from
/// 0 to 180.
#[pyclass(name = "SunAngleAbove", extends = PyTrigger)]
pub struct PySunAngleAbove {
    pub(crate) inner: NativeSunAngleAbove,
}

#[pymethods]
impl PySunAngleAbove {
    #[new]
    fn new(boresight: [f64; 3], min_deg: f64) -> PyResult<(Self, PyTrigger)> {
        let inner = NativeSunAngleAbove::new(boresight, min_deg).map_err(PyValueError::new_err)?;
        Ok((Self { inner }, PyTrigger))
    }

    #[getter]
    fn boresight(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        Ok(PyTuple::new(py, self.inner.boresight)?.into_any().unbind())
    }

    #[getter]
    fn min_deg(&self) -> f64 {
        self.inner.min_deg
    }
}

/// Trigger that holds while the spherical altitude, the norm of the position minus the WGS 84
/// equatorial radius, is below alt_m.
///
/// Create the trigger with alt_m in m (finite and nonnegative).
#[pyclass(name = "AltitudeBelow", extends = PyTrigger)]
pub struct PyAltitudeBelow {
    pub(crate) inner: NativeThresholdTrigger,
}

#[pymethods]
impl PyAltitudeBelow {
    #[new]
    fn new(alt_m: f64) -> PyResult<(Self, PyTrigger)> {
        let inner =
            NativeThresholdTrigger::new(alt_m, "AltitudeBelow").map_err(PyValueError::new_err)?;
        Ok((Self { inner }, PyTrigger))
    }

    #[getter]
    fn alt_m(&self) -> f64 {
        self.inner.threshold
    }
}

/// Trigger that holds while the spherical altitude, the norm of the position minus the WGS 84
/// equatorial radius, is above alt_m.
///
/// Create the trigger with alt_m in m (finite and nonnegative).
#[pyclass(name = "AltitudeAbove", extends = PyTrigger)]
pub struct PyAltitudeAbove {
    pub(crate) inner: NativeThresholdTrigger,
}

#[pymethods]
impl PyAltitudeAbove {
    #[new]
    fn new(alt_m: f64) -> PyResult<(Self, PyTrigger)> {
        let inner =
            NativeThresholdTrigger::new(alt_m, "AltitudeAbove").map_err(PyValueError::new_err)?;
        Ok((Self { inner }, PyTrigger))
    }

    #[getter]
    fn alt_m(&self) -> f64 {
        self.inner.threshold
    }
}

/// Trigger that holds while the largest ratio of wheel momentum magnitude to wheel momentum limit
/// is below fraction.
///
/// Create the trigger with fraction as a ratio (finite and nonnegative).
#[pyclass(name = "WheelSaturationBelow", extends = PyTrigger)]
pub struct PyWheelSaturationBelow {
    pub(crate) inner: NativeThresholdTrigger,
}

#[pymethods]
impl PyWheelSaturationBelow {
    #[new]
    fn new(fraction: f64) -> PyResult<(Self, PyTrigger)> {
        let inner = NativeThresholdTrigger::new(fraction, "WheelSaturationBelow")
            .map_err(PyValueError::new_err)?;
        Ok((Self { inner }, PyTrigger))
    }

    #[getter]
    fn fraction(&self) -> f64 {
        self.inner.threshold
    }
}

/// Trigger that holds while the largest ratio of wheel momentum magnitude to wheel momentum limit
/// is above fraction.
///
/// Create the trigger with fraction as a ratio (finite and nonnegative).
#[pyclass(name = "WheelSaturationAbove", extends = PyTrigger)]
pub struct PyWheelSaturationAbove {
    pub(crate) inner: NativeThresholdTrigger,
}

#[pymethods]
impl PyWheelSaturationAbove {
    #[new]
    fn new(fraction: f64) -> PyResult<(Self, PyTrigger)> {
        let inner = NativeThresholdTrigger::new(fraction, "WheelSaturationAbove")
            .map_err(PyValueError::new_err)?;
        Ok((Self { inner }, PyTrigger))
    }

    #[getter]
    fn fraction(&self) -> f64 {
        self.inner.threshold
    }
}

/// Trigger that holds while the norm of the difference between the onboard body angular rate and
/// the rate of the active goal is below threshold.
///
/// Create the trigger with threshold in rad/s (finite and nonnegative).
#[pyclass(name = "RateErrorBelow", extends = PyTrigger)]
pub struct PyRateErrorBelow {
    pub(crate) inner: NativeThresholdTrigger,
}

#[pymethods]
impl PyRateErrorBelow {
    #[new]
    fn new(threshold: f64) -> PyResult<(Self, PyTrigger)> {
        let inner = NativeThresholdTrigger::new(threshold, "RateErrorBelow")
            .map_err(PyValueError::new_err)?;
        Ok((Self { inner }, PyTrigger))
    }

    #[getter]
    fn threshold(&self) -> f64 {
        self.inner.threshold
    }
}

/// Trigger that holds while the norm of the difference between the onboard body angular rate and
/// the rate of the active goal is above threshold.
///
/// Create the trigger with threshold in rad/s (finite and nonnegative).
#[pyclass(name = "RateErrorAbove", extends = PyTrigger)]
pub struct PyRateErrorAbove {
    pub(crate) inner: NativeThresholdTrigger,
}

#[pymethods]
impl PyRateErrorAbove {
    #[new]
    fn new(threshold: f64) -> PyResult<(Self, PyTrigger)> {
        let inner = NativeThresholdTrigger::new(threshold, "RateErrorAbove")
            .map_err(PyValueError::new_err)?;
        Ok((Self { inner }, PyTrigger))
    }

    #[getter]
    fn threshold(&self) -> f64 {
        self.inner.threshold
    }
}

/// Trigger that holds while the attitude estimate is usable and no estimator failure is
/// outstanding.
///
/// Create the trigger. negate inverts the test.
#[pyclass(name = "EstimatorValid", extends = PyTrigger)]
pub struct PyEstimatorValid {
    pub(crate) inner: NativeEstimatorValid,
}

#[pymethods]
impl PyEstimatorValid {
    #[new]
    #[pyo3(signature = (negate=false))]
    fn new(negate: bool) -> (Self, PyTrigger) {
        (
            Self {
                inner: NativeEstimatorValid::new(negate),
            },
            PyTrigger,
        )
    }

    fn __invert__(&self, py: Python<'_>) -> PyResult<Py<PyEstimatorValid>> {
        Py::new(
            py,
            (
                Self {
                    inner: self.inner.inverted(),
                },
                PyTrigger,
            ),
        )
    }

    #[getter]
    fn negate(&self) -> bool {
        self.inner.negate
    }
}

/// Trigger that holds while an estimator failure is outstanding: a solution was lost or a filter
/// failed, and no validated solution has replaced it yet.
///
/// Create the trigger. negate inverts the test.
#[pyclass(name = "EstimatorFailed", extends = PyTrigger)]
pub struct PyEstimatorFailed {
    pub(crate) inner: NativeEstimatorFailed,
}

#[pymethods]
impl PyEstimatorFailed {
    #[new]
    #[pyo3(signature = (negate=false))]
    fn new(negate: bool) -> (Self, PyTrigger) {
        (
            Self {
                inner: NativeEstimatorFailed::new(negate),
            },
            PyTrigger,
        )
    }

    fn __invert__(&self, py: Python<'_>) -> PyResult<Py<PyEstimatorFailed>> {
        Py::new(
            py,
            (
                Self {
                    inner: self.inner.inverted(),
                },
                PyTrigger,
            ),
        )
    }

    #[getter]
    fn negate(&self) -> bool {
        self.inner.negate
    }
}

/// Operating mode of the OBC state machine, optionally with nested submodes.
///
/// Create the mode called name (no dot and no asterisk). submodes are nested modes; initial_submode
/// names the one entered first and defaults to the first. With duration in seconds and auto_target,
/// the mode is left for auto_target after duration. bindings maps adcs to an ADCS mode name, a Goal
/// or a pair of both, and sensors and actuators to hardware masks.
#[pyclass(name = "Mode")]
pub struct PyMode {
    pub(crate) inner: NativeMode,
    submodes_py: Vec<Py<PyMode>>,
    bindings_py: Py<PyAny>,
}

#[pymethods]
impl PyMode {
    #[new]
    #[pyo3(signature = (name, submodes=Vec::new(), initial_submode=None, duration=None, auto_target=None, bindings=None))]
    fn new(
        py: Python<'_>,
        name: String,
        submodes: Vec<Py<PyMode>>,
        initial_submode: Option<String>,
        duration: Option<f64>,
        auto_target: Option<String>,
        bindings: Option<Py<PyAny>>,
    ) -> PyResult<Self> {
        let mission = py.import("GenADCS.backends.shared.mission")?;
        let bindings = match bindings {
            Some(bindings) => bindings,
            None => PyDict::new(py).into_py_any(py)?,
        };
        let frozen = mission.call_method1("freeze_mapping", (bindings,))?;
        let d = frozen.cast::<PyDict>()?;
        let mut native_bindings = ModeBindings::default();
        if let Some(adcs_val) = d.get_item("adcs")? {
            if let Ok(s) = adcs_val.extract::<String>() {
                native_bindings.adcs = Some(ADCSBinding::ModeName(s));
            } else if let Ok(tup) = adcs_val.cast::<PyTuple>() {
                if tup.len() != 2 {
                    return Err(PyValueError::new_err(
                        "adcs tuple binding must be (mode_name, Goal)",
                    ));
                }
                let m_name: String = tup.get_item(0)?.extract()?;
                native_bindings.adcs = Some(ADCSBinding::ModeAndGoal(m_name, Arc::new(NoGoal)));
            } else if !adcs_val.is_none() {
                native_bindings.adcs = Some(ADCSBinding::GoalOnly(Arc::new(NoGoal)));
            }
        }
        if let Some(s_val) = d.get_item("sensors")? {
            native_bindings.sensors = parse_mask(&s_val)?;
        }
        if let Some(a_val) = d.get_item("actuators")? {
            native_bindings.actuators = parse_mask(&a_val)?;
        }
        let native_subs: Vec<NativeMode> = submodes
            .iter()
            .map(|m| m.borrow(py).inner.clone())
            .collect();
        let inner = NativeMode::new(
            name,
            native_subs,
            initial_submode,
            duration,
            auto_target,
            native_bindings,
        )
        .map_err(PyValueError::new_err)?;
        Ok(Self {
            inner,
            submodes_py: submodes,
            bindings_py: d.into_py_any(py)?,
        })
    }

    #[getter]
    fn submodes(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        Ok(PyTuple::new(py, &self.submodes_py)?.into_any().unbind())
    }

    #[getter]
    fn name(&self) -> String {
        self.inner.name.clone()
    }

    #[getter]
    fn initial_submode(&self) -> Option<String> {
        self.inner.initial_submode.clone()
    }

    #[getter]
    fn duration(&self) -> Option<f64> {
        self.inner.duration
    }

    #[getter]
    fn auto_target(&self) -> Option<String> {
        self.inner.auto_target.clone()
    }

    #[getter]
    fn bindings(&self, py: Python<'_>) -> Py<PyAny> {
        self.bindings_py.clone_ref(py)
    }
}

/// Directed transition between two mode paths of the OBC state machine.
///
/// Create the transition from source to target that fires with trigger. source is a mode name, a
/// parent.child path, a parent followed by a dot and an asterisk for every submode, or an asterisk
/// for any mode. When several transitions are due on the same tick, the highest priority fires.
#[pyclass(name = "Transition")]
pub struct PyTransition {
    pub(crate) inner: NativeTransition,
    trigger_py: Py<PyAny>,
}

#[pymethods]
impl PyTransition {
    #[new]
    #[pyo3(signature = (source, target, trigger, priority=0))]
    fn new(
        py: Python<'_>,
        source: String,
        target: String,
        trigger: Py<PyAny>,
        priority: i32,
    ) -> PyResult<Self> {
        let t_ref = trigger.bind(py);
        let native_trig = extract_trigger(t_ref)?;
        let inner = NativeTransition::new(source, target, native_trig, priority)
            .map_err(PyValueError::new_err)?;
        Ok(Self {
            inner,
            trigger_py: trigger,
        })
    }

    #[getter]
    fn source(&self) -> String {
        self.inner.source.clone()
    }

    #[getter]
    fn target(&self) -> String {
        self.inner.target.clone()
    }

    #[getter]
    fn trigger(&self, py: Python<'_>) -> Py<PyAny> {
        self.trigger_py.clone_ref(py)
    }

    #[getter]
    fn priority(&self) -> i32 {
        self.inner.priority
    }
}

/// OBC state machine made of modes, transitions and a telecommand timeline.
///
/// Create the state machine that starts in the mode named initial. modes are the top-level modes
/// (at least one, with unique names) and transitions the rules between mode paths. timeline lists
/// telecommands as (elapsed seconds, name) entries.
#[pyclass(name = "StateMachine")]
pub struct PyStateMachine {
    pub(crate) inner: NativeStateMachine,
    modes_py: Vec<Py<PyMode>>,
    transitions_py: Vec<Py<PyAny>>,
    timeline_py: Py<PyAny>,
}

#[pymethods]
impl PyStateMachine {
    #[new]
    #[pyo3(signature = (initial, modes, transitions=Vec::new(), timeline=None))]
    fn new(
        py: Python<'_>,
        initial: String,
        modes: Vec<Py<PyMode>>,
        transitions: Vec<Py<PyAny>>,
        timeline: Option<Py<PyAny>>,
    ) -> PyResult<Self> {
        let native_modes: Vec<NativeMode> =
            modes.iter().map(|m| m.borrow(py).inner.clone()).collect();
        let mut native_trans = Vec::with_capacity(transitions.len());
        for t in &transitions {
            let tr = t.bind(py).extract::<PyRef<PyTransition>>()?;
            native_trans.push(tr.inner.clone());
        }
        let (timeline_py, native_tl) = parse_timeline(py, timeline)?;
        let inner = NativeStateMachine::new(initial, native_modes, native_trans, native_tl)
            .map_err(PyValueError::new_err)?;
        Ok(Self {
            inner,
            modes_py: modes,
            transitions_py: transitions,
            timeline_py,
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
    fn transitions(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        Ok(PyTuple::new(py, &self.transitions_py)?.into_any().unbind())
    }

    #[getter]
    fn timeline(&self, py: Python<'_>) -> Py<PyAny> {
        self.timeline_py.clone_ref(py)
    }

    /// Return this state machine as the text of a PlantUML state diagram. title is an optional
    /// diagram title.
    #[pyo3(signature = (title=None))]
    fn to_puml(slf: Py<Self>, py: Python<'_>, title: Option<String>) -> PyResult<String> {
        let mod_puml = py.import("GenADCS.backends.shared.obc_puml")?;
        mod_puml
            .getattr("state_machine_to_puml")?
            .call1((slf, title))?
            .extract()
    }

    /// Write this state machine as a PlantUML file at path and return the path of the file. title
    /// is an optional diagram title.
    #[pyo3(signature = (path, title=None))]
    fn export_puml(
        slf: Py<Self>,
        py: Python<'_>,
        path: Py<PyAny>,
        title: Option<String>,
    ) -> PyResult<Py<PyAny>> {
        let mod_puml = py.import("GenADCS.backends.shared.obc_puml")?;
        let res = mod_puml
            .getattr("export_state_machine_puml")?
            .call1((slf, path, title))?;
        Ok(res.into_py_any(py)?)
    }
}

/// On-board computer that runs the mission state machine and the FDIR every N steps.
///
/// Create the on-board computer from an optional state_machine and fdir. N is the number of
/// integration steps between OBC updates (at least 1) and timeline lists telecommands as (elapsed
/// seconds, name) entries. estimator_failure is raise, zero or hold and sets the response to an
/// attitude estimator failure; hold needs a positive estimator_hold_ticks, counted in ADCS updates,
/// and zero and hold need a state machine.
#[pyclass(name = "OBCSubsystem")]
pub struct PyOBCSubsystem {
    pub(crate) inner: NativeOBCSubsystem,
    sm_py: Option<Py<PyAny>>,
    fdir_py: Option<Py<PyAny>>,
    timeline_py: Py<PyAny>,
}

fn hold_ticks(value: &Bound<'_, PyAny>) -> PyResult<usize> {
    const ERROR: &str = "estimator_hold_ticks must be a nonnegative 32-bit integer";
    if value.is_instance_of::<PyBool>() || !value.is_instance_of::<PyInt>() {
        return Err(PyValueError::new_err(ERROR));
    }
    value
        .extract::<usize>()
        .map_err(|_| PyValueError::new_err(ERROR))
}

#[pymethods]
impl PyOBCSubsystem {
    #[new]
    #[pyo3(signature = (state_machine=None, fdir=None, N=None, timeline=None, *,
                        estimator_failure="raise", estimator_hold_ticks=0))]
    #[allow(non_snake_case)]
    fn new(
        py: Python<'_>,
        state_machine: Option<Py<PyAny>>,
        fdir: Option<Py<PyAny>>,
        N: Option<&Bound<'_, PyAny>>,
        timeline: Option<Py<PyAny>>,
        estimator_failure: &str,
        #[pyo3(from_py_with = hold_ticks)] estimator_hold_ticks: usize,
    ) -> PyResult<Self> {
        let n_val: usize = match N {
            None => 1,
            Some(n_obj) => {
                if n_obj.is_instance_of::<PyBool>() {
                    return Err(PyValueError::new_err("N must be a positive integer"));
                }
                n_obj
                    .extract()
                    .map_err(|_| PyValueError::new_err("N must be a positive integer"))?
            }
        };
        let native_sm = match &state_machine {
            Some(obj) if !obj.is_none(py) => {
                Some(obj.extract::<PyRef<PyStateMachine>>(py)?.inner.clone())
            }
            _ => None,
        };
        let native_fdir = match &fdir {
            Some(obj) if !obj.is_none(py) => Some(obj.extract::<PyRef<PyFDIR>>(py)?.inner.clone()),
            _ => None,
        };
        let (timeline_py, native_tl) = parse_timeline(py, timeline)?;
        let mut inner = NativeOBCSubsystem::new(native_sm, native_fdir, n_val, native_tl)
            .map_err(PyValueError::new_err)?;
        inner.estimator_failure =
            super::obc_subsystem::EstimatorFailure::new(estimator_failure, estimator_hold_ticks)
                .map_err(PyValueError::new_err)?;
        if estimator_failure != "raise" && inner.state_machine.is_none() {
            return Err(PyValueError::new_err(
                "estimator recovery requires an OBC state machine",
            ));
        }
        Ok(Self {
            inner,
            sm_py: state_machine,
            fdir_py: fdir,
            timeline_py,
        })
    }

    #[getter]
    fn estimator_failure(&self) -> &'static str {
        use super::obc_subsystem::EstimatorFailure;
        match self.inner.estimator_failure {
            EstimatorFailure::Raise => "raise",
            EstimatorFailure::Zero => "zero",
            EstimatorFailure::Hold(_) => "hold",
        }
    }

    #[getter]
    fn estimator_hold_ticks(&self) -> usize {
        match self.inner.estimator_failure {
            super::obc_subsystem::EstimatorFailure::Hold(n) => n,
            _ => 0,
        }
    }

    #[getter]
    fn state_machine(&self, py: Python<'_>) -> Py<PyAny> {
        match &self.sm_py {
            Some(s) => s.clone_ref(py),
            None => py.None(),
        }
    }

    #[getter]
    fn fdir(&self, py: Python<'_>) -> Py<PyAny> {
        match &self.fdir_py {
            Some(f) => f.clone_ref(py),
            None => py.None(),
        }
    }

    #[getter]
    #[allow(non_snake_case)]
    fn N(&self) -> usize {
        self.inner.N
    }

    #[getter]
    fn timeline(&self, py: Python<'_>) -> Py<PyAny> {
        self.timeline_py.clone_ref(py)
    }

    /// Return the state machine of this subsystem as the text of a PlantUML state diagram. title is
    /// an optional diagram title. Raises ValueError without a state machine.
    #[pyo3(signature = (title=None))]
    fn to_puml(&self, py: Python<'_>, title: Option<String>) -> PyResult<String> {
        let Some(ref sm) = self.sm_py else {
            return Err(PyValueError::new_err(
                "OBCSubsystem has no state_machine to export",
            ));
        };
        let mod_puml = py.import("GenADCS.backends.shared.obc_puml")?;
        mod_puml
            .getattr("state_machine_to_puml")?
            .call1((sm.clone_ref(py), title))?
            .extract()
    }

    /// Write the state machine of this subsystem as a PlantUML file at path and return the path of
    /// the file. title is an optional diagram title. Raises ValueError without a state machine.
    #[pyo3(signature = (path, title=None))]
    fn export_puml(
        &self,
        py: Python<'_>,
        path: Py<PyAny>,
        title: Option<String>,
    ) -> PyResult<Py<PyAny>> {
        let Some(ref sm) = self.sm_py else {
            return Err(PyValueError::new_err(
                "OBCSubsystem has no state_machine to export",
            ));
        };
        let mod_puml = py.import("GenADCS.backends.shared.obc_puml")?;
        let res = mod_puml.getattr("export_state_machine_puml")?.call1((
            sm.clone_ref(py),
            path,
            title,
        ))?;
        Ok(res.into_py_any(py)?)
    }
}

pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyFDIRMonitor>()?;
    module.add_class::<PyAngularRateMonitor>()?;
    module.add_class::<PyWheelSaturationMonitor>()?;
    module.add_class::<PyACEMonitor>()?;
    module.add_class::<PyCovarianceMonitor>()?;
    module.add_class::<PyFDIR>()?;
    module.add_class::<PyTrigger>()?;
    module.add_class::<PyTelecommand>()?;
    module.add_class::<PyInFOV>()?;
    module.add_class::<PyCompletion>()?;
    module.add_class::<PyAfter>()?;
    module.add_class::<PyFDIRTriggered>()?;
    module.add_class::<PyAnd>()?;
    module.add_class::<PyOr>()?;
    module.add_class::<PyNot>()?;
    module.add_class::<PyUnavailable>()?;
    module.add_class::<PyRateBelow>()?;
    module.add_class::<PyRateAbove>()?;
    module.add_class::<PyACEBelow>()?;
    module.add_class::<PyACEAbove>()?;
    module.add_class::<PyWheelAbove>()?;
    module.add_class::<PyWheelBelow>()?;
    module.add_class::<PyCovarianceAbove>()?;
    module.add_class::<PyCovarianceBelow>()?;
    module.add_class::<PyInEclipse>()?;
    module.add_class::<PyHoldFor>()?;
    module.add_class::<PyMissionTimeAfter>()?;
    module.add_class::<PyGroundStationElevationAbove>()?;
    module.add_class::<PySunAngleBelow>()?;
    module.add_class::<PySunAngleAbove>()?;
    module.add_class::<PyAltitudeBelow>()?;
    module.add_class::<PyAltitudeAbove>()?;
    module.add_class::<PyWheelSaturationBelow>()?;
    module.add_class::<PyWheelSaturationAbove>()?;
    module.add_class::<PyRateErrorBelow>()?;
    module.add_class::<PyRateErrorAbove>()?;
    module.add_class::<PyEstimatorFailed>()?;
    module.add_class::<PyEstimatorValid>()?;
    module.add_class::<PyMode>()?;
    module.add_class::<PyTransition>()?;
    module.add_class::<PyStateMachine>()?;
    module.add_class::<PyOBCSubsystem>()?;
    Ok(())
}
