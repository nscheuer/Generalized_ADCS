#![allow(non_local_definitions)]

use pyo3::prelude::*;

pub mod fdir;
pub mod obc_py;
pub mod obc_subsystem;
pub mod runtime;
pub mod state_machine;

pub use fdir::{
    ACEMonitor, AngularRateMonitor, CovarianceMonitor, FDIRMonitor, FdirMonitorSpec,
    WheelSaturationMonitor, FDIR,
};
pub use obc_subsystem::{EstimatorFailure, OBCSubsystem};
pub use runtime::{
    init_obc_work, prepare_obc, prepare_obc_with_rw_limits, step_obc, step_obc_core, GoalTable,
    OBCRuntime,
};
pub use state_machine::{
    ADCSBinding, After, Completion, EstimatorFailed, EstimatorValid, FDIRTriggered,
    GroundStationElevationAbove, HardwareMaskSpec, HoldFor, InEclipse, InFOV, MissionTimeAfter,
    Mode, ModeBindings, StateMachine, SunAngleAbove, SunAngleBelow, Telecommand, ThresholdTrigger,
    TimelineEntry, Transition, Trigger, Unavailable,
};

#[cfg(test)]
#[path = "../../../../tests/backends/rust/hardware/OBC_subsystem/test_obc_and_adcs_state_machine.rs"]
mod test_obc_and_adcs_state_machine;

#[cfg(test)]
#[path = "../../../../tests/backends/rust/hardware/OBC_subsystem/test_obc_conditions.rs"]
mod test_obc_conditions;

#[cfg(test)]
#[path = "../../../../tests/backends/rust/hardware/OBC_subsystem/test_obc_timed_transitions.rs"]
mod test_obc_timed_transitions;

#[pymodule(gil_used = true)]
fn _obc_subsystem(_py: Python<'_>, m: &Bound<'_, PyModule>) -> PyResult<()> {
    obc_py::register(m)
}
