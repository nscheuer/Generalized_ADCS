#![allow(non_local_definitions)]
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::IntoPyObjectExt;

#[allow(dead_code)]
#[path = "../../helpers/earth_constants.rs"]
mod earth_constants;

mod adcs_subsystem;
mod adcs_subsystem_py;
pub mod controllers;
pub mod estimator;
pub mod goals;
pub mod runtime_codes;
pub mod sensors;
pub mod state_layout;
pub mod state_machine;
pub mod state_machine_py;
pub use adcs_subsystem::ADCSSubsystem as NativeADCSSubsystem;
use adcs_subsystem_py::ADCSSubsystem;
pub use estimator::attitude_estimator::NativeAttitudeBatchedUKF;
pub use estimator::attitude_estimator::NativeAttitudeEKF;
pub use estimator::attitude_estimator::NativeAttitudeEstimator;
pub use estimator::attitude_estimator::NativeAttitudeMEKF;
pub use estimator::attitude_estimator::NativeAttitudeSequentialSRUKF;
pub use estimator::attitude_estimator::NativeAttitudeSequentialUKF;
pub use estimator::attitude_estimator::NativeAugmentedAttitudeMEKF;
pub use estimator::attitude_estimator::NativeAugmentedAttitudeSRUKF;
pub use estimator::attitude_estimator::NativeAugmentedAttitudeUKF;
pub use estimator::orbit_estimator::NativeOrbitEstimate;
pub use estimator::orbit_estimator::NativeOrbitEstimator;
pub use estimator::orbit_estimator::NativeOrbitMeasurement;
pub use sensors::Sensor as NativeSensor;

include!("actuators/magnetorquer.rs");
include!("actuators/magnetorquer_py.rs");
include!("actuators/reaction_wheel.rs");
include!("actuators/reaction_wheel_py.rs");
include!("actuators/thruster.rs");
include!("actuators/thruster_py.rs");

#[cfg(test)]
#[path = "../../../../tests/backends/rust/hardware/ADCS_subsystem/test_adcs_subsystem.rs"]
mod test_adcs_subsystem;
#[cfg(test)]
#[path = "../../../../tests/backends/rust/hardware/ADCS_subsystem/test_magnetorquer.rs"]
mod test_magnetorquer;
#[cfg(test)]
#[path = "../../../../tests/backends/rust/hardware/ADCS_subsystem/test_reaction_wheel.rs"]
mod test_reaction_wheel;
#[cfg(test)]
#[path = "../../../../tests/backends/rust/hardware/ADCS_subsystem/test_sensor.rs"]
mod test_sensor;
#[cfg(test)]
#[path = "../../../../tests/backends/rust/hardware/ADCS_subsystem/test_adcs_state_machine.rs"]
mod test_adcs_state_machine;

#[pymodule(gil_used = true)]
fn _subsystem(_py: Python<'_>, m: &Bound<'_, PyModule>) -> PyResult<()> {
    sensors::register(m)?;
    goals::goals_py::register(m)?;
    controllers::controllers_py::register(m)?;
    state_machine_py::register(m)?;
    estimator::attitude_estimator::register(m)?;
    estimator::orbit_estimator::register(m)?;
    m.add_class::<Magnetorquer>()?;
    m.add_class::<ReactionWheel>()?;
    m.add_class::<Thruster>()?;
    m.add_class::<ADCSSubsystem>()?;
    m.add_function(wrap_pyfunction!(reaction_wheel_axis_py, m)?)?;
    m.add_function(wrap_pyfunction!(magnetorquer_axis_py, m)?)?;
    Ok(())
}
