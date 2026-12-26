pub mod attitude_batched_ukf;
mod attitude_batched_ukf_py;
pub mod attitude_determination;
mod attitude_determination_py;
pub mod attitude_ekf;
mod attitude_ekf_py;
pub mod attitude_mekf;
mod attitude_mekf_py;
pub mod attitude_sequential_srukf;
mod attitude_sequential_srukf_py;
pub mod attitude_sequential_ukf;
mod attitude_sequential_ukf_py;
pub mod augmented_attitude_mekf;
mod augmented_attitude_mekf_py;
pub mod augmented_attitude_srukf;
mod augmented_attitude_srukf_py;
pub mod augmented_attitude_ukf;
mod augmented_attitude_ukf_py;
// The simulation path; built here for the Python bindings and tests.
#[allow(dead_code)]
pub(crate) mod augmented_process;
pub mod base;
mod base_py;
pub mod censored_measurement;
mod censored_measurement_py;
pub mod direction_correction;
pub mod handoff;
mod handoff_py;
pub mod process_model;
pub(crate) mod innovation;
mod saturation;

pub use attitude_batched_ukf::AttitudeBatchedUKF as NativeAttitudeBatchedUKF;
pub use attitude_determination::{
    AttitudeQUEST as NativeAttitudeQUEST, AttitudeREQUEST as NativeAttitudeREQUEST,
    AttitudeTRIAD as NativeAttitudeTRIAD,
};
pub use attitude_ekf::AttitudeEKF as NativeAttitudeEKF;
pub use attitude_mekf::AttitudeMEKF as NativeAttitudeMEKF;
pub use attitude_sequential_srukf::AttitudeSequentialSRUKF as NativeAttitudeSequentialSRUKF;
pub use attitude_sequential_ukf::AttitudeSequentialUKF as NativeAttitudeSequentialUKF;
pub use augmented_attitude_mekf::AugmentedAttitudeMEKF as NativeAugmentedAttitudeMEKF;
pub use augmented_attitude_srukf::AugmentedAttitudeSRUKF as NativeAugmentedAttitudeSRUKF;
pub use augmented_attitude_ukf::AugmentedAttitudeUKF as NativeAugmentedAttitudeUKF;
pub use base::AttitudeEstimator;
pub use base::AttitudeEstimator as NativeAttitudeEstimator;
pub use base_py::PyAttitudeEstimator;
pub use handoff::{AttitudeEstimate, EstimateHandoffReport};

#[cfg(test)]
#[path = "../../../../../../tests/backends/rust/hardware/ADCS_subsystem/estimator/attitude_estimator/test_attitude_batched_ukf.rs"]
mod test_attitude_batched_ukf;
#[cfg(test)]
#[path = "../../../../../../tests/backends/rust/hardware/ADCS_subsystem/estimator/attitude_estimator/test_attitude_determination.rs"]
mod test_attitude_determination;
#[cfg(test)]
#[path = "../../../../../../tests/backends/rust/hardware/ADCS_subsystem/estimator/attitude_estimator/test_attitude_ekf.rs"]
mod test_attitude_ekf;
#[cfg(test)]
#[path = "../../../../../../tests/backends/rust/hardware/ADCS_subsystem/estimator/attitude_estimator/test_attitude_mekf.rs"]
mod test_attitude_mekf;
#[cfg(test)]
#[path = "../../../../../../tests/backends/rust/hardware/ADCS_subsystem/estimator/attitude_estimator/test_attitude_sequential_srukf.rs"]
mod test_attitude_sequential_srukf;
#[cfg(test)]
#[path = "../../../../../../tests/backends/rust/hardware/ADCS_subsystem/estimator/attitude_estimator/test_attitude_sequential_ukf.rs"]
mod test_attitude_sequential_ukf;
#[cfg(test)]
#[path = "../../../../../../tests/backends/rust/hardware/ADCS_subsystem/estimator/attitude_estimator/test_augmented_attitude_mekf.rs"]
mod test_augmented_attitude_mekf;
#[cfg(test)]
#[path = "../../../../../../tests/backends/rust/hardware/ADCS_subsystem/estimator/attitude_estimator/test_base.rs"]
mod test_base;
#[cfg(test)]
#[path = "../../../../../../tests/backends/rust/hardware/ADCS_subsystem/estimator/attitude_estimator/test_censored_measurement.rs"]
mod test_censored_measurement;
#[cfg(test)]
#[path = "../../../../../../tests/backends/rust/hardware/ADCS_subsystem/estimator/attitude_estimator/test_coarse_sun_censoring.rs"]
mod test_coarse_sun_censoring;
#[cfg(test)]
#[path = "../../../../../../tests/backends/rust/hardware/ADCS_subsystem/estimator/attitude_estimator/test_direction_correction.rs"]
mod test_direction_correction;
#[cfg(test)]
#[path = "../../../../../../tests/backends/rust/hardware/ADCS_subsystem/estimator/attitude_estimator/test_dynamics_jacobians.rs"]
mod test_dynamics_jacobians;
#[cfg(test)]
#[path = "../../../../../../tests/backends/rust/hardware/ADCS_subsystem/estimator/attitude_estimator/test_fine_sensor_no_reading.rs"]
mod test_fine_sensor_no_reading;
#[cfg(test)]
#[path = "../../../../../../tests/backends/rust/hardware/ADCS_subsystem/estimator/attitude_estimator/test_handoff.rs"]
mod test_handoff;
#[cfg(test)]
#[path = "../../../../../../tests/backends/rust/hardware/ADCS_subsystem/estimator/attitude_estimator/test_measurement_jacobians.rs"]
mod test_measurement_jacobians;
#[cfg(test)]
#[path = "../../../../../../tests/backends/rust/hardware/ADCS_subsystem/estimator/attitude_estimator/test_process_model.rs"]
mod test_process_model;
#[cfg(test)]
#[path = "../../../../../../tests/backends/rust/hardware/ADCS_subsystem/estimator/attitude_estimator/test_rk4_transition.rs"]
mod test_rk4_transition;

pub fn register(module: &pyo3::Bound<'_, pyo3::types::PyModule>) -> pyo3::PyResult<()> {
    attitude_mekf_py::register(module)?;
    attitude_ekf_py::register(module)?;
    attitude_sequential_ukf_py::register(module)?;
    attitude_batched_ukf_py::register(module)?;
    attitude_sequential_srukf_py::register(module)?;
    augmented_attitude_mekf_py::register(module)?;
    augmented_attitude_ukf_py::register(module)?;
    augmented_attitude_srukf_py::register(module)?;
    attitude_determination_py::register(module)?;
    censored_measurement_py::register(module)?;
    handoff_py::register(module)
}
