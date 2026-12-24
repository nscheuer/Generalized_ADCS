#![allow(non_local_definitions)]
use adcs_subsystem::state_layout::{BASE_SIZE, POSITION, QUATERNION, RATES, VELOCITY};

use pyo3::prelude::*;

#[allow(dead_code)]
#[path = "../../helpers/earth_constants.rs"]
mod earth_constants;

#[path = "../../dynamics/_body_disturbances.rs"]
mod body_disturbances;

include!("_coupled_dynamics.rs");
include!("_dop853_coefficients.rs");
include!("coupled_rk4_propagator.rs");
include!("coupled_dop853_propagator.rs");
include!("integrate.rs");
mod member_threads;
#[path = "../progress_output_py.rs"]
mod progress_output_py;
pub use dynamics_native::drag_model::sentman as sentman_kernel;
use progress_output_py::write_progress;

#[path = "../attitude_propagators/mod.rs"]
mod attitude_propagators;
#[path = "../orbital_propagators/mod.rs"]
mod orbital_propagators;
#[path = "../separate_solver.rs"]
mod separate_solver;

#[path = "_coupled_dynamics_py.rs"]
mod dynamics_py;
#[path = "_coupled_propagators_py.rs"]
mod propagators_py;
#[path = "../separate_solver_py.rs"]
mod separate_solver_py;

#[allow(dead_code)]
#[path = "../../hardware/ADCS_subsystem/runtime_codes.rs"]
mod runtime_codes;

#[allow(dead_code)]
#[path = "../../hardware/ADCS_subsystem/estimator/attitude_estimator/base.rs"]
mod base;
#[allow(dead_code)]
#[path = "../../hardware/ADCS_subsystem/estimator/attitude_estimator/censored_measurement.rs"]
mod censored_measurement;
#[allow(dead_code)]
#[path = "../../hardware/ADCS_subsystem/estimator/attitude_estimator/direction_correction.rs"]
mod direction_correction;
#[allow(dead_code)]
#[path = "../../hardware/ADCS_subsystem/estimator/attitude_estimator/process_model.rs"]
mod process_model;
#[path = "../../hardware/ADCS_subsystem/estimator/attitude_estimator/innovation.rs"]
mod innovation;
#[path = "../../hardware/ADCS_subsystem/estimator/attitude_estimator/saturation.rs"]
mod saturation;
#[allow(dead_code)]
#[path = "../../hardware/ADCS_subsystem/estimator/attitude_estimator/attitude_mekf.rs"]
mod attitude_mekf;
#[allow(dead_code)]
#[path = "../../hardware/ADCS_subsystem/estimator/attitude_estimator/attitude_determination.rs"]
mod attitude_determination;
#[allow(dead_code)]
#[path = "../../hardware/ADCS_subsystem/estimator/attitude_estimator/attitude_ekf.rs"]
mod attitude_ekf;
#[allow(dead_code)]
#[path = "../../hardware/ADCS_subsystem/estimator/attitude_estimator/attitude_sequential_ukf.rs"]
mod attitude_sequential_ukf;
#[allow(dead_code)]
#[path = "../../hardware/ADCS_subsystem/estimator/attitude_estimator/attitude_batched_ukf.rs"]
mod attitude_batched_ukf;
#[allow(dead_code)]
#[path = "../../hardware/ADCS_subsystem/estimator/attitude_estimator/attitude_sequential_srukf.rs"]
mod attitude_sequential_srukf;
#[allow(dead_code)]
#[path = "../../hardware/ADCS_subsystem/estimator/attitude_estimator/augmented_attitude_mekf.rs"]
mod augmented_attitude_mekf;
#[path = "../../hardware/ADCS_subsystem/estimator/attitude_estimator/augmented_process.rs"]
mod augmented_process;
#[allow(dead_code)]
#[path = "../../hardware/ADCS_subsystem/estimator/attitude_estimator/augmented_attitude_ukf.rs"]
mod augmented_attitude_ukf;
#[allow(dead_code)]
#[path = "../../hardware/ADCS_subsystem/estimator/attitude_estimator/augmented_attitude_srukf.rs"]
mod augmented_attitude_srukf;
#[allow(dead_code)]
#[path = "../../hardware/ADCS_subsystem/estimator/attitude_estimator/handoff.rs"]
mod handoff;
#[allow(dead_code)]
#[path = "../../hardware/ADCS_subsystem/sensors/kernels.rs"]
mod sensor_kernels;
mod sensor_sampling_py;

mod estimator_health;

mod wheel_speed;

mod simulation_sampling;
mod control_loop;
mod control_loop_py;

#[pymodule(gil_used = true)]
fn _coupled(_py: Python<'_>, m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(dynamics_py::derivative, m)?)?;
    m.add_function(wrap_pyfunction!(dynamics_py::project, m)?)?;
    m.add_function(wrap_pyfunction!(propagators_py::rk4_step, m)?)?;
    m.add_function(wrap_pyfunction!(propagators_py::dop853_attempt, m)?)?;
    m.add_function(wrap_pyfunction!(propagators_py::set_interrupted, m)?)?;
    m.add_function(wrap_pyfunction!(propagators_py::integrate_rk4, m)?)?;
    m.add_function(wrap_pyfunction!(propagators_py::integrate_dop853, m)?)?;
    m.add_function(wrap_pyfunction!(propagators_py::simulate_coupled, m)?)?;
    m.add_function(wrap_pyfunction!(propagators_py::simulate_constellation_coupled, m)?)?;
    m.add_function(wrap_pyfunction!(
        attitude_propagators::rk4_attitude_propagator_py::rk4_attitude_step,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        attitude_propagators::reference_attitude_propagator_py::set_reference_attitude,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(separate_solver_py::integrate_uncoupled, m)?)?;
    m.add_function(wrap_pyfunction!(separate_solver_py::integrate_separate, m)?)?;
    m.add_function(wrap_pyfunction!(separate_solver_py::simulate_uncoupled, m)?)?;
    m.add_function(wrap_pyfunction!(sensor_sampling_py::sample_sensors, m)?)?;
    orbital_propagators::keplerian_orbital_propagator_py::register_keplerian(m)?;
    orbital_propagators::sgp4_orbital_propagator_py::register_sgp4(m)?;
    Ok(())
}

#[cfg(test)]
#[path = "../../../../tests/backends/rust/propagation/test_obc_without_state_machine.rs"]
mod test_obc_without_state_machine;
#[cfg(test)]
#[path = "../../../../tests/backends/rust/propagation/test_member_threads.rs"]
mod test_member_threads;
#[cfg(test)]
#[path = "../../../../tests/backends/rust/propagation/test_keplerian_orbital_propagator.rs"]
mod test_keplerian_orbital_propagator;
#[cfg(test)]
#[path = "../../../../tests/backends/rust/propagation/test_sgp4_orbital_propagator.rs"]
mod test_sgp4_orbital_propagator;

#[cfg(test)]
#[path = "../../../../tests/backends/rust/propagation/test_estimator_health.rs"]
mod test_estimator_health;

#[cfg(test)]
#[path = "../../../../tests/backends/rust/propagation/test_control_loop_hold.rs"]
mod test_control_loop_hold;
#[cfg(test)]
#[path = "../../../../tests/backends/rust/propagation/test_rk4_attitude_propagator.rs"]
mod test_rk4_attitude_propagator;
#[cfg(test)]
#[path = "../../../../tests/backends/rust/propagation/test_reference_attitude_propagator.rs"]
mod test_reference_attitude_propagator;
#[cfg(test)]
#[path = "../../../../tests/backends/rust/propagation/test_coupled_rk4_propagator.rs"]
mod test_coupled_rk4_propagator;
#[cfg(test)]
#[path = "../../../../tests/backends/rust/propagation/test_coupled_step_storage.rs"]
mod test_coupled_step_storage;
#[cfg(test)]
#[path = "../../../../tests/backends/rust/propagation/test_coupled_dop853_wheel_saturation.rs"]
mod test_coupled_dop853_wheel_saturation;
#[cfg(test)]
#[path = "../../../../tests/backends/rust/propagation/test_coupled_dop853_propagator.rs"]
mod test_coupled_dop853_propagator;
#[cfg(test)]
#[path = "../../../../tests/backends/rust/propagation/test_coupled_sentman_drag.rs"]
mod test_coupled_sentman_drag;
#[cfg(test)]
#[path = "../../../../tests/backends/rust/propagation/test_coupled_wheel_saturation.rs"]
mod test_coupled_wheel_saturation;
#[cfg(test)]
#[path = "../../../../tests/backends/rust/propagation/test_coupled_smad_drag.rs"]
mod test_coupled_smad_drag;
#[cfg(test)]
#[path = "../../../../tests/backends/rust/propagation/test_uncoupled.rs"]
mod test_uncoupled;
#[cfg(test)]
#[path = "../../../../tests/backends/rust/propagation/test_sensor_sampling_bias.rs"]
mod test_sensor_sampling_bias;
#[cfg(test)]
#[path = "../../../../tests/backends/rust/propagation/test_sensor_sampling_earthshine.rs"]
mod test_sensor_sampling_earthshine;
#[cfg(test)]
#[path = "../../../../tests/backends/rust/propagation/test_expected_reading_missing.rs"]
mod test_expected_reading_missing;
#[cfg(test)]
#[path = "../../../../tests/backends/rust/propagation/test_simulation_sampling_model.rs"]
mod test_simulation_sampling_model;
#[cfg(test)]
#[path = "../../../../tests/backends/rust/propagation/test_control_loop.rs"]
mod test_control_loop;
#[cfg(test)]
#[path = "../../../../tests/backends/rust/propagation/test_control_loop_estimate.rs"]
mod test_control_loop_estimate;
#[cfg(test)]
#[path = "../../../../tests/backends/rust/propagation/test_orbit_sampling.rs"]
mod test_orbit_sampling;
#[cfg(test)]
#[path = "../../../../tests/backends/rust/propagation/test_body_disturbances.rs"]
mod test_body_disturbances;

#[cfg(test)]
#[path = "../../../../tests/backends/rust/propagation/test_wheel_speed.rs"]
mod test_wheel_speed;
