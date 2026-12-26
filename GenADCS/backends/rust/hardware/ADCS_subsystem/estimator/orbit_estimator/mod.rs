pub mod base;
mod base_py;
pub mod orbit_ekf;
mod orbit_ekf_py;
pub mod orbit_gnss;
mod orbit_gnss_py;

pub use base::OrbitEstimate as NativeOrbitEstimate;
pub use base::OrbitEstimator as NativeOrbitEstimator;
pub use base::OrbitMeasurement as NativeOrbitMeasurement;
pub use base_py::PyOrbitEstimator;

#[cfg(test)]
#[path = "../../../../../../tests/backends/rust/hardware/ADCS_subsystem/estimator/orbit_estimator/orbit_test_support.rs"]
mod orbit_test_support;
#[cfg(test)]
#[path = "../../../../../../tests/backends/rust/hardware/ADCS_subsystem/estimator/orbit_estimator/test_orbit_gnss.rs"]
mod test_orbit_gnss;
#[cfg(test)]
#[path = "../../../../../../tests/backends/rust/hardware/ADCS_subsystem/estimator/orbit_estimator/test_orbit_ekf.rs"]
mod test_orbit_ekf;

pub fn register(module: &pyo3::Bound<'_, pyo3::types::PyModule>) -> pyo3::PyResult<()> {
    base_py::register(module)?;
    orbit_gnss_py::register(module)?;
    orbit_ekf_py::register(module)
}
