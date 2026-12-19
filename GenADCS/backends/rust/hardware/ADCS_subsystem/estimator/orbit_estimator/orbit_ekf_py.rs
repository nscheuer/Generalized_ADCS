use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use super::base_py::{matrix, record_list, vector, PyOrbitEstimator};
use super::orbit_ekf::orbit_ekf;

/// Extended Kalman filter on GCRF position (m) and velocity (m/s) with GNSS readings.
///
/// Create the filter from the initial GCRF position (m), GCRF velocity (m/s) and their 6 x 6
/// covariance. process_noise is the discrete 6 x 6 process noise added once per prediction.
/// gravity_degree is 0 for point-mass gravity or 2 to add J2. measurement_noise_frame is sensor
/// (the 6 x 6 inertial covariance of the GNSS sensor) or ecef (per-axis variances in ECEF axes,
/// rotated into GCRF). record names the diagnostic fields to record.
#[pyclass(name = "OrbitEKF", extends = PyOrbitEstimator)]
pub struct PyOrbitEKF;

#[pymethods]
impl PyOrbitEKF {
    #[new]
    #[pyo3(signature=(position, velocity, covariance, process_noise, *, gravity_degree=2, measurement_noise_frame="sensor", record=None))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        position: &PyAny,
        velocity: &PyAny,
        covariance: &PyAny,
        process_noise: &PyAny,
        gravity_degree: i32,
        measurement_noise_frame: &str,
        record: Option<&PyAny>,
    ) -> PyResult<(Self, PyOrbitEstimator)> {
        let inner = orbit_ekf(
            vector(py, position, "position")?,
            vector(py, velocity, "velocity")?,
            matrix::<6>(py, covariance, "covariance")?,
            matrix::<6>(py, process_noise, "process_noise")?,
            gravity_degree,
            measurement_noise_frame,
            record_list(record)?,
        )
        .map_err(PyValueError::new_err)?;
        Ok((Self, PyOrbitEstimator { inner }))
    }
}

pub fn register(module: &PyModule) -> PyResult<()> {
    module.add_class::<PyOrbitEKF>()
}
