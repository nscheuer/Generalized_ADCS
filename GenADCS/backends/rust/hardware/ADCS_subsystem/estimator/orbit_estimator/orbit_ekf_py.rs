use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use super::base_py::{matrix, record_list, vector, PyOrbitEstimator};
use super::orbit_ekf::orbit_ekf;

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
