use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use super::base_py::{record_list, PyOrbitEstimator};
use super::orbit_gnss::orbit_gnss;

#[pyclass(name = "OrbitGNSS", extends = PyOrbitEstimator)]
pub struct PyOrbitGNSS;

#[pymethods]
impl PyOrbitGNSS {
    #[new]
    #[pyo3(signature=(*, measurement_noise_frame="sensor", record=None))]
    fn new(
        measurement_noise_frame: &str,
        record: Option<&PyAny>,
    ) -> PyResult<(Self, PyOrbitEstimator)> {
        let inner = orbit_gnss(measurement_noise_frame, record_list(record)?)
            .map_err(PyValueError::new_err)?;
        Ok((Self, PyOrbitEstimator { inner }))
    }
}

pub fn register(module: &PyModule) -> PyResult<()> {
    module.add_class::<PyOrbitGNSS>()
}
