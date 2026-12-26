use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use super::base_py::{record_list, PyOrbitEstimator};
use super::orbit_gnss::orbit_gnss;

/// Orbit estimator that takes the newest finite GNSS reading as the estimate, with no dynamics.
///
/// Create the pass-through. measurement_noise_frame is sensor (the 6 x 6 inertial covariance of the
/// GNSS sensor) or ecef (per-axis variances in ECEF axes, rotated into GCRF). record names the
/// diagnostic fields to record.
#[pyclass(name = "OrbitGNSS", extends = PyOrbitEstimator)]
pub struct PyOrbitGNSS;

#[pymethods]
impl PyOrbitGNSS {
    #[new]
    #[pyo3(signature=(*, measurement_noise_frame="sensor", record=None))]
    fn new(
        measurement_noise_frame: &str,
        record: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<(Self, PyOrbitEstimator)> {
        let inner = orbit_gnss(measurement_noise_frame, record_list(record)?)
            .map_err(PyValueError::new_err)?;
        Ok((Self, PyOrbitEstimator { inner }))
    }
}

pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyOrbitGNSS>()
}
