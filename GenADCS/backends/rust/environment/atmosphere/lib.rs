#![allow(non_local_definitions)]
use pyo3::exceptions::{PyNotImplementedError, PyValueError};
use pyo3::prelude::*;
use pyo3::IntoPyObjectExt;

#[allow(dead_code)]
#[path = "../../helpers/earth_constants.rs"]
mod earth_constants;

include!("NRMLSISE00/_nrlmsise00_core.rs");
include!("NRMLSISE00/nrlmsise00.rs");
include!("NRMLSISE00/nrlmsise00_py.rs");
include!("atmospheric_model.rs");
include!("atmospheric_model_py.rs");
include!("SMAD/smad.rs");
include!("SMAD/smad_py.rs");
include!("native.rs");
include!("space_weather/space_weather.rs");
include!("space_weather/space_weather_py.rs");

#[cfg(test)]
#[path = "../../../../tests/backends/rust/environment/atmosphere/test_atmosphere.rs"]
mod tests;
#[cfg(test)]
#[path = "../../../../tests/backends/rust/environment/atmosphere/test_smad.rs"]
mod smad_tests;

#[cfg(test)]
#[path = "../../../../tests/backends/rust/environment/atmosphere/test_space_weather.rs"]
mod space_weather_tests;

#[pymodule(gil_used = true)]
fn _atmosphere(py: Python<'_>, m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(nrlmsise00_density_geodetic, m)?)?;
    m.add_function(wrap_pyfunction!(nrlmsise00_density, m)?)?;
    m.add_function(wrap_pyfunction!(atmospheric_density, m)?)?;
    m.add_function(wrap_pyfunction!(co_rotating_atmosphere_velocity, m)?)?;
    m.add("EARTH_ROTATION_RATE_RAD_S", EARTH_ROTATION_RATE_RAD_S)?;
    m.add_class::<AtmosphericModel>()?;
    m.add_class::<PySpaceWeather>()?;
    m.add_class::<NRLMSISE00>()?;
    m.add("NRMLSISE", m.getattr("NRLMSISE00")?)?;
    register_smad(py, m)?;
    Ok(())
}
