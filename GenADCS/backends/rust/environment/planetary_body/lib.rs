#![allow(non_local_definitions)]
use pyo3::prelude::*;

#[allow(dead_code)]
#[path = "../../helpers/earth_constants.rs"]
mod earth_constants;

pub mod earth;
mod earth_py;
pub mod planetary_body;
mod planetary_body_py;

#[pymodule(gil_used = true)]
fn _planetary_body(_py: Python<'_>, m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<planetary_body_py::PlanetaryBodyPy>()?;
    m.add_class::<earth_py::EarthPy>()?;
    Ok(())
}
