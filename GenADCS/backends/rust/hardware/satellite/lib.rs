#![allow(non_local_definitions)]
use pyo3::prelude::*;
pub mod satellite;
use satellite::Satellite as NativeSatellite;
mod satellite_py;
use satellite_py::PySatellite;
#[pymodule(gil_used = true)]
fn _satellite(_py: Python<'_>, m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PySatellite>()?;
    Ok(())
}
