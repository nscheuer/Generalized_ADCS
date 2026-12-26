#![allow(non_local_definitions)]
//! Star catalogues and star visibility for star trackers.
use pyo3::prelude::*;

#[allow(dead_code)]
#[path = "../../helpers/earth_constants.rs"]
mod earth_constants;

pub mod star_catalogue;
pub mod star_catalogue_py;

pub use star_catalogue::{disc_cosine, StarCatalogue, MOON_RADIUS_M, STAR_EARTH_RADIUS_M};
pub use star_catalogue_py::{star_catalogue_from_py, PyStarCatalogue};

#[cfg(test)]
#[path = "../../../../tests/backends/rust/environment/star_catalogue/test_star_catalogue.rs"]
mod tests;

#[pymodule(gil_used = true)]
fn _star_catalogue(_py: Python<'_>, m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("MOON_RADIUS_M", MOON_RADIUS_M)?;
    m.add_class::<PyStarCatalogue>()?;
    Ok(())
}
