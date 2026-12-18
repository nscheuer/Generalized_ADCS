use super::planetary_body_py::PlanetaryBodyPy;
use pyo3::prelude::*;

/// Earth as the central body, with the gravitational parameter 3.986004415e14 m^3/s^2 and the WGS
/// 84 equatorial radius 6378137.0 m.
#[pyclass(name = "Earth", extends = PlanetaryBodyPy)]
pub struct EarthPy;

#[pymethods]
impl EarthPy {
    #[new]
    fn new() -> (Self, PlanetaryBodyPy) {
        (
            Self,
            PlanetaryBodyPy {
                body: super::earth::Earth::planetary_body(),
            },
        )
    }
}
