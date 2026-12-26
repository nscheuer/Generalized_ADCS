use super::planetary_body_py::PlanetaryBodyPy;
use pyo3::prelude::*;

/// Earth as the central body, with the gravitational parameter and the WGS 84 equatorial radius
/// of the generated Earth constants.
#[pyclass(name = "Earth", extends = PlanetaryBodyPy)]
pub struct EarthPy;

#[pymethods]
impl EarthPy {
    #[new]
    fn new() -> PyClassInitializer<Self> {
        PyClassInitializer::from(PlanetaryBodyPy {
            body: super::earth::Earth::planetary_body(),
        })
        .add_subclass(Self)
    }
}
