//! PyO3 boundary of the star catalogue.
use crate::star_catalogue::{CatalogueSource, StarCatalogue, STAR_EARTH_RADIUS_M};
use pyo3::exceptions::{PyIOError, PyValueError};
use pyo3::prelude::*;
use pyo3::IntoPyObjectExt;
use pyo3::types::PyDict;
use std::path::{Path, PathBuf};
use std::sync::Arc;

fn floats(py: Python<'_>, x: &Bound<'_, PyAny>) -> PyResult<Vec<f64>> {
    py.import("numpy")?
        .call_method1("asarray", (x, "float64"))?
        .call_method0("ravel")?
        .extract()
}
fn integers(py: Python<'_>, x: &Bound<'_, PyAny>) -> PyResult<Vec<i64>> {
    py.import("numpy")?
        .call_method1("asarray", (x, "int64"))?
        .call_method0("ravel")?
        .extract()
}
fn rows(py: Python<'_>, x: &Bound<'_, PyAny>) -> PyResult<Vec<[f64; 3]>> {
    let flat = floats(py, x)?;
    if flat.len() % 3 != 0 {
        return Err(PyValueError::new_err(
            "directions must be (n, 3) and vmag (n,)",
        ));
    }
    Ok(flat.chunks(3).map(|c| [c[0], c[1], c[2]]).collect())
}
fn vector(py: Python<'_>, x: &Bound<'_, PyAny>, name: &str) -> PyResult<[f64; 3]> {
    floats(py, x)?
        .try_into()
        .map_err(|_| PyValueError::new_err(format!("{name} must be a finite 3-vector")))
}
fn optional_vector(py: Python<'_>, x: Option<&Bound<'_, PyAny>>, name: &str) -> PyResult<[f64; 3]> {
    match x {
        Some(v) if !v.is_none() => vector(py, v, name),
        _ => Ok([0.0; 3]),
    }
}
fn array<T: numpy::Element>(py: Python<'_>, values: Vec<T>) -> Py<PyAny> {
    numpy::PyArray1::from_vec(py, values).into_any().unbind()
}
fn indices(py: Python<'_>, values: Vec<usize>) -> Py<PyAny> {
    array(py, values.into_iter().map(|k| k as i64).collect::<Vec<_>>())
}

/// The bundled Bright Star Catalogue inside the installed GenADCS package.
pub fn package_bright_star_path(py: Python<'_>) -> PyResult<PathBuf> {
    let package_file: String = py.import("GenADCS")?.getattr("__file__")?.extract()?;
    let package_dir = Path::new(&package_file)
        .parent()
        .ok_or_else(|| PyIOError::new_err("cannot locate GenADCS package directory"))?;
    Ok(package_dir.join("kernels/environment/star_catalogue/bsc5/bsc5_catalog.dat"))
}

/// Native catalogue from any object with `directions`, `vmag` and `ids`
/// arrays (a StarCatalogue of any backend), keeping its `source` tag.
pub fn star_catalogue_from_py(py: Python<'_>, value: &Bound<'_, PyAny>) -> PyResult<StarCatalogue> {
    let mut catalogue = StarCatalogue::new(
        rows(py, &value.getattr("directions")?)?,
        floats(py, &value.getattr("vmag")?)?,
        Some(integers(py, &value.getattr("ids")?)?),
        None,
    )
    .map_err(PyValueError::new_err)?;
    if let Ok(source) = value.getattr("source") {
        if !source.is_none() {
            let kind: String = source.get_item("kind")?.extract()?;
            catalogue.source = match kind.as_str() {
                "default" => CatalogueSource::Default,
                "bright_star" => {
                    CatalogueSource::BrightStar(source.get_item("max_vmag")?.extract()?)
                }
                _ => CatalogueSource::Custom,
            };
        }
    }
    Ok(catalogue)
}

/// Catalogue of fixed inertial star directions with visual magnitudes, sorted brightest first.
///
/// Create a catalogue from directions of shape (n, 3) in inertial axes (each row is normalized) and
/// n apparent visual magnitudes vmag. ids are optional integer identifiers (0 to n - 1 by default)
/// and names optional star names.
#[pyclass(name = "StarCatalogue")]
#[derive(Clone)]
pub struct PyStarCatalogue {
    pub inner: Arc<StarCatalogue>,
}

#[pymethods]
impl PyStarCatalogue {
    #[new]
    #[pyo3(signature=(directions, vmag, ids=None, names=None))]
    fn new(
        py: Python<'_>,
        directions: &Bound<'_, PyAny>,
        vmag: &Bound<'_, PyAny>,
        ids: Option<&Bound<'_, PyAny>>,
        names: Option<Vec<String>>,
    ) -> PyResult<Self> {
        let ids = ids
            .filter(|x| !x.is_none())
            .map(|x| integers(py, x))
            .transpose()?;
        Ok(Self {
            inner: Arc::new(
                StarCatalogue::new(rows(py, directions)?, floats(py, vmag)?, ids, names)
                    .map_err(PyValueError::new_err)?,
            ),
        })
    }
    /// Create a catalogue from right ascension and declination arrays (rad) with visual magnitudes,
    /// optional identifiers and optional names.
    #[staticmethod]
    #[pyo3(signature=(ra, dec, vmag, ids=None, names=None))]
    fn from_ra_dec(
        py: Python<'_>,
        ra: &Bound<'_, PyAny>,
        dec: &Bound<'_, PyAny>,
        vmag: &Bound<'_, PyAny>,
        ids: Option<&Bound<'_, PyAny>>,
        names: Option<Vec<String>>,
    ) -> PyResult<Self> {
        let ids = ids
            .filter(|x| !x.is_none())
            .map(|x| integers(py, x))
            .transpose()?;
        Ok(Self {
            inner: Arc::new(
                StarCatalogue::from_ra_dec(
                    &floats(py, ra)?,
                    &floats(py, dec)?,
                    floats(py, vmag)?,
                    ids,
                    names,
                )
                .map_err(PyValueError::new_err)?,
            ),
        })
    }
    /// Return the catalogue of 30 bright navigation stars (HIP identifiers).
    #[staticmethod]
    fn default() -> Self {
        Self {
            inner: Arc::new(StarCatalogue::default_catalogue()),
        }
    }
    /// Return the Yale Bright Star Catalogue (HR identifiers), limited to stars with a visual
    /// magnitude up to max_vmag; None keeps all stars. path selects a catalogue file in the CDS
    /// V/50 format instead of the bundled one.
    #[staticmethod]
    #[pyo3(signature=(max_vmag=Some(6.5), path=None))]
    fn bright_star(py: Python<'_>, max_vmag: Option<f64>, path: Option<PathBuf>) -> PyResult<Self> {
        let bundled = path.is_none();
        let file = match path {
            Some(p) => p,
            None => package_bright_star_path(py)?,
        };
        let mut catalogue =
            StarCatalogue::bright_star(max_vmag, &file).map_err(PyValueError::new_err)?;
        if bundled {
            catalogue.source = CatalogueSource::BrightStar(max_vmag);
        }
        Ok(Self {
            inner: Arc::new(catalogue),
        })
    }
    /// Return the path of the bundled Bright Star Catalogue file.
    #[staticmethod]
    fn bright_star_path(py: Python<'_>) -> PyResult<PathBuf> {
        package_bright_star_path(py)
    }
    fn __len__(&self) -> usize {
        self.inner.len()
    }
    #[getter]
    fn directions(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let flat: Vec<f64> = self.inner.directions().iter().flatten().copied().collect();
        array(py, flat).call_method1(py, "reshape", (self.inner.len(), 3))
    }
    #[getter]
    fn vmag(&self, py: Python<'_>) -> Py<PyAny> {
        array(py, self.inner.vmag().to_vec())
    }
    #[getter]
    fn ids(&self, py: Python<'_>) -> Py<PyAny> {
        array(py, self.inner.ids().to_vec())
    }
    #[getter]
    fn names(&self) -> Option<Vec<String>> {
        if self.inner.names().is_empty() && !self.inner.is_empty() {
            None
        } else {
            Some(self.inner.names().to_vec())
        }
    }
    #[getter]
    fn ra(&self, py: Python<'_>) -> Py<PyAny> {
        array(py, self.inner.ra())
    }
    #[getter]
    fn dec(&self, py: Python<'_>) -> Py<PyAny> {
        array(py, self.inner.dec())
    }
    #[getter]
    fn source(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let source = PyDict::new(py);
        match self.inner.source {
            CatalogueSource::Custom => return Ok(py.None()),
            CatalogueSource::Default => source.set_item("kind", "default")?,
            CatalogueSource::BrightStar(limit) => {
                source.set_item("kind", "bright_star")?;
                source.set_item("max_vmag", limit)?;
            }
        }
        Ok(source.into_py_any(py)?)
    }
    /// Return the indices of the stars within radius (rad) of direction, an inertial vector,
    /// brightest first. max_vmag limits the visual magnitude.
    #[pyo3(signature=(direction, radius, max_vmag=None))]
    fn stars_in_cone(
        &self,
        py: Python<'_>,
        direction: &Bound<'_, PyAny>,
        radius: f64,
        max_vmag: Option<f64>,
    ) -> PyResult<Py<PyAny>> {
        let found = self
            .inner
            .stars_in_cone(vector(py, direction, "direction")?, radius, max_vmag)
            .map_err(PyValueError::new_err)?;
        Ok(indices(py, found))
    }
    /// Return the indices of the stars inside a box of right ascension and declination (rad). The
    /// box wraps in right ascension when ra_min is greater than ra_max. max_vmag limits the visual
    /// magnitude.
    #[pyo3(signature=(ra_min, ra_max, dec_min, dec_max, max_vmag=None))]
    fn stars_in_region(
        &self,
        py: Python<'_>,
        ra_min: f64,
        ra_max: f64,
        dec_min: f64,
        dec_max: f64,
        max_vmag: Option<f64>,
    ) -> PyResult<Py<PyAny>> {
        let found = self
            .inner
            .stars_in_region(ra_min, ra_max, dec_min, dec_max, max_vmag)
            .map_err(PyValueError::new_err)?;
        Ok(indices(py, found))
    }
    /// Return the indices of the stars inside a box of right ascension and declination (rad). Same
    /// as stars_in_region.
    #[pyo3(signature=(ra_min, ra_max, dec_min, dec_max, max_vmag=None))]
    fn load_sky_swath(
        &self,
        py: Python<'_>,
        ra_min: f64,
        ra_max: f64,
        dec_min: f64,
        dec_max: f64,
        max_vmag: Option<f64>,
    ) -> PyResult<Py<PyAny>> {
        self.stars_in_region(py, ra_min, ra_max, dec_min, dec_max, max_vmag)
    }
    /// Return the indices of the stars within fov_half_angle (rad) of boresight, an inertial
    /// vector, that are not behind the Earth or the Moon. position is the Earth-centered spacecraft
    /// position (m); None skips the Earth test. moon is the Moon position relative to the
    /// spacecraft (m); None skips the Moon test. earth_radius is in m.
    #[pyo3(signature=(boresight, fov_half_angle, position=None, moon=None, earth_radius=STAR_EARTH_RADIUS_M))]
    fn visible_stars(
        &self,
        py: Python<'_>,
        boresight: &Bound<'_, PyAny>,
        fov_half_angle: f64,
        position: Option<&Bound<'_, PyAny>>,
        moon: Option<&Bound<'_, PyAny>>,
        earth_radius: f64,
    ) -> PyResult<Py<PyAny>> {
        let found = self
            .inner
            .visible_stars(
                vector(py, boresight, "boresight")?,
                fov_half_angle,
                optional_vector(py, position, "position")?,
                earth_radius,
                optional_vector(py, moon, "moon")?,
            )
            .map_err(PyValueError::new_err)?;
        Ok(indices(py, found))
    }
    /// Return the number of stars that visible_stars returns for the same arguments.
    #[pyo3(signature=(boresight, fov_half_angle, position=None, moon=None, earth_radius=STAR_EARTH_RADIUS_M))]
    fn count_visible_stars(
        &self,
        py: Python<'_>,
        boresight: &Bound<'_, PyAny>,
        fov_half_angle: f64,
        position: Option<&Bound<'_, PyAny>>,
        moon: Option<&Bound<'_, PyAny>>,
        earth_radius: f64,
    ) -> PyResult<usize> {
        Ok(self
            .inner
            .visible_stars(
                vector(py, boresight, "boresight")?,
                fov_half_angle,
                optional_vector(py, position, "position")?,
                earth_radius,
                optional_vector(py, moon, "moon")?,
            )
            .map_err(PyValueError::new_err)?
            .len())
    }
}
