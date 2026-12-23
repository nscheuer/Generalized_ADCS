use numpy::ToPyArray;
use pyo3::prelude::*;

use super::super::{dynamics_py, Runtime};
use super::reference_attitude_propagator::set_reference;

/// Set the scalar-first quaternion from GCRF to body axes and the body rate (rad/s) of the packed
/// state y to the reference pointing at UTC Julian date jd, and return y. mode is 0 (nadir), 1
/// (along-track) or 2 (Sun pointing).
#[pyfunction]
#[pyo3(signature=(y,jd,mode,runtime))]
pub(crate) fn set_reference_attitude(
    py: Python<'_>,
    y: &Bound<'_, PyAny>,
    jd: f64,
    mode: i32,
    runtime: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    let mut y = dynamics_py::numbers(py, y)?;
    let ephemeris_path: Option<String> = if mode == 2 {
        Some(runtime.getattr("ephemeris_path")?.extract()?)
    } else {
        None
    };
    let mut runtime = Runtime::from_py(py, runtime)?;
    if let Some(path) = ephemeris_path {
        if runtime.ephemeris.is_none() {
            runtime.ephemeris = Some(
                ephemeris_native::NativeEphemeris::from_path(std::path::Path::new(&path))
                    .map_err(pyo3::exceptions::PyValueError::new_err)?,
            );
        }
    }
    set_reference(&mut y, jd, mode, &runtime).map_err(pyo3::exceptions::PyValueError::new_err)?;
    Ok(y.to_pyarray(py).into_any().unbind())
}
