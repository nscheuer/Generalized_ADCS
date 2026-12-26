use numpy::ToPyArray;
use pyo3::prelude::*;

use super::super::{dynamics_py, Runtime};
use super::rk4_attitude_propagator::attitude_rk4;

/// Advance attitude by dt seconds from UTC Julian date jd with the orbit held fixed.
#[pyfunction]
#[pyo3(signature=(y,jd,dt,runtime))]
pub(crate) fn rk4_attitude_step(
    py: Python<'_>,
    y: &Bound<'_, PyAny>,
    jd: f64,
    dt: f64,
    runtime: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    let y = dynamics_py::numbers(py, y)?;
    let runtime = Runtime::from_py(py, runtime)?;
    // A single step holds the draw of step 0, like integrate over one step.
    runtime.body_disturbances.refresh(0);
    let result =
        attitude_rk4(&y, jd, dt, &runtime).map_err(pyo3::exceptions::PyValueError::new_err)?;
    Ok(result.to_pyarray(py).into_any().unbind())
}
