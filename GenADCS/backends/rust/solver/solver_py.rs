use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;

use super::solver::SolverConfig;

const DYNAMICS_NOT_USED: &str = "Solver.dynamics is not used by simulate(): pass the \
    DynamicsConfig with the force and torque models as the dynamics argument of simulate()";

/// Solver.dynamics is kept for compatibility. It must hold no model; None
/// becomes an empty DynamicsConfig.
fn checked_dynamics(py: Python<'_>, value: Option<PyObject>) -> PyResult<PyObject> {
    match value {
        Some(value) if !value.is_none(py) => {
            let object = value.as_ref(py);
            let (forces, torques) = match (object.getattr("forces"), object.getattr("torques")) {
                (Ok(forces), Ok(torques)) => (forces, torques),
                _ => {
                    return Err(PyTypeError::new_err(
                        "dynamics must be a DynamicsConfig or None",
                    ))
                }
            };
            if forces.len()? != 0 || torques.len()? != 0 {
                return Err(PyValueError::new_err(DYNAMICS_NOT_USED));
            }
            Ok(value)
        }
        _ => Ok(py
            .import("GenADCS.backends.rust.config")?
            .getattr("DynamicsConfig")?
            .call0()?
            .into_py(py)),
    }
}

#[pyclass(name = "Solver")]
pub struct PySolver {
    #[pyo3(get)]
    dynamics: PyObject,
    #[pyo3(get, set)]
    orbital: PyObject,
    #[pyo3(get, set)]
    attitude: PyObject,
    #[pyo3(get, set)]
    coupled: PyObject,
    #[pyo3(get, set)]
    tf: f64,
    #[pyo3(get, set)]
    progress: bool,
    #[pyo3(get, set)]
    progress_chunk_steps: usize,
    /// Split mode only: apply thruster torque to the attitude and leave the
    /// thruster force out of the two-body orbit instead of rejecting thrusters.
    #[pyo3(get, set)]
    ignore_thruster_force: bool,
    config: SolverConfig,
}

#[pymethods]
impl PySolver {
    #[new]
    #[pyo3(signature=(dynamics=None,orbital=None,attitude=None,coupled=None,tf=None,progress=true,progress_chunk_steps=500,ignore_thruster_force=false))]
    fn new(
        py: Python<'_>,
        dynamics: Option<PyObject>,
        orbital: Option<PyObject>,
        attitude: Option<PyObject>,
        coupled: Option<PyObject>,
        tf: Option<f64>,
        progress: bool,
        progress_chunk_steps: usize,
        ignore_thruster_force: bool,
    ) -> PyResult<Self> {
        let orbital = orbital.unwrap_or_else(|| py.None());
        let attitude = attitude.unwrap_or_else(|| py.None());
        let coupled = coupled.unwrap_or_else(|| py.None());
        let config = SolverConfig::new(
            !coupled.is_none(py),
            !orbital.is_none(py),
            !attitude.is_none(py),
        )
        .map_err(PyValueError::new_err)?;
        if progress_chunk_steps == 0 {
            return Err(PyValueError::new_err(
                "progress_chunk_steps must be a positive integer",
            ));
        }
        if config.mode == super::solver::SolverMode::Coupled && ignore_thruster_force {
            return Err(PyValueError::new_err(
                "ignore_thruster_force applies to the split solver only; \
                 a CoupledSolver applies the thruster force",
            ));
        }
        let final_time = tf.unwrap_or(0.0);
        if config.mode == super::solver::SolverMode::Split {
            if tf.is_none() || !final_time.is_finite() || final_time < 0.0 {
                return Err(PyValueError::new_err(
                    "separate solvers require a finite nonnegative tf",
                ));
            }
            let orbital_dt: f64 = orbital.as_ref(py).getattr("dt")?.extract()?;
            let attitude_dt: f64 = attitude.as_ref(py).getattr("dt")?.extract()?;
            if orbital_dt != attitude_dt {
                return Err(PyValueError::new_err(
                    "separate propagators require matching dt",
                ));
            }
        }
        let dynamics = checked_dynamics(py, dynamics)?;
        Ok(Self {
            dynamics,
            orbital,
            attitude,
            coupled,
            tf: final_time,
            progress,
            progress_chunk_steps,
            ignore_thruster_force,
            config,
        })
    }

    #[setter]
    fn set_dynamics(&mut self, py: Python<'_>, value: Option<PyObject>) -> PyResult<()> {
        self.dynamics = checked_dynamics(py, value)?;
        Ok(())
    }

    #[getter]
    fn mode(&self) -> &'static str {
        match self.config.mode {
            super::solver::SolverMode::Split => "split",
            super::solver::SolverMode::Coupled => "coupled",
        }
    }
}
