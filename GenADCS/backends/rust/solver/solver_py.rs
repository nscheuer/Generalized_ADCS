use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::IntoPyObjectExt;

use super::solver::SolverConfig;

/// Top-level simulation solver configuration: one coupled solver, or an orbital and an attitude
/// solver for split propagation.
///
/// Create the configuration from coupled, or from orbital and attitude with tf, the final time in
/// elapsed seconds (split mode needs a finite nonnegative tf). progress turns the progress display
/// on and progress_chunk_steps is the positive number of steps between its updates.
/// ignore_thruster_force (split mode only) applies thruster torque to the attitude and leaves the
/// thruster force out of the two-body orbit. dynamics defaults to a new DynamicsConfig.
#[pyclass(name = "Solver")]
pub struct PySolver {
    #[pyo3(get, set)]
    dynamics: Py<PyAny>,
    #[pyo3(get, set)]
    orbital: Py<PyAny>,
    #[pyo3(get, set)]
    attitude: Py<PyAny>,
    #[pyo3(get, set)]
    coupled: Py<PyAny>,
    /// Final time in elapsed seconds; None when it was left out in coupled mode, where the
    /// CoupledSolver's own tf is the one used.
    #[pyo3(get, set)]
    tf: Option<f64>,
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
        dynamics: Option<Py<PyAny>>,
        orbital: Option<Py<PyAny>>,
        attitude: Option<Py<PyAny>>,
        coupled: Option<Py<PyAny>>,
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
        if config.mode == super::solver::SolverMode::Coupled {
            py.import("GenADCS.backends.shared.solver_settings")?
                .getattr("check_coupled_settings")?
                .call1((coupled.bind(py), tf, progress, progress_chunk_steps))?;
        }
        if config.mode == super::solver::SolverMode::Split {
            if !tf.is_some_and(|final_time| final_time.is_finite() && final_time >= 0.0) {
                return Err(PyValueError::new_err(
                    "separate solvers require a finite nonnegative tf",
                ));
            }
            let orbital_dt: f64 = orbital.bind(py).getattr("dt")?.extract()?;
            let attitude_dt: f64 = attitude.bind(py).getattr("dt")?.extract()?;
            if orbital_dt != attitude_dt {
                return Err(PyValueError::new_err(
                    "separate propagators require matching dt",
                ));
            }
        }
        let dynamics = match dynamics {
            Some(value) => value,
            None => py
                .import("GenADCS.backends.rust.config")?
                .getattr("DynamicsConfig")?
                .call0()?
                .into_py_any(py)?,
        };
        Ok(Self {
            dynamics,
            orbital,
            attitude,
            coupled,
            tf,
            progress,
            progress_chunk_steps,
            ignore_thruster_force,
            config,
        })
    }

    #[getter]
    fn mode(&self) -> &'static str {
        match self.config.mode {
            super::solver::SolverMode::Split => "split",
            super::solver::SolverMode::Coupled => "coupled",
        }
    }
}
