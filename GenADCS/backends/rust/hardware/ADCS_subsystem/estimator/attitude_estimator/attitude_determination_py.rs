use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use super::attitude_determination::{self, AttitudeQUEST, AttitudeREQUEST, AttitudeTRIAD};
use super::base_py::PyAttitudeEstimator;

fn vec_n3(py: Python<'_>, value: &Bound<'_, PyAny>, label: &str) -> PyResult<Vec<[f64; 3]>> {
    let arr = py
        .import("numpy")?
        .call_method1("asarray", (value, "float64"))?;
    let shape: Vec<usize> = arr.getattr("shape")?.extract()?;
    if shape.len() != 2 || shape[1] != 3 {
        return Err(PyValueError::new_err(format!(
            "{label} must have shape (n, 3)"
        )));
    }
    let rows: Vec<[f64; 3]> = arr.call_method0("tolist")?.extract()?;
    Ok(rows)
}

fn vec3(py: Python<'_>, value: &Bound<'_, PyAny>, label: &str) -> PyResult<[f64; 3]> {
    let arr = py
        .import("numpy")?
        .call_method1("asarray", (value, "float64"))?;
    let shape: Vec<usize> = arr.getattr("shape")?.extract()?;
    if shape != [3] {
        return Err(PyValueError::new_err(format!("{label} must be 3-vectors")));
    }
    arr.call_method0("tolist")?
        .extract::<Vec<f64>>()?
        .try_into()
        .map_err(|_| PyValueError::new_err(format!("{label} must be 3-vectors")))
}

fn out<'py>(py: Python<'py>, value: impl IntoPyObject<'py, Target = PyAny>) -> PyResult<Py<PyAny>> {
    Ok(py
        .import("numpy")?
        .call_method1("asarray", (value,))?
        .into())
}

/// Non-recursive QUEST attitude determination from pairs of body-frame and reference-frame
/// directions.
///
/// Create the estimator. weights holds one positive weight per direction pair for resolve, or one
/// per sensor of the ADCS subsystem in a simulation; None weights all equally. record names the
/// diagnostic fields to record.
#[pyclass(name = "AttitudeQUEST", extends = PyAttitudeEstimator, subclass)]
#[derive(Clone, Debug)]
pub struct PyAttitudeQUEST {
    pub(crate) inner: AttitudeQUEST,
}

#[pymethods]
impl PyAttitudeQUEST {
    #[new]
    #[pyo3(signature = (weights=None, *, record=None))]
    fn new(
        py: Python<'_>,
        weights: Option<&Bound<'_, PyAny>>,
        record: Option<Vec<String>>,
    ) -> PyResult<PyClassInitializer<Self>> {
        let w = match weights {
            None => None,
            Some(val) if val.is_none() => None,
            Some(val) => {
                let arr = py
                    .import("numpy")?
                    .call_method1("asarray", (val, "float64"))?;
                let shape: Vec<usize> = arr.getattr("shape")?.extract()?;
                if shape.len() != 1 {
                    return Err(PyValueError::new_err(
                        "weights must be a finite 1-D array of at least 2 positive values",
                    ));
                }
                Some(arr.call_method0("tolist")?.extract::<Vec<f64>>()?)
            }
        };
        let inner =
            AttitudeQUEST::new(w, record.unwrap_or_default()).map_err(PyValueError::new_err)?;
        let base = PyAttitudeEstimator {
            inner: inner.base.clone(),
        };
        Ok(PyClassInitializer::from(base).add_subclass(Self { inner }))
    }

    #[getter]
    fn weights(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        match self.inner.weights {
            None => Ok(py.None()),
            Some(ref w) => out(py, w.clone()),
        }
    }

    /// Return the unit scalar-first Hamilton quaternion that maps references onto bodies. bodies
    /// and references are (n, 3) arrays with n of 2 or more; each row is a finite nonzero direction
    /// in body or reference axes and need not have unit length.
    fn resolve(
        &self,
        py: Python<'_>,
        bodies: &Bound<'_, PyAny>,
        references: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        let b = vec_n3(py, bodies, "bodies")?;
        let r = vec_n3(py, references, "references")?;
        let q = self.inner.resolve(&b, &r).map_err(PyValueError::new_err)?;
        out(py, q)
    }
}

/// Recursive QUEST (REQUEST) attitude determination that keeps the directions of earlier ticks,
/// turned with the gyroscope rate and faded by rho.
///
/// Create the estimator. rho is the fading factor of the memory per update, greater than 0 and at
/// most 1. weights holds one positive weight per sensor of the ADCS subsystem; None weights all
/// equally. record names the diagnostic fields to record.
#[pyclass(name = "AttitudeREQUEST", extends = PyAttitudeEstimator, subclass)]
#[derive(Clone, Debug)]
pub struct PyAttitudeREQUEST {
    pub(crate) inner: AttitudeREQUEST,
}

#[pymethods]
impl PyAttitudeREQUEST {
    #[new]
    #[pyo3(signature = (rho=1.0, weights=None, *, record=None))]
    fn new(
        py: Python<'_>,
        rho: f64,
        weights: Option<&Bound<'_, PyAny>>,
        record: Option<Vec<String>>,
    ) -> PyResult<PyClassInitializer<Self>> {
        let w = match weights {
            None => None,
            Some(val) if val.is_none() => None,
            Some(val) => {
                let arr = py
                    .import("numpy")?
                    .call_method1("asarray", (val, "float64"))?;
                let shape: Vec<usize> = arr.getattr("shape")?.extract()?;
                if shape.len() != 1 {
                    return Err(PyValueError::new_err(
                        "weights must be a finite 1-D array of at least 2 positive values",
                    ));
                }
                Some(arr.call_method0("tolist")?.extract::<Vec<f64>>()?)
            }
        };
        let inner = AttitudeREQUEST::new(rho, w, record.unwrap_or_default())
            .map_err(PyValueError::new_err)?;
        let base = PyAttitudeEstimator {
            inner: inner.base.clone(),
        };
        Ok(PyClassInitializer::from(base).add_subclass(Self { inner }))
    }

    #[getter]
    fn rho(&self) -> f64 {
        self.inner.rho
    }

    #[getter]
    fn weights(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        match self.inner.weights {
            None => Ok(py.None()),
            Some(ref w) => out(py, w.clone()),
        }
    }
}

/// Non-recursive TRIAD attitude determination from two pairs of body-frame and reference-frame
/// directions.
///
/// Create the estimator. record names the diagnostic fields to record.
#[pyclass(name = "AttitudeTRIAD", extends = PyAttitudeEstimator, subclass)]
#[derive(Clone, Debug)]
pub struct PyAttitudeTRIAD {
    pub(crate) inner: AttitudeTRIAD,
}

#[pymethods]
impl PyAttitudeTRIAD {
    #[new]
    #[pyo3(signature = (*, record=None))]
    fn new(record: Option<Vec<String>>) -> PyResult<PyClassInitializer<Self>> {
        let inner =
            AttitudeTRIAD::new(record.unwrap_or_default()).map_err(PyValueError::new_err)?;
        let base = PyAttitudeEstimator {
            inner: inner.base.clone(),
        };
        Ok(PyClassInitializer::from(base).add_subclass(Self { inner }))
    }

    /// Return the unit scalar-first Hamilton quaternion that maps references onto bodies. b1 and b2
    /// are finite nonzero directions in body axes and r1 and r2 the same directions in reference
    /// axes. Raises ValueError when either pair is parallel.
    fn resolve(
        &self,
        py: Python<'_>,
        b1: &Bound<'_, PyAny>,
        b2: &Bound<'_, PyAny>,
        r1: &Bound<'_, PyAny>,
        r2: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        let b1v = vec3(py, b1, "b1")?;
        let b2v = vec3(py, b2, "b2")?;
        let r1v = vec3(py, r1, "r1")?;
        let r2v = vec3(py, r2, "r2")?;
        let q = self
            .inner
            .resolve(b1v, b2v, r1v, r2v)
            .map_err(PyValueError::new_err)?;
        out(py, q)
    }
}

/// Return the QUEST attitude from weighted direction pairs as the scalar-first Hamilton quaternion
/// q with body = R(q) reference. bodies and references are (n, 3) arrays of directions in body and
/// reference axes (normalized per pair) and weights holds n positive weights. Raises ValueError
/// when no two pairs are non-parallel in both frames.
#[pyfunction]
fn quest(
    py: Python<'_>,
    bodies: &Bound<'_, PyAny>,
    references: &Bound<'_, PyAny>,
    weights: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    let b = vec_n3(py, bodies, "bodies")?;
    let r = vec_n3(py, references, "references")?;
    let w_arr = py
        .import("numpy")?
        .call_method1("asarray", (weights, "float64"))?;
    let w: Vec<f64> = w_arr.call_method0("tolist")?.extract()?;
    let q = attitude_determination::quest(&b, &r, &w).map_err(PyValueError::new_err)?;
    out(py, q)
}

/// Return the TRIAD rotation matrix A with b = A r from two direction pairs. b1 and b2 are
/// directions in body axes and r1 and r2 the same directions in reference axes; the first pair is
/// reproduced exactly. Raises ValueError when either pair is parallel.
#[pyfunction]
fn triad(
    py: Python<'_>,
    b1: &Bound<'_, PyAny>,
    b2: &Bound<'_, PyAny>,
    r1: &Bound<'_, PyAny>,
    r2: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    let b1v = vec3(py, b1, "b1")?;
    let b2v = vec3(py, b2, "b2")?;
    let r1v = vec3(py, r1, "r1")?;
    let r2v = vec3(py, r2, "r2")?;
    let mat = attitude_determination::triad(b1v, b2v, r1v, r2v).map_err(PyValueError::new_err)?;
    out(py, mat.map(|row| row.to_vec()).to_vec())
}

pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyAttitudeQUEST>()?;
    module.add_class::<PyAttitudeTRIAD>()?;
    module.add_class::<PyAttitudeREQUEST>()?;
    module.add_function(wrap_pyfunction!(quest, module)?)?;
    module.add_function(wrap_pyfunction!(triad, module)?)?;
    Ok(())
}
