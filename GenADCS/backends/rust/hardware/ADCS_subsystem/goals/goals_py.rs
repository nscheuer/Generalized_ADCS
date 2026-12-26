use std::path::Path;
use std::sync::{Arc, OnceLock};

use ephemeris_native::NativeEphemeris;
use numpy::{PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods, ToPyArray};
use pyo3::exceptions::{PyIOError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyBool;

use super::along_track_goal::AlongTrackGoal as NativeAlongTrackGoal;
use super::angular_rate_goal::AngularRateGoal as NativeAngularRateGoal;
use super::anti_bfield_goal::AntiBFieldGoal as NativeAntiBFieldGoal;
use super::bfield_goal::BFieldGoal as NativeBFieldGoal;
use super::bfield_goal_base::{shared_field_model, MISSING_FIELD_MODEL};
use super::coordinate_fmc_goal::CoordinateFMCGoal as NativeCoordinateFMCGoal;
use super::coordinate_goal::CoordinateGoal as NativeCoordinateGoal;
use super::cross_track_goal::CrossTrackGoal as NativeCrossTrackGoal;
use super::goal::{Goal, GoalReference, DEFAULT_MU};
use super::nadir_goal::NadirGoal as NativeNadirGoal;
use super::no_goal::NoGoal as NativeNoGoal;
use super::perp_bfield_goal::PerpBFieldGoal as NativePerpBFieldGoal;
use super::quaternion_goal::QuaternionGoal as NativeQuaternionGoal;
use super::sun_goal::SunGoal as NativeSunGoal;
use super::two_vector_goal::TwoVectorGoal as NativeTwoVectorGoal;
use super::vector_goal::VectorGoal as NativeVectorGoal;
use super::velocity_goal::VelocityGoal as NativeVelocityGoal;
use super::zenith_goal::ZenithGoal as NativeZenithGoal;

static DEFAULT_SUN_EPHEMERIS: OnceLock<Arc<NativeEphemeris>> = OnceLock::new();

fn default_ephemeris(py: Python<'_>) -> PyResult<Arc<NativeEphemeris>> {
    if let Some(eph) = DEFAULT_SUN_EPHEMERIS.get() {
        return Ok(Arc::clone(eph));
    }
    let package_file: String = py.import("GenADCS")?.getattr("__file__")?.extract()?;
    let package_dir = Path::new(&package_file)
        .parent()
        .ok_or_else(|| PyIOError::new_err("cannot locate GenADCS package directory"))?;
    let kernel_path = package_dir.join("kernels/environment/ephemeris/de421/de421.bsp");
    let eph = Arc::new(NativeEphemeris::from_path(&kernel_path).map_err(PyValueError::new_err)?);
    let _ = DEFAULT_SUN_EPHEMERIS.set(Arc::clone(&eph));
    Ok(eph)
}

/// The altitude in kilometres, also when it is given as `alt`, the old name of `alt_km`.
pub fn altitude_km(py: Python<'_>, alt_km: f64, alt: Option<f64>) -> PyResult<f64> {
    let Some(alt) = alt else {
        return Ok(alt_km);
    };
    if alt_km != 0.0 {
        return Err(PyTypeError::new_err("give alt_km only, not also alt"));
    }
    let category = py.get_type::<pyo3::exceptions::PyDeprecationWarning>();
    PyErr::warn(
        py,
        category.as_any(),
        c"alt is now called alt_km (still in kilometres); alt will be removed later",
        1,
    )?;
    Ok(alt)
}

fn extract_mu(runtime: Option<&Bound<'_, PyAny>>) -> PyResult<f64> {
    match runtime {
        None => Ok(DEFAULT_MU),
        Some(rt) => rt.getattr("mu")?.extract::<f64>(),
    }
}

fn extract_state(py: Python<'_>, state: &Bound<'_, PyAny>) -> PyResult<Vec<f64>> {
    let array = py
        .import("numpy")?
        .call_method1("asarray", (state, "float64"))?;
    let readonly = array.extract::<PyReadonlyArray1<f64>>().map_err(|_| {
        PyValueError::new_err("goal state must have a finite 13-element spacecraft-state prefix")
    })?;
    Ok(readonly.to_vec()?)
}

fn extract_vec<const N: usize>(
    py: Python<'_>,
    value: &Bound<'_, PyAny>,
    err_msg: &str,
) -> PyResult<[f64; N]> {
    let array = py
        .import("numpy")?
        .call_method1("asarray", (value, "float64"))?;
    let readonly = array
        .extract::<PyReadonlyArray1<f64>>()
        .map_err(|_| PyValueError::new_err(err_msg.to_string()))?;
    let view = readonly.as_array();
    if view.len() != N {
        return Err(PyValueError::new_err(err_msg.to_string()));
    }
    // Index the view in logical order, including reversed or strided columns.
    Ok(std::array::from_fn(|i| view[i]))
}

fn extract_mat2x3(py: Python<'_>, value: &Bound<'_, PyAny>) -> PyResult<[[f64; 3]; 2]> {
    let err_msg = "inertial_vectors and body_vectors must each have shape (2, 3)";
    let array = py
        .import("numpy")?
        .call_method1("asarray", (value, "float64"))?;
    let readonly = array
        .extract::<PyReadonlyArray2<f64>>()
        .map_err(|_| PyValueError::new_err(err_msg))?;
    if readonly.shape() != [2, 3] {
        return Err(PyValueError::new_err(err_msg));
    }
    let view = readonly.as_array();
    Ok([
        [view[[0, 0]], view[[0, 1]], view[[0, 2]]],
        [view[[1, 0]], view[[1, 1]], view[[1, 2]]],
    ])
}

fn eval_goal_py(
    py: Python<'_>,
    goal: &dyn Goal,
    state: &Bound<'_, PyAny>,
    epoch_jd: f64,
    runtime: Option<&Bound<'_, PyAny>>,
) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
    let state_vec = extract_state(py, state)?;
    let mu = extract_mu(runtime)?;
    let (q_opt, r_opt): GoalReference = goal
        .reference(&state_vec, epoch_jd, mu)
        .map_err(PyValueError::new_err)?;
    let q_py = match q_opt {
        Some(q) => q.to_pyarray(py).into_any().unbind(),
        None => py.None(),
    };
    let r_py = match r_opt {
        Some(r) => r.to_pyarray(py).into_any().unbind(),
        None => py.None(),
    };
    Ok((q_py, r_py))
}

/// Base class of the attitude goals. A goal turns the spacecraft state and the time into a
/// reference attitude and a reference body rate.
#[pyclass(name = "Goal", subclass)]
pub struct PyGoal;

/// Goal that sets no reference attitude and no reference rate.
///
/// Create the goal. It takes no arguments.
#[pyclass(name = "NoGoal", extends = PyGoal)]
pub struct PyNoGoal {
    inner: NativeNoGoal,
}

#[pymethods]
impl PyNoGoal {
    #[new]
    fn new() -> (Self, PyGoal) {
        (
            Self {
                inner: NativeNoGoal::new(),
            },
            PyGoal,
        )
    }

    /// Return (q_ref, w_ref) for a spacecraft state and time. state starts with the attitude
    /// quaternion (scalar-first, GCRF to body axes), the body angular velocity (rad/s), the GCRF
    /// position (m) and the GCRF velocity (m/s). epoch_jd is the Julian date (UTC). runtime, when
    /// given, supplies mu, the gravitational parameter in m^3/s^2. q_ref is the scalar-first
    /// reference quaternion from GCRF to body axes and w_ref the reference body rate in body axes
    /// (rad/s); a part that the goal does not set is None.
    #[pyo3(signature = (state, epoch_jd, runtime=None))]
    fn reference(
        &self,
        py: Python<'_>,
        state: &Bound<'_, PyAny>,
        epoch_jd: f64,
        runtime: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
        eval_goal_py(py, &self.inner, state, epoch_jd, runtime)
    }

    #[pyo3(signature = (state, epoch_jd, runtime=None))]
    fn __call__(
        &self,
        py: Python<'_>,
        state: &Bound<'_, PyAny>,
        epoch_jd: f64,
        runtime: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
        eval_goal_py(py, &self.inner, state, epoch_jd, runtime)
    }
}

/// Goal that holds a fixed attitude quaternion with an optional body rate.
///
/// Create the goal. quaternion is the scalar-first Hamilton quaternion (w, x, y, z) from GCRF to
/// body axes; it is normalized. rate is the reference body rate in body axes (rad/s, default zero).
#[pyclass(name = "QuaternionGoal", extends = PyGoal)]
pub struct PyQuaternionGoal {
    inner: NativeQuaternionGoal,
}

#[pymethods]
impl PyQuaternionGoal {
    #[new]
    #[pyo3(signature = (quaternion, rate=None))]
    fn new(
        py: Python<'_>,
        quaternion: &Bound<'_, PyAny>,
        rate: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<(Self, PyGoal)> {
        let q = extract_vec::<4>(
            py,
            quaternion,
            "quaternion must be a finite 4-element vector",
        )?;
        let r = match rate {
            Some(val) => Some(extract_vec::<3>(
                py,
                val,
                "rate must be a finite 3-element vector",
            )?),
            None => None,
        };
        let inner = NativeQuaternionGoal::new(q, r).map_err(PyValueError::new_err)?;
        Ok((Self { inner }, PyGoal))
    }

    #[getter]
    fn quaternion(&self, py: Python<'_>) -> Py<PyAny> {
        self.inner.quaternion.to_pyarray(py).into_any().unbind()
    }

    #[getter]
    fn rate(&self, py: Python<'_>) -> Py<PyAny> {
        self.inner.rate.to_pyarray(py).into_any().unbind()
    }

    /// Return (q_ref, w_ref) for a spacecraft state and time. state starts with the attitude
    /// quaternion (scalar-first, GCRF to body axes), the body angular velocity (rad/s), the GCRF
    /// position (m) and the GCRF velocity (m/s). epoch_jd is the Julian date (UTC). runtime, when
    /// given, supplies mu, the gravitational parameter in m^3/s^2. q_ref is the scalar-first
    /// reference quaternion from GCRF to body axes and w_ref the reference body rate in body axes
    /// (rad/s); a part that the goal does not set is None.
    #[pyo3(signature = (state, epoch_jd, runtime=None))]
    fn reference(
        &self,
        py: Python<'_>,
        state: &Bound<'_, PyAny>,
        epoch_jd: f64,
        runtime: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
        eval_goal_py(py, &self.inner, state, epoch_jd, runtime)
    }

    #[pyo3(signature = (state, epoch_jd, runtime=None))]
    fn __call__(
        &self,
        py: Python<'_>,
        state: &Bound<'_, PyAny>,
        epoch_jd: f64,
        runtime: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
        eval_goal_py(py, &self.inner, state, epoch_jd, runtime)
    }
}

/// Goal that tracks a constant body rate and sets no reference attitude.
///
/// Create the goal. rate is the reference body angular velocity in body axes (rad/s).
#[pyclass(name = "AngularRateGoal", extends = PyGoal)]
pub struct PyAngularRateGoal {
    inner: NativeAngularRateGoal,
}

#[pymethods]
impl PyAngularRateGoal {
    #[new]
    fn new(py: Python<'_>, rate: &Bound<'_, PyAny>) -> PyResult<(Self, PyGoal)> {
        let r = extract_vec::<3>(py, rate, "rate must be a finite 3-element vector")?;
        let inner = NativeAngularRateGoal::new(r).map_err(PyValueError::new_err)?;
        Ok((Self { inner }, PyGoal))
    }

    #[getter]
    fn rate(&self, py: Python<'_>) -> Py<PyAny> {
        self.inner.rate.to_pyarray(py).into_any().unbind()
    }

    /// Return (q_ref, w_ref) for a spacecraft state and time. state starts with the attitude
    /// quaternion (scalar-first, GCRF to body axes), the body angular velocity (rad/s), the GCRF
    /// position (m) and the GCRF velocity (m/s). epoch_jd is the Julian date (UTC). runtime, when
    /// given, supplies mu, the gravitational parameter in m^3/s^2. q_ref is the scalar-first
    /// reference quaternion from GCRF to body axes and w_ref the reference body rate in body axes
    /// (rad/s); a part that the goal does not set is None.
    #[pyo3(signature = (state, epoch_jd, runtime=None))]
    fn reference(
        &self,
        py: Python<'_>,
        state: &Bound<'_, PyAny>,
        epoch_jd: f64,
        runtime: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
        eval_goal_py(py, &self.inner, state, epoch_jd, runtime)
    }

    #[pyo3(signature = (state, epoch_jd, runtime=None))]
    fn __call__(
        &self,
        py: Python<'_>,
        state: &Bound<'_, PyAny>,
        epoch_jd: f64,
        runtime: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
        eval_goal_py(py, &self.inner, state, epoch_jd, runtime)
    }
}

/// Goal that points a body axis along a fixed inertial direction.
///
/// Create the goal. inertial_vector is the target direction in GCRF and body_axis the body axis to
/// align with it (default +Z); both are normalized. With constrain_roll false (default) the
/// shortest rotation from the current attitude is used and roll is free. With constrain_roll true,
/// inertial_roll and body_roll (default +X in each frame) fix the roll.
#[pyclass(name = "VectorGoal", extends = PyGoal)]
pub struct PyVectorGoal {
    inner: NativeVectorGoal,
}

#[pymethods]
impl PyVectorGoal {
    #[new]
    #[pyo3(signature = (inertial_vector, body_axis=None, *, inertial_roll=None, body_roll=None, constrain_roll=false))]
    fn new(
        py: Python<'_>,
        inertial_vector: &Bound<'_, PyAny>,
        body_axis: Option<&Bound<'_, PyAny>>,
        inertial_roll: Option<&Bound<'_, PyAny>>,
        body_roll: Option<&Bound<'_, PyAny>>,
        constrain_roll: bool,
    ) -> PyResult<(Self, PyGoal)> {
        let iv = extract_vec::<3>(
            py,
            inertial_vector,
            "inertial_vector must be a finite 3-element vector",
        )?;
        let ba = body_axis
            .map(|v| extract_vec::<3>(py, v, "body_axis must be a finite 3-element vector"))
            .transpose()?;
        let ir = inertial_roll
            .map(|v| extract_vec::<3>(py, v, "inertial_roll must be a finite 3-element vector"))
            .transpose()?;
        let br = body_roll
            .map(|v| extract_vec::<3>(py, v, "body_roll must be a finite 3-element vector"))
            .transpose()?;
        let inner =
            NativeVectorGoal::new(iv, ba, ir, br, constrain_roll).map_err(PyValueError::new_err)?;
        Ok((Self { inner }, PyGoal))
    }

    #[getter]
    fn inertial_vector(&self, py: Python<'_>) -> Py<PyAny> {
        self.inner
            .inertial_vector
            .to_pyarray(py)
            .into_any()
            .unbind()
    }

    #[getter]
    fn body_axis(&self, py: Python<'_>) -> Py<PyAny> {
        self.inner.body_axis.to_pyarray(py).into_any().unbind()
    }

    #[getter]
    fn inertial_roll(&self, py: Python<'_>) -> Option<Py<PyAny>> {
        self.inner
            .inertial_roll
            .map(|v| v.to_pyarray(py).into_any().unbind())
    }

    #[getter]
    fn body_roll(&self, py: Python<'_>) -> Option<Py<PyAny>> {
        self.inner
            .body_roll
            .map(|v| v.to_pyarray(py).into_any().unbind())
    }

    #[getter]
    fn constrain_roll(&self) -> bool {
        self.inner.constrain_roll
    }

    /// Return (q_ref, w_ref) for a spacecraft state and time. state starts with the attitude
    /// quaternion (scalar-first, GCRF to body axes), the body angular velocity (rad/s), the GCRF
    /// position (m) and the GCRF velocity (m/s). epoch_jd is the Julian date (UTC). runtime, when
    /// given, supplies mu, the gravitational parameter in m^3/s^2. q_ref is the scalar-first
    /// reference quaternion from GCRF to body axes and w_ref the reference body rate in body axes
    /// (rad/s); a part that the goal does not set is None.
    #[pyo3(signature = (state, epoch_jd, runtime=None))]
    fn reference(
        &self,
        py: Python<'_>,
        state: &Bound<'_, PyAny>,
        epoch_jd: f64,
        runtime: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
        eval_goal_py(py, &self.inner, state, epoch_jd, runtime)
    }

    #[pyo3(signature = (state, epoch_jd, runtime=None))]
    fn __call__(
        &self,
        py: Python<'_>,
        state: &Bound<'_, PyAny>,
        epoch_jd: f64,
        runtime: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
        eval_goal_py(py, &self.inner, state, epoch_jd, runtime)
    }
}

/// Goal that aligns two body vectors with two inertial directions, which fixes the full attitude.
///
/// Create the goal. inertial_vectors (GCRF) and body_vectors (body axes) each have shape (2, 3).
/// Row 0 is the primary pair and row 1 fixes the rotation about it. The two vectors of a set must
/// not be parallel. The reference rate is zero.
#[pyclass(name = "TwoVectorGoal", extends = PyGoal)]
pub struct PyTwoVectorGoal {
    inner: NativeTwoVectorGoal,
}

#[pymethods]
impl PyTwoVectorGoal {
    #[new]
    fn new(
        py: Python<'_>,
        inertial_vectors: &Bound<'_, PyAny>,
        body_vectors: &Bound<'_, PyAny>,
    ) -> PyResult<(Self, PyGoal)> {
        let iv = extract_mat2x3(py, inertial_vectors)?;
        let bv = extract_mat2x3(py, body_vectors)?;
        let inner = NativeTwoVectorGoal::new(iv, bv).map_err(PyValueError::new_err)?;
        Ok((Self { inner }, PyGoal))
    }

    #[getter]
    fn inertial_first(&self, py: Python<'_>) -> Py<PyAny> {
        self.inner.inertial_first.to_pyarray(py).into_any().unbind()
    }

    #[getter]
    fn inertial_second(&self, py: Python<'_>) -> Py<PyAny> {
        self.inner
            .inertial_second
            .to_pyarray(py)
            .into_any()
            .unbind()
    }

    #[getter]
    fn body_first(&self, py: Python<'_>) -> Py<PyAny> {
        self.inner.body_first.to_pyarray(py).into_any().unbind()
    }

    #[getter]
    fn body_second(&self, py: Python<'_>) -> Py<PyAny> {
        self.inner.body_second.to_pyarray(py).into_any().unbind()
    }

    /// Return (q_ref, w_ref) for a spacecraft state and time. state starts with the attitude
    /// quaternion (scalar-first, GCRF to body axes), the body angular velocity (rad/s), the GCRF
    /// position (m) and the GCRF velocity (m/s). epoch_jd is the Julian date (UTC). runtime, when
    /// given, supplies mu, the gravitational parameter in m^3/s^2. q_ref is the scalar-first
    /// reference quaternion from GCRF to body axes and w_ref the reference body rate in body axes
    /// (rad/s); a part that the goal does not set is None.
    #[pyo3(signature = (state, epoch_jd, runtime=None))]
    fn reference(
        &self,
        py: Python<'_>,
        state: &Bound<'_, PyAny>,
        epoch_jd: f64,
        runtime: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
        eval_goal_py(py, &self.inner, state, epoch_jd, runtime)
    }

    #[pyo3(signature = (state, epoch_jd, runtime=None))]
    fn __call__(
        &self,
        py: Python<'_>,
        state: &Bound<'_, PyAny>,
        epoch_jd: f64,
        runtime: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
        eval_goal_py(py, &self.inner, state, epoch_jd, runtime)
    }
}

macro_rules! define_py_simple_orbit_goal {
    ($py_name:ident, $native_name:ident, $py_str_name:literal, $($doc:literal),+) => {
        $(#[doc = $doc])+
        ///
        /// Create the goal. boresight is the body axis to point (default +Z; normalized). With
        /// constrain_roll false (default) the shortest rotation from the current attitude is used
        /// and roll is free. With constrain_roll true the roll is fixed by a second orbit
        /// direction.
        #[pyclass(name = $py_str_name, extends = PyGoal)]
        pub struct $py_name {
            inner: $native_name,
        }

        #[pymethods]
        impl $py_name {
            #[new]
            #[pyo3(signature = (boresight=None, constrain_roll=false))]
            fn new(
                py: Python<'_>,
                boresight: Option<&Bound<'_, PyAny>>,
                constrain_roll: bool,
            ) -> PyResult<(Self, PyGoal)> {
                let b = match boresight {
                    Some(val) => Some(extract_vec::<3>(
                        py,
                        val,
                        "boresight must be a finite 3-element vector",
                    )?),
                    None => None,
                };
                let inner = $native_name::with_options(b, constrain_roll)
                    .map_err(pyo3::exceptions::PyValueError::new_err)?;
                Ok((Self { inner }, PyGoal))
            }

            #[getter]
            fn _boresight(&self, py: Python<'_>) -> Py<PyAny> {
                self.inner.boresight().to_pyarray(py).into_any().unbind()
            }

            #[getter]
            fn constrain_roll(&self) -> bool {
                self.inner.constrain_roll()
            }

            /// Return (q_ref, w_ref) for a spacecraft state and time. state starts with the
            /// attitude quaternion (scalar-first, GCRF to body axes), the body angular velocity
            /// (rad/s), the GCRF position (m) and the GCRF velocity (m/s). epoch_jd is the Julian
            /// date (UTC). runtime, when given, supplies mu, the gravitational parameter in
            /// m^3/s^2. q_ref is the scalar-first reference quaternion from GCRF to body axes and
            /// w_ref the reference body rate in body axes (rad/s); a part that the goal does not
            /// set is None.
            #[pyo3(signature = (state, epoch_jd, runtime=None))]
            fn reference(
                &self,
                py: Python<'_>,
                state: &Bound<'_, PyAny>,
                epoch_jd: f64,
                runtime: Option<&Bound<'_, PyAny>>,
            ) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
                eval_goal_py(py, &self.inner, state, epoch_jd, runtime)
            }

            #[pyo3(signature = (state, epoch_jd, runtime=None))]
            fn __call__(
                &self,
                py: Python<'_>,
                state: &Bound<'_, PyAny>,
                epoch_jd: f64,
                runtime: Option<&Bound<'_, PyAny>>,
            ) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
                eval_goal_py(py, &self.inner, state, epoch_jd, runtime)
            }
        }
    };
}

define_py_simple_orbit_goal!(
    PyNadirGoal,
    NativeNadirGoal,
    "NadirGoal",
    "Goal that points the boresight (default body +Z) toward the central body.",
    "With constrain_roll, body +X follows the along-track direction."
);
define_py_simple_orbit_goal!(
    PyZenithGoal,
    NativeZenithGoal,
    "ZenithGoal",
    "Goal that points the boresight (default body +Z) away from the central body.",
    "With constrain_roll, body +X follows the along-track direction."
);
define_py_simple_orbit_goal!(
    PyAlongTrackGoal,
    NativeAlongTrackGoal,
    "AlongTrackGoal",
    "Goal that points the boresight (default body +Z) along the along-track direction.",
    "With constrain_roll, body +X follows the radial direction."
);
define_py_simple_orbit_goal!(
    PyCrossTrackGoal,
    NativeCrossTrackGoal,
    "CrossTrackGoal",
    "Goal that points the boresight (default body +Z) along the orbit normal (position x",
    "velocity). With constrain_roll, body +X follows the radial direction."
);
define_py_simple_orbit_goal!(
    PyVelocityGoal,
    NativeVelocityGoal,
    "VelocityGoal",
    "Goal that points the boresight (default body +Z) along the GCRF velocity.",
    "With constrain_roll, body +X follows the radial direction."
);

/// Goal that points the boresight (default body +Z) toward the Sun.
///
/// Create the goal. boresight is the body axis to point (default +Z; normalized). With
/// constrain_roll true, body +X follows roll_reference projected normal to the Sun line:
/// along_track (default) or orbit_normal. orbit_normal requires constrain_roll true. With
/// constrain_roll false (default) roll is free.
#[pyclass(name = "SunGoal", extends = PyGoal)]
pub struct PySunGoal {
    inner: NativeSunGoal,
}

#[pymethods]
impl PySunGoal {
    #[new]
    #[pyo3(signature = (boresight=None, constrain_roll=false, *, roll_reference="along_track"))]
    fn new(
        py: Python<'_>,
        boresight: Option<&Bound<'_, PyAny>>,
        constrain_roll: bool,
        roll_reference: &str,
    ) -> PyResult<(Self, PyGoal)> {
        let b = match boresight {
            Some(val) => Some(extract_vec::<3>(
                py,
                val,
                "boresight must be a finite 3-element vector",
            )?),
            None => None,
        };
        let eph = default_ephemeris(py)?;
        let inner = NativeSunGoal::from_ephemeris_with_options(eph, b, constrain_roll)
            .and_then(|goal| goal.with_roll_reference(roll_reference))
            .map_err(pyo3::exceptions::PyValueError::new_err)?;
        Ok((Self { inner }, PyGoal))
    }

    #[getter]
    fn roll_reference(&self) -> &'static str {
        self.inner.roll_reference()
    }

    #[getter]
    fn _boresight(&self, py: Python<'_>) -> Py<PyAny> {
        self.inner.boresight().to_pyarray(py).into_any().unbind()
    }

    #[getter]
    fn constrain_roll(&self) -> bool {
        self.inner.constrain_roll()
    }

    /// Return (q_ref, w_ref) for a spacecraft state and time. state starts with the attitude
    /// quaternion (scalar-first, GCRF to body axes), the body angular velocity (rad/s), the GCRF
    /// position (m) and the GCRF velocity (m/s). epoch_jd is the Julian date (UTC). runtime, when
    /// given, supplies mu, the gravitational parameter in m^3/s^2. q_ref is the scalar-first
    /// reference quaternion from GCRF to body axes and w_ref the reference body rate in body axes
    /// (rad/s); a part that the goal does not set is None.
    #[pyo3(signature = (state, epoch_jd, runtime=None))]
    fn reference(
        &self,
        py: Python<'_>,
        state: &Bound<'_, PyAny>,
        epoch_jd: f64,
        runtime: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
        eval_goal_py(py, &self.inner, state, epoch_jd, runtime)
    }

    #[pyo3(signature = (state, epoch_jd, runtime=None))]
    fn __call__(
        &self,
        py: Python<'_>,
        state: &Bound<'_, PyAny>,
        epoch_jd: f64,
        runtime: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
        eval_goal_py(py, &self.inner, state, epoch_jd, runtime)
    }
}

fn eval_field_goal_py(
    py: Python<'_>,
    goal: &super::bfield_goal_base::MagneticFieldGoal,
    state: &Bound<'_, PyAny>,
    epoch_jd: f64,
    runtime: Option<&Bound<'_, PyAny>>,
) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
    let rt = runtime
        .filter(|r| !r.is_none())
        .ok_or_else(|| PyValueError::new_err(MISSING_FIELD_MODEL))?;
    if !rt.hasattr("magnetic_kind")? {
        return Err(PyValueError::new_err(MISSING_FIELD_MODEL));
    }
    let kind: i32 = rt.getattr("magnetic_kind")?.extract()?;
    let include_static = if rt.hasattr("magnetic_include_static")? {
        rt.getattr("magnetic_include_static")?.extract::<bool>()?
    } else {
        false
    };
    let model = shared_field_model(kind, include_static).map_err(PyValueError::new_err)?;
    let state_vec = extract_state(py, state)?;
    let mu = extract_mu(Some(rt))?;
    let (q_opt, r_opt): GoalReference = goal
        .reference_with(model.as_ref(), &state_vec, epoch_jd, mu)
        .map_err(PyValueError::new_err)?;
    let q_py = match q_opt {
        Some(q) => q.to_pyarray(py).into_any().unbind(),
        None => py.None(),
    };
    let r_py = match r_opt {
        Some(r) => r.to_pyarray(py).into_any().unbind(),
        None => py.None(),
    };
    Ok((q_py, r_py))
}

macro_rules! define_py_magnetic_field_goal {
    ($py_name:ident, $native_name:ident, $py_str_name:literal, $($doc:literal),+) => {
        $(#[doc = $doc])+
        ///
        /// Create the goal. boresight is the body axis to point (default +Z; normalized). With
        /// constrain_roll false (default) the shortest rotation from the current attitude is used
        /// and roll is free. With constrain_roll true, body +X follows the along-track direction
        /// projected normal to the pointing direction.
        #[pyclass(name = $py_str_name, extends = PyGoal)]
        pub struct $py_name {
            inner: $native_name,
        }

        #[pymethods]
        impl $py_name {
            #[new]
            #[pyo3(signature = (boresight=None, constrain_roll=false))]
            fn new(
                py: Python<'_>,
                boresight: Option<&Bound<'_, PyAny>>,
                constrain_roll: bool,
            ) -> PyResult<(Self, PyGoal)> {
                let b = match boresight {
                    Some(val) => Some(extract_vec::<3>(
                        py,
                        val,
                        "boresight must be a finite 3-element vector",
                    )?),
                    None => None,
                };
                let inner = $native_name::with_options(b, constrain_roll)
                    .map_err(pyo3::exceptions::PyValueError::new_err)?;
                Ok((Self { inner }, PyGoal))
            }

            #[getter]
            fn _boresight(&self, py: Python<'_>) -> Py<PyAny> {
                self.inner.boresight().to_pyarray(py).into_any().unbind()
            }

            #[getter]
            fn constrain_roll(&self) -> bool {
                self.inner.constrain_roll()
            }

            /// Reference from the field model named by `runtime.magnetic_kind`
            /// (1 IGRF14, 2 CHAOS8, 3 WMM).
            #[pyo3(signature = (state, epoch_jd, runtime=None))]
            fn reference(
                &self,
                py: Python<'_>,
                state: &Bound<'_, PyAny>,
                epoch_jd: f64,
                runtime: Option<&Bound<'_, PyAny>>,
            ) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
                eval_field_goal_py(py, &self.inner, state, epoch_jd, runtime)
            }

            #[pyo3(signature = (state, epoch_jd, runtime=None))]
            fn __call__(
                &self,
                py: Python<'_>,
                state: &Bound<'_, PyAny>,
                epoch_jd: f64,
                runtime: Option<&Bound<'_, PyAny>>,
            ) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
                eval_field_goal_py(py, &self.inner, state, epoch_jd, runtime)
            }
        }
    };
}

define_py_magnetic_field_goal!(
    PyBFieldGoal,
    NativeBFieldGoal,
    "BFieldGoal",
    "Goal that points the boresight (default body +Z) along the local magnetic field of the",
    "field model."
);
define_py_magnetic_field_goal!(
    PyAntiBFieldGoal,
    NativeAntiBFieldGoal,
    "AntiBFieldGoal",
    "Goal that points the boresight (default body +Z) against the local magnetic field of the",
    "field model."
);
define_py_magnetic_field_goal!(
    PyPerpBFieldGoal,
    NativePerpBFieldGoal,
    "PerpBFieldGoal",
    "Goal that points the boresight (default body +Z) perpendicular to the local magnetic",
    "field and to the velocity (along B x v)."
);

fn constrain_roll_flag(value: &Bound<'_, PyAny>) -> PyResult<bool> {
    if !value.is_instance_of::<PyBool>() {
        return Err(PyTypeError::new_err("constrain_roll must be a bool"));
    }
    value.extract()
}

/// Goal that points the boresight at a fixed point given by WGS84 latitude, longitude and altitude.
///
/// Create the goal. lat and lon are the WGS84 geodetic latitude and longitude in degrees and alt_km
/// is the height above the ellipsoid in kilometres. boresight is the body axis to point (default
/// +Z; normalized). With constrain_roll false (default) roll is free; with true, body +X follows
/// the velocity projected normal to the line of sight.
///
/// Accept the keyword alt, the old name of alt_km (kilometres), with a DeprecationWarning.
#[pyclass(name = "CoordinateGoal", extends = PyGoal, subclass)]
pub struct PyCoordinateGoal {
    inner: NativeCoordinateGoal,
}

#[pymethods]
impl PyCoordinateGoal {
    #[new]
    #[pyo3(signature = (lat, lon, alt_km=0.0, boresight=None, constrain_roll=NativeCoordinateGoal::DEFAULT_CONSTRAIN_ROLL, *, alt=None))]
    fn new(
        py: Python<'_>,
        lat: f64,
        lon: f64,
        alt_km: f64,
        boresight: Option<&Bound<'_, PyAny>>,
        #[pyo3(from_py_with = constrain_roll_flag)] constrain_roll: bool,
        alt: Option<f64>,
    ) -> PyResult<(Self, PyGoal)> {
        let alt_km = altitude_km(py, alt_km, alt)?;
        let b = match boresight {
            Some(val) => Some(extract_vec::<3>(
                py,
                val,
                "boresight must be a finite 3-element vector",
            )?),
            None => None,
        };
        let inner = NativeCoordinateGoal::new(lat, lon, Some(alt_km))
            .and_then(|g| g.with_boresight(b))
            .map_err(PyValueError::new_err)?
            .with_constrain_roll(constrain_roll);
        Ok((Self { inner }, PyGoal))
    }

    #[getter]
    fn _boresight(&self, py: Python<'_>) -> Py<PyAny> {
        self.inner.boresight().to_pyarray(py).into_any().unbind()
    }

    #[getter]
    fn constrain_roll(&self) -> bool {
        self.inner.constrain_roll()
    }

    #[getter]
    fn lat_deg(&self) -> f64 {
        self.inner.lat_deg
    }

    #[getter]
    fn lon_deg(&self) -> f64 {
        self.inner.lon_deg
    }

    #[getter]
    fn alt_km(&self) -> f64 {
        self.inner.alt_km
    }

    #[getter]
    fn target_ecef_m(&self, py: Python<'_>) -> Py<PyAny> {
        self.inner.target_ecef_m.to_pyarray(py).into_any().unbind()
    }

    /// Return (q_ref, w_ref) for a spacecraft state and time. state starts with the attitude
    /// quaternion (scalar-first, GCRF to body axes), the body angular velocity (rad/s), the GCRF
    /// position (m) and the GCRF velocity (m/s). epoch_jd is the Julian date (UTC). runtime, when
    /// given, supplies mu, the gravitational parameter in m^3/s^2. q_ref is the scalar-first
    /// reference quaternion from GCRF to body axes and w_ref the reference body rate in body axes
    /// (rad/s); a part that the goal does not set is None.
    #[pyo3(signature = (state, epoch_jd, runtime=None))]
    fn reference(
        &self,
        py: Python<'_>,
        state: &Bound<'_, PyAny>,
        epoch_jd: f64,
        runtime: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
        eval_goal_py(py, &self.inner, state, epoch_jd, runtime)
    }

    #[pyo3(signature = (state, epoch_jd, runtime=None))]
    fn __call__(
        &self,
        py: Python<'_>,
        state: &Bound<'_, PyAny>,
        epoch_jd: f64,
        runtime: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
        eval_goal_py(py, &self.inner, state, epoch_jd, runtime)
    }
}

/// Goal that tracks a ground point with forward-motion compensation: the footprint follows the
/// ground track at 1 / fmc_level of the ground speed and crosses the target at closest approach.
///
/// Create the goal. lat and lon are the WGS84 geodetic latitude and longitude in degrees and alt_km
/// is the height above the ellipsoid in kilometres. fmc_level is the slow-down factor (at least 1)
/// and max_off_nadir_deg the off-nadir limit in degrees (above 0 and below 90); outside the pass
/// window the reference is nadir pointing. With constrain_roll true (default), body +X follows the
/// velocity projected normal to the line of sight.
///
/// Accept the keyword alt, the old name of alt_km (kilometres), with a DeprecationWarning.
#[pyclass(name = "CoordinateFMCGoal", extends = PyGoal)]
pub struct PyCoordinateFMCGoal {
    inner: NativeCoordinateFMCGoal,
}

fn fmc_number(value: &Bound<'_, PyAny>) -> PyResult<f64> {
    let bool_type = value.py().import("numpy")?.getattr("bool_")?;
    if value.is_instance_of::<PyBool>() || value.is_instance(&bool_type)? {
        return Err(PyValueError::new_err("FMC parameters cannot be booleans"));
    }
    value.extract::<f64>()
}

#[pymethods]
impl PyCoordinateFMCGoal {
    #[new]
    #[pyo3(signature = (lat, lon, alt_km=0.0, fmc_level=1.0, max_off_nadir_deg=45.0, constrain_roll=NativeCoordinateFMCGoal::DEFAULT_CONSTRAIN_ROLL, *, alt=None))]
    fn new(
        py: Python<'_>,
        lat: f64,
        lon: f64,
        alt_km: f64,
        #[pyo3(from_py_with = fmc_number)] fmc_level: f64,
        #[pyo3(from_py_with = fmc_number)] max_off_nadir_deg: f64,
        #[pyo3(from_py_with = constrain_roll_flag)] constrain_roll: bool,
        alt: Option<f64>,
    ) -> PyResult<(Self, PyGoal)> {
        let alt_km = altitude_km(py, alt_km, alt)?;
        let inner = NativeCoordinateFMCGoal::new(
            lat,
            lon,
            Some(alt_km),
            Some(fmc_level),
            Some(max_off_nadir_deg),
        )
        .map_err(PyValueError::new_err)?
        .with_constrain_roll(constrain_roll);
        Ok((Self { inner }, PyGoal))
    }

    #[getter]
    fn lat_deg(&self) -> f64 {
        self.inner.coordinate.lat_deg
    }

    #[getter]
    fn lon_deg(&self) -> f64 {
        self.inner.coordinate.lon_deg
    }

    #[getter]
    fn alt_km(&self) -> f64 {
        self.inner.coordinate.alt_km
    }

    #[getter]
    fn target_ecef_m(&self, py: Python<'_>) -> Py<PyAny> {
        self.inner
            .coordinate
            .target_ecef_m
            .to_pyarray(py)
            .into_any()
            .unbind()
    }

    #[getter]
    fn fmc_level(&self) -> f64 {
        self.inner.fmc_level
    }

    #[getter]
    fn max_off_nadir_deg(&self) -> f64 {
        self.inner.max_off_nadir_deg
    }

    #[getter]
    fn constrain_roll(&self) -> bool {
        self.inner.constrain_roll()
    }

    /// Return (q_ref, w_ref) for a spacecraft state and time. state starts with the attitude
    /// quaternion (scalar-first, GCRF to body axes), the body angular velocity (rad/s), the GCRF
    /// position (m) and the GCRF velocity (m/s). epoch_jd is the Julian date (UTC). runtime, when
    /// given, supplies mu, the gravitational parameter in m^3/s^2. q_ref is the scalar-first
    /// reference quaternion from GCRF to body axes and w_ref the reference body rate in body axes
    /// (rad/s); a part that the goal does not set is None.
    #[pyo3(signature = (state, epoch_jd, runtime=None))]
    fn reference(
        &self,
        py: Python<'_>,
        state: &Bound<'_, PyAny>,
        epoch_jd: f64,
        runtime: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
        eval_goal_py(py, &self.inner, state, epoch_jd, runtime)
    }

    #[pyo3(signature = (state, epoch_jd, runtime=None))]
    fn __call__(
        &self,
        py: Python<'_>,
        state: &Bound<'_, PyAny>,
        epoch_jd: f64,
        runtime: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
        eval_goal_py(py, &self.inner, state, epoch_jd, runtime)
    }
}

pub fn register(module: &Bound<'_, pyo3::types::PyModule>) -> PyResult<()> {
    module.add_class::<PyGoal>()?;
    module.add_class::<PyNoGoal>()?;
    module.add_class::<PyQuaternionGoal>()?;
    module.add_class::<PyAngularRateGoal>()?;
    module.add_class::<PyVectorGoal>()?;
    module.add_class::<PyTwoVectorGoal>()?;
    module.add_class::<PyNadirGoal>()?;
    module.add_class::<PyZenithGoal>()?;
    module.add_class::<PyAlongTrackGoal>()?;
    module.add_class::<PyCrossTrackGoal>()?;
    module.add_class::<PyVelocityGoal>()?;
    module.add_class::<PySunGoal>()?;
    module.add_class::<PyBFieldGoal>()?;
    module.add_class::<PyAntiBFieldGoal>()?;
    module.add_class::<PyPerpBFieldGoal>()?;
    module.add_class::<PyCoordinateGoal>()?;
    module.add_class::<PyCoordinateFMCGoal>()?;
    Ok(())
}
