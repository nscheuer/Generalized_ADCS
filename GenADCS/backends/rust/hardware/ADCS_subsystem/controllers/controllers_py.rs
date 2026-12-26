use std::sync::Arc;

use nalgebra::DMatrix;
use numpy::{
    PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods, ToPyArray,
};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::IntoPyObjectExt;

use super::allocator::{
    allocate_l2 as native_allocate_l2, allocate_linfinity as native_allocate_linfinity,
    allocate_lp as native_allocate_lp, allocate_qp as native_allocate_qp, check_combined_sizes,
    check_l2_sizes, check_linfinity_sizes, Allocator as NativeAllocatorTrait,
    L2Allocator as NativeL2Allocator, LInfinityAllocator as NativeLInfinityAllocator,
    LPAllocator as NativeLPAllocator, QPAllocator as NativeQPAllocator, ALLOC_L2, ALLOC_LINFINITY,
    ALLOC_LP, ALLOC_QP,
};
use super::attitude_controller::AttitudeController as NativeAttitudeController;
use super::bcross::BCross as NativeBCross;
use super::bdot::BDot as NativeBDot;
use super::controller::{
    Controller as NativeControllerTrait, NoController as NativeNoController, CTRL_ATTITUDE,
    CTRL_BCROSS, CTRL_BDOT, CTRL_LOVERA, CTRL_MAGSPIN, CTRL_NONE, CTRL_WISNIEWSKI,
    CTRL_WISNIEWSKI_PD,
};
use super::desaturation::{
    hogan_schaub_u0 as native_hogan_schaub_u0, DesatTarget as NativeDesatTarget,
    Desaturation as NativeDesaturationTrait, HoganSchaubManagement as NativeHoganSchaubManagement,
    NoDesaturation as NativeNoDesaturation, DESAT_HOGAN_SCHAUB, DESAT_NONE,
};
use super::feedback::{
    mrp_feedback_linearized_step as native_mrp_feedback_linearized_step,
    quaternion_pd_step as native_quaternion_pd_step, Feedback as NativeFeedbackTrait, GainInput,
    MRPFeedbackLinearized as NativeMRPFeedbackLinearized, Mat3, QuaternionPD as NativeQuaternionPD,
    FB_MRP_FEEDBACK_LINEARIZED, FB_QUATERNION_PD,
};
use super::feedforward::{
    passthrough_step as native_passthrough_step, Feedforward as NativeFeedforwardTrait,
    Passthrough as NativePassthrough, FF_PASSTHROUGH,
};
use super::lovera::Lovera as NativeLovera;
use super::magspin::MagSpin as NativeMagSpin;
use super::wisniewski::Wisniewski as NativeWisniewski;
use super::wisniewski_pd::WisniewskiPD as NativeWisniewskiPD;
use pyo3::types::{PyDict, PyIterator};

fn extract_gain_input(py: Python<'_>, value: &Bound<'_, PyAny>, name: &str) -> PyResult<GainInput> {
    let arr = py
        .import("numpy")?
        .call_method1("asarray", (value, "float64"))?;
    let ndim: usize = arr.getattr("ndim")?.extract()?;
    if ndim == 0 {
        let s: f64 = arr.call_method0("item")?.extract()?;
        return Ok(GainInput::Scalar(s));
    }
    if ndim == 1 {
        let ro = arr.extract::<PyReadonlyArray1<f64>>()?;
        let sl = ro.as_array();
        if sl.len() == 3 {
            return Ok(GainInput::Vector([sl[0], sl[1], sl[2]]));
        }
    }
    if ndim == 2 {
        let ro = arr.extract::<PyReadonlyArray2<f64>>()?;
        let sh = ro.shape();
        if sh[0] == 3 && sh[1] == 3 {
            let v = ro.as_array();
            return Ok(GainInput::Matrix([
                [v[(0, 0)], v[(0, 1)], v[(0, 2)]],
                [v[(1, 0)], v[(1, 1)], v[(1, 2)]],
                [v[(2, 0)], v[(2, 1)], v[(2, 2)]],
            ]));
        }
    }
    Err(PyValueError::new_err(format!(
        "{name} must be a scalar, 3-vector, or 3x3 matrix"
    )))
}

fn mat3_to_py<'py>(py: Python<'py>, m: &Mat3) -> Bound<'py, PyArray2<f64>> {
    PyArray2::from_vec2(py, &[m[0].to_vec(), m[1].to_vec(), m[2].to_vec()])
        .expect("3x3 matrix conversion")
}

fn extract_vec3(py: Python<'_>, val: &Bound<'_, PyAny>) -> PyResult<[f64; 3]> {
    let arr = py
        .import("numpy")?
        .call_method1("asarray", (val, "float64"))?;
    let ro = arr.extract::<PyReadonlyArray1<f64>>()?;
    let sl = ro.as_slice()?;
    if sl.len() != 3 {
        return Err(PyValueError::new_err("expected 3-element vector"));
    }
    Ok([sl[0], sl[1], sl[2]])
}

fn extract_vec4(py: Python<'_>, val: &Bound<'_, PyAny>) -> PyResult<[f64; 4]> {
    let arr = py
        .import("numpy")?
        .call_method1("asarray", (val, "float64"))?;
    let ro = arr.extract::<PyReadonlyArray1<f64>>()?;
    let sl = ro.as_slice()?;
    if sl.len() != 4 {
        return Err(PyValueError::new_err("expected 4-element vector"));
    }
    Ok([sl[0], sl[1], sl[2], sl[3]])
}

fn extract_mat3(py: Python<'_>, val: &Bound<'_, PyAny>) -> PyResult<Mat3> {
    let arr = py
        .import("numpy")?
        .call_method1("asarray", (val, "float64"))?;
    let ro = arr.extract::<PyReadonlyArray2<f64>>()?;
    let sh = ro.shape();
    if sh[0] != 3 || sh[1] != 3 {
        return Err(PyValueError::new_err("expected 3x3 matrix"));
    }
    let v = ro.as_array();
    Ok([
        [v[(0, 0)], v[(0, 1)], v[(0, 2)]],
        [v[(1, 0)], v[(1, 1)], v[(1, 2)]],
        [v[(2, 0)], v[(2, 1)], v[(2, 2)]],
    ])
}

fn extract_dmatrix(py: Python<'_>, val: &Bound<'_, PyAny>) -> PyResult<DMatrix<f64>> {
    let arr = py
        .import("numpy")?
        .call_method1("asarray", (val, "float64"))?;
    let ro = arr.extract::<PyReadonlyArray2<f64>>()?;
    let sh = ro.shape();
    let v = ro.as_array();
    Ok(DMatrix::from_fn(sh[0], sh[1], |r, c| v[(r, c)]))
}

fn extract_sensor_names(sensors: &Bound<'_, PyAny>) -> PyResult<Vec<String>> {
    let mut names = Vec::new();
    for item in PyIterator::from_object(sensors)? {
        let obj = item?;
        let name: String = obj.get_type().getattr("__name__")?.extract()?;
        names.push(name);
    }
    Ok(names)
}

/// Base class of the feedforward stage of AttitudeController.
#[pyclass(name = "Feedforward", subclass)]
pub struct PyFeedforward;

/// Feedforward stage that passes the goal attitude and rate on as the desired trajectory, with no
/// slew shaping and no feedforward torque.
///
/// Create the stage. It takes no arguments.
#[pyclass(name = "Passthrough", extends = PyFeedforward)]
#[derive(Clone)]
pub struct PyPassthrough;

#[pymethods]
impl PyPassthrough {
    #[new]
    fn new() -> (Self, PyFeedforward) {
        (Self, PyFeedforward)
    }

    #[getter]
    fn kind(&self) -> i32 {
        FF_PASSTHROUGH
    }

    /// Return the fixed-width float64 parameter vector of this stage for the compiled control loop.
    fn to_params<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        NativePassthrough.to_params().to_pyarray(py)
    }
}

/// Base class of the feedback law of AttitudeController.
#[pyclass(name = "Feedback", subclass)]
pub struct PyFeedback;

/// Feedback-linearized attitude tracking law on the modified Rodrigues parameter error e, with
/// closed-loop error dynamics e_ddot + kd e_dot + kp e = 0.
///
/// Create the law from the gains kp (1/s^2) and kd (1/s). Each is a finite scalar, a 3-vector
/// (placed on the diagonal) or a 3 x 3 matrix that is used as given.
#[pyclass(name = "MRPFeedbackLinearized", extends = PyFeedback)]
#[derive(Clone)]
pub struct PyMRPFeedbackLinearized {
    inner: NativeMRPFeedbackLinearized,
}

#[pymethods]
impl PyMRPFeedbackLinearized {
    #[new]
    fn new(
        py: Python<'_>,
        kp: &Bound<'_, PyAny>,
        kd: &Bound<'_, PyAny>,
    ) -> PyResult<(Self, PyFeedback)> {
        let kp_in = extract_gain_input(py, kp, "kp")?;
        let kd_in = extract_gain_input(py, kd, "kd")?;
        let inner =
            NativeMRPFeedbackLinearized::new(kp_in, kd_in).map_err(PyValueError::new_err)?;
        Ok((Self { inner }, PyFeedback))
    }

    #[getter]
    fn kind(&self) -> i32 {
        FB_MRP_FEEDBACK_LINEARIZED
    }

    #[getter]
    fn kp<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        mat3_to_py(py, &self.inner.kp)
    }

    #[getter]
    fn kd<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        mat3_to_py(py, &self.inner.kd)
    }

    /// Return the gains (kp, kd) as two 3 x 3 matrices.
    fn to_matrices<'py>(
        &self,
        py: Python<'py>,
    ) -> (Bound<'py, PyArray2<f64>>, Bound<'py, PyArray2<f64>>) {
        (
            mat3_to_py(py, &self.inner.kp),
            mat3_to_py(py, &self.inner.kd),
        )
    }
}

/// Quaternion PD feedback law with gyroscopic compensation: tau = -kp q_e - kd omega_e + omega x H,
/// with q_e the vector part of the error quaternion and omega_e the body rate error.
///
/// Create the law from the gains kp (N m) and kd (N m per rad/s). Each is a finite scalar, a
/// 3-vector (placed on the diagonal) or a 3 x 3 matrix that is used as given.
#[pyclass(name = "QuaternionPD", extends = PyFeedback)]
#[derive(Clone)]
pub struct PyQuaternionPD {
    inner: NativeQuaternionPD,
}

#[pymethods]
impl PyQuaternionPD {
    #[new]
    fn new(
        py: Python<'_>,
        kp: &Bound<'_, PyAny>,
        kd: &Bound<'_, PyAny>,
    ) -> PyResult<(Self, PyFeedback)> {
        let kp_in = extract_gain_input(py, kp, "kp")?;
        let kd_in = extract_gain_input(py, kd, "kd")?;
        let inner = NativeQuaternionPD::new(kp_in, kd_in).map_err(PyValueError::new_err)?;
        Ok((Self { inner }, PyFeedback))
    }

    #[getter]
    fn kind(&self) -> i32 {
        FB_QUATERNION_PD
    }

    #[getter]
    fn kp<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        mat3_to_py(py, &self.inner.kp)
    }

    #[getter]
    fn kd<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        mat3_to_py(py, &self.inner.kd)
    }

    /// Return the gains (kp, kd) as two 3 x 3 matrices.
    fn to_matrices<'py>(
        &self,
        py: Python<'py>,
    ) -> (Bound<'py, PyArray2<f64>>, Bound<'py, PyArray2<f64>>) {
        (
            mat3_to_py(py, &self.inner.kp),
            mat3_to_py(py, &self.inner.kd),
        )
    }
}

/// Base class of the reaction-wheel momentum management stage of AttitudeController.
#[pyclass(name = "Desaturation", subclass)]
pub struct PyDesaturation;

/// Momentum management stage that does nothing: the null-space wheel command is zero.
///
/// Create the stage. It takes no arguments.
#[pyclass(name = "NoDesaturation", extends = PyDesaturation)]
#[derive(Clone)]
pub struct PyNoDesaturation;

#[pymethods]
impl PyNoDesaturation {
    #[new]
    fn new() -> (Self, PyDesaturation) {
        (Self, PyDesaturation)
    }

    #[getter]
    fn kind(&self) -> i32 {
        DESAT_NONE
    }

    /// Return (gain, target_momentum, mtq_gain) as a float64 vector. The target entry is NaN when
    /// there is one target per wheel.
    fn to_params<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        NativeNoDesaturation.to_params().to_pyarray(py)
    }

    /// Return the wheel momentum target in N m s for each of n_wheels wheels. A scalar target is
    /// repeated for every wheel, and a per-wheel target of another length raises ValueError.
    /// Without momentum management the targets are zero.
    fn target_vector<'py>(
        &self,
        py: Python<'py>,
        n_wheels: usize,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        Ok(NativeNoDesaturation
            .target_vector(n_wheels)
            .map_err(PyValueError::new_err)?
            .to_pyarray(py))
    }
}

/// Continuous reaction-wheel momentum management in the null space of the wheel axes (Hogan and
/// Schaub), with optional momentum dumping through the magnetorquers.
///
/// Create the stage with the null-space wheel command u_0 = gain (h - target_momentum), where h is
/// the wheel momentum. gain is finite and positive. target_momentum is the wheel momentum target in
/// N m s: one scalar for every wheel (default 0) or one entry per wheel. mtq_gain (default 0, which
/// turns dumping off) scales the dipole mtq_gain (H_err x B) / B^2 that dumps the net wheel
/// momentum error H_err, with B the measured body field.
#[pyclass(name = "HoganSchaubManagement", extends = PyDesaturation)]
#[derive(Clone)]
pub struct PyHoganSchaubManagement {
    inner: NativeHoganSchaubManagement,
}

#[pymethods]
impl PyHoganSchaubManagement {
    #[new]
    #[pyo3(signature = (gain, target_momentum=None, mtq_gain=0.0))]
    fn new(
        py: Python<'_>,
        gain: f64,
        target_momentum: Option<&Bound<'_, PyAny>>,
        mtq_gain: f64,
    ) -> PyResult<(Self, PyDesaturation)> {
        let inner = match target_momentum {
            None => NativeHoganSchaubManagement::new(gain, 0.0, mtq_gain),
            Some(obj) => match parse_desat_target(py, obj)? {
                NativeDesatTarget::Scalar(t) => NativeHoganSchaubManagement::new(gain, t, mtq_gain),
                NativeDesatTarget::PerWheel(v) => {
                    NativeHoganSchaubManagement::new_per_wheel(gain, v, mtq_gain)
                }
            },
        }
        .map_err(PyValueError::new_err)?;
        Ok((Self { inner }, PyDesaturation))
    }

    #[getter]
    fn kind(&self) -> i32 {
        DESAT_HOGAN_SCHAUB
    }

    #[getter]
    fn gain(&self) -> f64 {
        self.inner.gain
    }

    #[getter]
    fn target_momentum(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        match &self.inner.target {
            NativeDesatTarget::Scalar(t) => t.into_py_any(py),
            NativeDesatTarget::PerWheel(v) => Ok(v.to_pyarray(py).into_any().unbind()),
        }
    }

    #[getter]
    fn per_wheel(&self) -> bool {
        matches!(self.inner.target, NativeDesatTarget::PerWheel(_))
    }

    #[getter]
    fn mtq_gain(&self) -> f64 {
        self.inner.mtq_gain
    }

    /// Return (gain, target_momentum, mtq_gain) as a float64 vector. The target entry is NaN when
    /// there is one target per wheel.
    fn to_params<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.to_params().to_pyarray(py)
    }

    /// Return the wheel momentum target in N m s for each of n_wheels wheels. A scalar target is
    /// repeated for every wheel, and a per-wheel target of another length raises ValueError.
    /// Without momentum management the targets are zero.
    fn target_vector<'py>(
        &self,
        py: Python<'py>,
        n_wheels: usize,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        Ok(self
            .inner
            .target_vector(n_wheels)
            .map_err(PyValueError::new_err)?
            .to_pyarray(py))
    }
}

/// Read a scalar or 1-D per-wheel `target_momentum` from Python.
pub(crate) fn parse_desat_target(
    py: Python<'_>,
    obj: &Bound<'_, PyAny>,
) -> PyResult<NativeDesatTarget> {
    let arr = py
        .import("numpy")?
        .call_method1("asarray", (obj, "float64"))?;
    let ndim: usize = arr.getattr("ndim")?.extract()?;
    match ndim {
        0 => Ok(NativeDesatTarget::Scalar(
            arr.call_method0("item")?.extract()?,
        )),
        1 => Ok(NativeDesatTarget::PerWheel(
            arr.extract::<PyReadonlyArray1<f64>>()?.as_slice()?.to_vec(),
        )),
        _ => Err(PyValueError::new_err(
            "target_momentum must be a scalar or a 1-D per-wheel sequence",
        )),
    }
}

/// Base class of the torque allocation stage of AttitudeController.
#[pyclass(name = "Allocator", subclass)]
pub struct PyAllocator;

/// Reaction-wheel torque allocator with the smallest 2-norm of the wheel torques (Moore-Penrose
/// pseudoinverse).
///
/// Create the stage. It takes no arguments.
#[pyclass(name = "L2Allocator", extends = PyAllocator)]
#[derive(Clone)]
pub struct PyL2Allocator;

#[pymethods]
impl PyL2Allocator {
    #[new]
    fn new() -> (Self, PyAllocator) {
        (Self, PyAllocator)
    }

    #[getter]
    fn kind(&self) -> i32 {
        ALLOC_L2
    }
}

/// Reaction-wheel torque allocator that minimizes the largest wheel torque (smallest infinity
/// norm).
///
/// Create the stage. It takes no arguments.
#[pyclass(name = "LInfinityAllocator", extends = PyAllocator)]
#[derive(Clone)]
pub struct PyLInfinityAllocator;

#[pymethods]
impl PyLInfinityAllocator {
    #[new]
    fn new() -> (Self, PyAllocator) {
        (Self, PyAllocator)
    }

    #[getter]
    fn kind(&self) -> i32 {
        ALLOC_LINFINITY
    }
}

/// Combined reaction-wheel and magnetorquer torque allocator that solves a linear program.
///
/// Create the stage. It takes no arguments.
#[pyclass(name = "LPAllocator", extends = PyAllocator)]
#[derive(Clone)]
pub struct PyLPAllocator;

#[pymethods]
impl PyLPAllocator {
    #[new]
    fn new() -> (Self, PyAllocator) {
        (Self, PyAllocator)
    }

    #[getter]
    fn kind(&self) -> i32 {
        ALLOC_LP
    }
}

/// Combined reaction-wheel and magnetorquer torque allocator that solves a box-constrained
/// quadratic program.
///
/// Create the stage. It takes no arguments.
#[pyclass(name = "QPAllocator", extends = PyAllocator)]
#[derive(Clone)]
pub struct PyQPAllocator;

#[pymethods]
impl PyQPAllocator {
    #[new]
    fn new() -> (Self, PyAllocator) {
        (Self, PyAllocator)
    }

    #[getter]
    fn kind(&self) -> i32 {
        ALLOC_QP
    }
}

/// Base class of the ADCS control laws.
#[pyclass(name = "Controller", subclass)]
pub struct PyController;

/// Controller that commands no actuator.
///
/// Create the controller. It takes no arguments.
#[pyclass(name = "NoController", extends = PyController)]
#[derive(Clone)]
pub struct PyNoController;

#[pymethods]
impl PyNoController {
    #[new]
    pub(crate) fn new() -> (Self, PyController) {
        (Self, PyController)
    }

    #[getter]
    fn kind(&self) -> i32 {
        CTRL_NONE
    }

    /// Accept any sequence of onboard sensors: this controller requires no particular sensor.
    fn validate_sensors(&self, sensors: &Bound<'_, PyAny>) -> PyResult<()> {
        let _ = sensors;
        Ok(())
    }

    /// Return the fixed-width float64 parameter vector that the compiled control loop reads for
    /// this controller.
    fn to_params<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        NativeNoController.to_params().to_pyarray(py)
    }
}

/// B-dot detumbling law for magnetorquers: dipole m = -gain dB/dt, with B the magnetometer reading
/// in body axes (tesla). It requires a Magnetometer.
///
/// Create the law. gain is finite and positive, in A m^2 s/tesla.
#[pyclass(name = "BDot", extends = PyController)]
#[derive(Clone)]
pub struct PyBDot {
    inner: NativeBDot,
}

#[pymethods]
impl PyBDot {
    #[new]
    fn new(gain: f64) -> PyResult<(Self, PyController)> {
        let inner = NativeBDot::new(gain).map_err(PyValueError::new_err)?;
        Ok((Self { inner }, PyController))
    }

    #[getter]
    fn kind(&self) -> i32 {
        CTRL_BDOT
    }

    #[getter]
    fn gain(&self) -> f64 {
        self.inner.gain
    }

    /// Raise ValueError unless sensors, the sequence of onboard sensor objects, holds a
    /// Magnetometer. Sensors are matched by class name.
    fn validate_sensors(&self, sensors: &Bound<'_, PyAny>) -> PyResult<()> {
        let names = extract_sensor_names(sensors)?;
        let refs: Vec<&str> = names.iter().map(String::as_str).collect();
        self.inner
            .validate_sensors(&refs)
            .map_err(PyValueError::new_err)
    }

    /// Return the fixed-width float64 parameter vector that the compiled control loop reads for
    /// this controller.
    fn to_params<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.to_params().to_pyarray(py)
    }
}

/// B-cross rate-damping law for magnetorquers: dipole m = gain (omega x B) / B^2, with omega the
/// gyroscope reading (rad/s) and B the magnetometer reading (tesla), both in body axes. It requires
/// a Magnetometer and a Gyroscope.
///
/// Create the law. gain is finite and positive.
#[pyclass(name = "BCross", extends = PyController)]
#[derive(Clone)]
pub struct PyBCross {
    inner: NativeBCross,
}

#[pymethods]
impl PyBCross {
    #[new]
    fn new(gain: f64) -> PyResult<(Self, PyController)> {
        let inner = NativeBCross::new(gain).map_err(PyValueError::new_err)?;
        Ok((Self { inner }, PyController))
    }

    #[getter]
    fn kind(&self) -> i32 {
        CTRL_BCROSS
    }

    #[getter]
    fn gain(&self) -> f64 {
        self.inner.gain
    }

    /// Raise ValueError unless sensors, the sequence of onboard sensor objects, holds a
    /// Magnetometer and a Gyroscope. Sensors are matched by class name.
    fn validate_sensors(&self, sensors: &Bound<'_, PyAny>) -> PyResult<()> {
        let names = extract_sensor_names(sensors)?;
        let refs: Vec<&str> = names.iter().map(String::as_str).collect();
        self.inner
            .validate_sensors(&refs)
            .map_err(PyValueError::new_err)
    }

    /// Return the fixed-width float64 parameter vector that the compiled control loop reads for
    /// this controller.
    fn to_params<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.to_params().to_pyarray(py)
    }
}

/// Lovera-Astolfi attitude controller for magnetorquers only: dipole m = (B x tau) / B^2 with the
/// torque request tau = -(epsilon^2 kp e_q + epsilon kd w_e), where e_q is the quaternion vector
/// error, w_e the body rate error and B the measured body field. It requires a Magnetometer.
///
/// Create the law from the gains kp (N m) and kd (N m per rad/s), each a finite scalar, a 3-vector
/// (placed on the diagonal) or a 3 x 3 matrix. epsilon is the finite, positive time-scale factor
/// (default 1). gyro_compensation (default false) adds the gyroscopic torque from the controller
/// inertia and the wheel momenta to tau before the magnetic projection.
#[pyclass(name = "Lovera", extends = PyController)]
#[derive(Clone)]
pub struct PyLovera {
    inner: NativeLovera,
}

#[pymethods]
impl PyLovera {
    #[new]
    #[pyo3(signature = (kp, kd, epsilon=1.0, gyro_compensation=false))]
    fn new(
        py: Python<'_>,
        kp: &Bound<'_, PyAny>,
        kd: &Bound<'_, PyAny>,
        epsilon: f64,
        gyro_compensation: bool,
    ) -> PyResult<(Self, PyController)> {
        let kp_in = extract_gain_input(py, kp, "kp")?;
        let kd_in = extract_gain_input(py, kd, "kd")?;
        let mut inner = NativeLovera::new(kp_in, kd_in, epsilon).map_err(PyValueError::new_err)?;
        inner.gyro_compensation = gyro_compensation;
        Ok((Self { inner }, PyController))
    }

    #[getter]
    fn gyro_compensation(&self) -> bool {
        self.inner.gyro_compensation
    }

    #[getter]
    fn kind(&self) -> i32 {
        CTRL_LOVERA
    }

    #[getter]
    fn kp<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        mat3_to_py(py, &self.inner.kp)
    }

    #[getter]
    fn kd<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        mat3_to_py(py, &self.inner.kd)
    }

    #[getter]
    fn epsilon(&self) -> f64 {
        self.inner.epsilon
    }

    /// Raise ValueError unless sensors, the sequence of onboard sensor objects, holds a
    /// Magnetometer. Sensors are matched by class name.
    fn validate_sensors(&self, sensors: &Bound<'_, PyAny>) -> PyResult<()> {
        let names = extract_sensor_names(sensors)?;
        let refs: Vec<&str> = names.iter().map(String::as_str).collect();
        self.inner
            .validate_sensors(&refs)
            .map_err(PyValueError::new_err)
    }

    /// Return the fixed-width float64 parameter vector that the compiled control loop reads for
    /// this controller.
    fn to_params<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.to_params().to_pyarray(py)
    }
}

/// Wisniewski sliding-mode attitude controller for magnetorquers only. With the sliding surface s =
/// J w_e + lambda_q e_q, the torque request is tau = J (w x w_e) - lambda_q de_q/dt - lambda_s s
/// and the dipole is m = (B x tau) / B^2. J is the controller inertia, e_q the quaternion vector
/// error, w_e the body rate error and B the measured body field. It requires a Magnetometer.
///
/// Create the law from the sliding-surface gain lambda_s (1/s) and the attitude gain lambda_q (N m
/// s), each a finite scalar, a 3-vector (placed on the diagonal) or a 3 x 3 matrix.
/// gyro_compensation (default false) adds the gyroscopic torque from the controller inertia and the
/// wheel momenta to tau before the magnetic projection.
///
/// Reject any other call with a TypeError that names the gains lambda_s and lambda_q. The gains kp
/// and kd belong to WisniewskiPD.
#[pyclass(name = "Wisniewski", extends = PyController)]
#[derive(Clone)]
pub struct PyWisniewski {
    inner: NativeWisniewski,
}

#[pymethods]
impl PyWisniewski {
    #[new]
    #[pyo3(signature = (lambda_s=None, lambda_q=None, gyro_compensation=false, **unexpected))]
    fn new(
        py: Python<'_>,
        lambda_s: Option<&Bound<'_, PyAny>>,
        lambda_q: Option<&Bound<'_, PyAny>>,
        gyro_compensation: bool,
        unexpected: Option<Bound<'_, PyDict>>,
    ) -> PyResult<(Self, PyController)> {
        if let Some(extra) = unexpected {
            if extra.contains("kp")? || extra.contains("kd")? {
                return Err(PyTypeError::new_err(
                    "Wisniewski is the sliding-mode law of GenADCS 0.2.2 and takes lambda_s \
                     (sliding-surface gain) and lambda_q (attitude gain), not kp and kd. \
                     The constant-gain PD law with kp and kd is now WisniewskiPD.",
                ));
            }
            if !extra.is_empty() {
                return Err(PyTypeError::new_err(format!(
                    "Wisniewski got unexpected keyword arguments {:?}",
                    extra
                        .keys()
                        .iter()
                        .map(|k| k.to_string())
                        .collect::<Vec<_>>()
                )));
            }
        }
        let (Some(lambda_s), Some(lambda_q)) = (lambda_s, lambda_q) else {
            return Err(PyTypeError::new_err(
                "Wisniewski requires the gains lambda_s and lambda_q",
            ));
        };
        let s_in = extract_gain_input(py, lambda_s, "lambda_s")?;
        let q_in = extract_gain_input(py, lambda_q, "lambda_q")?;
        let mut inner = NativeWisniewski::new(s_in, q_in).map_err(PyValueError::new_err)?;
        inner.gyro_compensation = gyro_compensation;
        Ok((Self { inner }, PyController))
    }

    #[getter]
    fn gyro_compensation(&self) -> bool {
        self.inner.gyro_compensation
    }

    #[getter]
    fn kind(&self) -> i32 {
        CTRL_WISNIEWSKI
    }

    #[getter]
    fn lambda_s<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        mat3_to_py(py, &self.inner.lambda_s)
    }

    #[getter]
    fn lambda_q<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        mat3_to_py(py, &self.inner.lambda_q)
    }

    /// Raise ValueError unless sensors, the sequence of onboard sensor objects, holds a
    /// Magnetometer. Sensors are matched by class name.
    fn validate_sensors(&self, sensors: &Bound<'_, PyAny>) -> PyResult<()> {
        let names = extract_sensor_names(sensors)?;
        let refs: Vec<&str> = names.iter().map(String::as_str).collect();
        self.inner
            .validate_sensors(&refs)
            .map_err(PyValueError::new_err)
    }

    /// Return the fixed-width float64 parameter vector that the compiled control loop reads for
    /// this controller.
    fn to_params<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.to_params().to_pyarray(py)
    }
}

/// Constant-gain PD attitude controller for magnetorquers only, on the unit field direction: dipole
/// m = (B / norm(B)) x u with u = -(kp e_q + kd w_e), where e_q is the quaternion vector error, w_e
/// the body rate error and B the measured body field. It requires a Magnetometer.
///
/// Create the law from the gains kp (A m^2) and kd (A m^2 per rad/s), each a finite scalar, a
/// 3-vector (placed on the diagonal) or a 3 x 3 matrix. gyro_compensation (default false) adds the
/// gyroscopic torque from the controller inertia and the wheel momenta before the magnetic
/// projection.
#[pyclass(name = "WisniewskiPD", extends = PyController)]
#[derive(Clone)]
pub struct PyWisniewskiPD {
    inner: NativeWisniewskiPD,
}

#[pymethods]
impl PyWisniewskiPD {
    #[new]
    #[pyo3(signature = (kp, kd, gyro_compensation=false))]
    fn new(
        py: Python<'_>,
        kp: &Bound<'_, PyAny>,
        kd: &Bound<'_, PyAny>,
        gyro_compensation: bool,
    ) -> PyResult<(Self, PyController)> {
        let kp_in = extract_gain_input(py, kp, "kp")?;
        let kd_in = extract_gain_input(py, kd, "kd")?;
        let mut inner = NativeWisniewskiPD::new(kp_in, kd_in).map_err(PyValueError::new_err)?;
        inner.gyro_compensation = gyro_compensation;
        Ok((Self { inner }, PyController))
    }

    #[getter]
    fn gyro_compensation(&self) -> bool {
        self.inner.gyro_compensation
    }

    #[getter]
    fn kind(&self) -> i32 {
        CTRL_WISNIEWSKI_PD
    }

    #[getter]
    fn kp<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        mat3_to_py(py, &self.inner.kp)
    }

    #[getter]
    fn kd<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        mat3_to_py(py, &self.inner.kd)
    }

    /// Raise ValueError unless sensors, the sequence of onboard sensor objects, holds a
    /// Magnetometer. Sensors are matched by class name.
    fn validate_sensors(&self, sensors: &Bound<'_, PyAny>) -> PyResult<()> {
        let names = extract_sensor_names(sensors)?;
        let refs: Vec<&str> = names.iter().map(String::as_str).collect();
        self.inner
            .validate_sensors(&refs)
            .map_err(PyValueError::new_err)
    }

    /// Return the fixed-width float64 parameter vector that the compiled control loop reads for
    /// this controller.
    fn to_params<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.to_params().to_pyarray(py)
    }
}

/// Spin-stabilized vector-pointing controller for magnetorquers only. It first drives the body
/// angular momentum H = J omega to target_momentum along axis, then steers its direction to the
/// target of a vector goal. It requires a Magnetometer and does not accept a QuaternionGoal.
///
/// Create the controller. axis is the body spin axis (finite and nonzero, normalized; default +Z)
/// and target_momentum the momentum magnitude in N m s. tol_ss and tol_p are dimensionless
/// thresholds: the controller corrects the spin error norm(axis - H / target_momentum) while it
/// exceeds tol_ss, then the pointing error while it exceeds tol_p, and otherwise commands zero. k
/// is the gain of the tanh saturation (positive; infinity gives full dipole). max_dipole is the
/// commanded dipole magnitude in A m^2; None uses the largest magnetorquer limit.
#[pyclass(name = "MagSpin", extends = PyController)]
#[derive(Clone)]
pub struct PyMagSpin {
    inner: NativeMagSpin,
}

#[pymethods]
impl PyMagSpin {
    #[new]
    #[pyo3(signature = (axis=None, target_momentum=7e-4, tol_ss=0.26, tol_p=0.15, k=1e5, max_dipole=None))]
    fn new(
        py: Python<'_>,
        axis: Option<&Bound<'_, PyAny>>,
        target_momentum: f64,
        tol_ss: f64,
        tol_p: f64,
        k: f64,
        max_dipole: Option<f64>,
    ) -> PyResult<(Self, PyController)> {
        let axis_arr = match axis {
            Some(v) => {
                let arr = py
                    .import("numpy")?
                    .call_method1("asarray", (v, "float64"))?;
                let ndim: usize = arr.getattr("ndim")?.extract()?;
                if ndim != 1 {
                    return Err(PyValueError::new_err(
                        "MagSpin axis must be a finite 3-vector",
                    ));
                }
                let ro = arr.extract::<PyReadonlyArray1<f64>>()?;
                let sl = ro.as_slice()?;
                if sl.len() != 3 {
                    return Err(PyValueError::new_err(
                        "MagSpin axis must be a finite 3-vector",
                    ));
                }
                [sl[0], sl[1], sl[2]]
            }
            None => [0.0, 0.0, 1.0],
        };
        let inner = NativeMagSpin::new(axis_arr, target_momentum, tol_ss, tol_p, k, max_dipole)
            .map_err(PyValueError::new_err)?;
        Ok((Self { inner }, PyController))
    }

    #[getter]
    fn kind(&self) -> i32 {
        CTRL_MAGSPIN
    }

    #[getter]
    fn axis<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.axis.to_pyarray(py)
    }

    #[getter]
    fn target_momentum(&self) -> f64 {
        self.inner.target_momentum
    }

    #[getter]
    fn tol_ss(&self) -> f64 {
        self.inner.tol_ss
    }

    #[getter]
    fn tol_p(&self) -> f64 {
        self.inner.tol_p
    }

    #[getter]
    fn k(&self) -> f64 {
        self.inner.k
    }

    #[getter]
    fn max_dipole(&self) -> Option<f64> {
        self.inner.max_dipole
    }

    /// Raise ValueError unless sensors, the sequence of onboard sensor objects, holds a
    /// Magnetometer. Sensors are matched by class name.
    fn validate_sensors(&self, sensors: &Bound<'_, PyAny>) -> PyResult<()> {
        let names = extract_sensor_names(sensors)?;
        let refs: Vec<&str> = names.iter().map(String::as_str).collect();
        self.inner
            .validate_sensors(&refs)
            .map_err(PyValueError::new_err)
    }

    /// Return the fixed-width float64 parameter vector that the compiled control loop reads for
    /// this controller.
    fn to_params<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.to_params().to_pyarray(py)
    }
}

/// Reaction-wheel attitude controller in four stages: feedforward, feedback, torque allocation and
/// momentum management.
///
/// Create the controller from a Feedback law. feedforward defaults to Passthrough, allocator to
/// L2Allocator and desaturation to NoDesaturation.
#[pyclass(name = "AttitudeController", extends = PyController)]
pub struct PyAttitudeController {
    inner: NativeAttitudeController,
    feedback_py: Py<PyAny>,
    feedforward_py: Py<PyAny>,
    allocator_py: Py<PyAny>,
    desaturation_py: Py<PyAny>,
}

#[pymethods]
impl PyAttitudeController {
    #[new]
    #[pyo3(signature = (feedback, feedforward=None, allocator=None, desaturation=None))]
    fn new(
        py: Python<'_>,
        feedback: Py<PyAny>,
        feedforward: Option<Py<PyAny>>,
        allocator: Option<Py<PyAny>>,
        desaturation: Option<Py<PyAny>>,
    ) -> PyResult<(Self, PyController)> {
        let fb_arc: Arc<dyn NativeFeedbackTrait> =
            if let Ok(mrp) = feedback.extract::<PyRef<PyMRPFeedbackLinearized>>(py) {
                Arc::new(mrp.inner.clone())
            } else if let Ok(qpd) = feedback.extract::<PyRef<PyQuaternionPD>>(py) {
                Arc::new(qpd.inner.clone())
            } else {
                return Err(PyTypeError::new_err("feedback must be a Feedback instance"));
            };

        let ff_py = match feedforward {
            Some(obj) => obj,
            None => Py::new(py, PyPassthrough::new())?.into_py_any(py)?,
        };
        let ff_arc: Arc<dyn NativeFeedforwardTrait> =
            if ff_py.extract::<PyRef<PyPassthrough>>(py).is_ok() {
                Arc::new(NativePassthrough)
            } else {
                return Err(PyTypeError::new_err(
                    "feedforward must be a Feedforward instance",
                ));
            };

        let alloc_py = match allocator {
            Some(obj) => obj,
            None => Py::new(py, PyL2Allocator::new())?.into_py_any(py)?,
        };
        let alloc_arc: Arc<dyn NativeAllocatorTrait> =
            if alloc_py.extract::<PyRef<PyL2Allocator>>(py).is_ok() {
                Arc::new(NativeL2Allocator)
            } else if alloc_py.extract::<PyRef<PyLInfinityAllocator>>(py).is_ok() {
                Arc::new(NativeLInfinityAllocator)
            } else if alloc_py.extract::<PyRef<PyLPAllocator>>(py).is_ok() {
                Arc::new(NativeLPAllocator)
            } else if alloc_py.extract::<PyRef<PyQPAllocator>>(py).is_ok() {
                Arc::new(NativeQPAllocator)
            } else {
                return Err(PyTypeError::new_err(
                    "allocator must be an Allocator instance",
                ));
            };

        let desat_py = match desaturation {
            Some(obj) => obj,
            None => Py::new(py, PyNoDesaturation::new())?.into_py_any(py)?,
        };
        let desat_arc: Arc<dyn NativeDesaturationTrait> =
            if desat_py.extract::<PyRef<PyNoDesaturation>>(py).is_ok() {
                Arc::new(NativeNoDesaturation)
            } else if let Ok(hs) = desat_py.extract::<PyRef<PyHoganSchaubManagement>>(py) {
                Arc::new(hs.inner.clone())
            } else {
                return Err(PyTypeError::new_err(
                    "desaturation must be a Desaturation instance",
                ));
            };

        let inner =
            NativeAttitudeController::new(fb_arc, Some(ff_arc), Some(alloc_arc), Some(desat_arc));
        Ok((
            Self {
                inner,
                feedback_py: feedback,
                feedforward_py: ff_py,
                allocator_py: alloc_py,
                desaturation_py: desat_py,
            },
            PyController,
        ))
    }

    #[getter]
    fn kind(&self) -> i32 {
        CTRL_ATTITUDE
    }

    #[getter]
    fn feedback(&self, py: Python<'_>) -> Py<PyAny> {
        self.feedback_py.clone_ref(py)
    }

    #[getter]
    fn feedforward(&self, py: Python<'_>) -> Py<PyAny> {
        self.feedforward_py.clone_ref(py)
    }

    #[getter]
    fn allocator(&self, py: Python<'_>) -> Py<PyAny> {
        self.allocator_py.clone_ref(py)
    }

    #[getter]
    fn desaturation(&self, py: Python<'_>) -> Py<PyAny> {
        self.desaturation_py.clone_ref(py)
    }

    /// Accept any sequence of onboard sensors: this controller requires no particular sensor.
    fn validate_sensors(&self, sensors: &Bound<'_, PyAny>) -> PyResult<()> {
        let _ = sensors;
        Ok(())
    }

    /// Return (feedforward kind, feedback kind, allocator kind, desaturation kind, desaturation
    /// gain, desaturation target, magnetorquer dump gain) as a float64 vector.
    fn to_params<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.to_params().to_pyarray(py)
    }
}

/// Desired quaternion, rate, rate derivative and feedforward torque.
type PassthroughArrays<'py> = (
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
);

/// Return (q_d, w_d, w_d_dot, ff_torque): the goal attitude q_goal and body rate w_goal (rad/s) as
/// the desired trajectory, with zero desired angular acceleration and zero feedforward torque. A
/// NaN q_goal is replaced by q_current and a NaN w_goal by zero.
#[pyfunction]
fn passthrough_step<'py>(
    py: Python<'py>,
    q_goal: &Bound<'_, PyAny>,
    w_goal: &Bound<'_, PyAny>,
    q_current: &Bound<'_, PyAny>,
) -> PyResult<PassthroughArrays<'py>> {
    let qg = extract_vec4(py, q_goal)?;
    let wg = extract_vec3(py, w_goal)?;
    let qc = extract_vec4(py, q_current)?;
    let (qd, wd, wdd, fft) = native_passthrough_step(qg, wg, qc);
    Ok((
        qd.to_pyarray(py),
        wd.to_pyarray(py),
        wdd.to_pyarray(py),
        fft.to_pyarray(py),
    ))
}

/// Return the body torque command (N m) of the feedback-linearized MRP law: omega x H + bus_inertia
/// nu + ff_torque, where H is total_inertia omega plus the wheel momenta along wheel_axes and nu
/// the commanded angular acceleration. q and q_d are the current and desired scalar-first
/// quaternions from inertial to body axes. omega, omega_d (rad/s) and omega_d_dot (rad/s^2) are in
/// body axes, wheel_momenta is in N m s, the inertias are in kg m^2 and wheel_axes holds one unit
/// axis per row.
#[pyfunction]
fn mrp_feedback_linearized_step<'py>(
    py: Python<'py>,
    q: &Bound<'_, PyAny>,
    omega: &Bound<'_, PyAny>,
    q_d: &Bound<'_, PyAny>,
    omega_d: &Bound<'_, PyAny>,
    omega_d_dot: &Bound<'_, PyAny>,
    ff_torque: &Bound<'_, PyAny>,
    wheel_momenta: &Bound<'_, PyAny>,
    total_inertia: &Bound<'_, PyAny>,
    bus_inertia: &Bound<'_, PyAny>,
    wheel_axes: &Bound<'_, PyAny>,
    kp: &Bound<'_, PyAny>,
    kd: &Bound<'_, PyAny>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let q_v = extract_vec4(py, q)?;
    let w_v = extract_vec3(py, omega)?;
    let qd_v = extract_vec4(py, q_d)?;
    let wd_v = extract_vec3(py, omega_d)?;
    let wdd_v = extract_vec3(py, omega_d_dot)?;
    let fft_v = extract_vec3(py, ff_torque)?;
    let hm_arr = py
        .import("numpy")?
        .call_method1("asarray", (wheel_momenta, "float64"))?
        .extract::<PyReadonlyArray1<f64>>()?;
    let ti = extract_mat3(py, total_inertia)?;
    let bi = extract_mat3(py, bus_inertia)?;
    let wa_ro = py
        .import("numpy")?
        .call_method1("asarray", (wheel_axes, "float64"))?
        .extract::<PyReadonlyArray2<f64>>()?;
    let wa_arr = wa_ro.as_array();
    let mut wa = Vec::with_capacity(wa_ro.shape()[0]);
    for r in 0..wa_ro.shape()[0] {
        wa.push([wa_arr[(r, 0)], wa_arr[(r, 1)], wa_arr[(r, 2)]]);
    }
    let kp_m = extract_mat3(py, kp)?;
    let kd_m = extract_mat3(py, kd)?;
    let out = native_mrp_feedback_linearized_step(
        q_v,
        w_v,
        qd_v,
        wd_v,
        wdd_v,
        fft_v,
        hm_arr.as_slice()?,
        &ti,
        &bi,
        &wa,
        &kp_m,
        &kd_m,
    );
    Ok(out.to_pyarray(py))
}

/// Return the body torque command (N m) of the quaternion PD law: -kp q_e - kd (omega - omega_d) +
/// omega x H + ff_torque, where q_e is the vector part of the error quaternion q_d conj(q) with a
/// non-negative scalar part and H is total_inertia omega plus the wheel momenta along wheel_axes. q
/// and q_d are scalar-first quaternions from inertial to body axes, the rates are in body axes
/// (rad/s), wheel_momenta is in N m s, total_inertia in kg m^2 and wheel_axes holds one unit axis
/// per row.
#[pyfunction]
fn quaternion_pd_step<'py>(
    py: Python<'py>,
    q: &Bound<'_, PyAny>,
    omega: &Bound<'_, PyAny>,
    q_d: &Bound<'_, PyAny>,
    omega_d: &Bound<'_, PyAny>,
    ff_torque: &Bound<'_, PyAny>,
    wheel_momenta: &Bound<'_, PyAny>,
    total_inertia: &Bound<'_, PyAny>,
    wheel_axes: &Bound<'_, PyAny>,
    kp: &Bound<'_, PyAny>,
    kd: &Bound<'_, PyAny>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let q_v = extract_vec4(py, q)?;
    let w_v = extract_vec3(py, omega)?;
    let qd_v = extract_vec4(py, q_d)?;
    let wd_v = extract_vec3(py, omega_d)?;
    let fft_v = extract_vec3(py, ff_torque)?;
    let hm_arr = py
        .import("numpy")?
        .call_method1("asarray", (wheel_momenta, "float64"))?
        .extract::<PyReadonlyArray1<f64>>()?;
    let ti = extract_mat3(py, total_inertia)?;
    let wa_ro = py
        .import("numpy")?
        .call_method1("asarray", (wheel_axes, "float64"))?
        .extract::<PyReadonlyArray2<f64>>()?;
    let wa_arr = wa_ro.as_array();
    let mut wa = Vec::with_capacity(wa_ro.shape()[0]);
    for r in 0..wa_ro.shape()[0] {
        wa.push([wa_arr[(r, 0)], wa_arr[(r, 1)], wa_arr[(r, 2)]]);
    }
    let kp_m = extract_mat3(py, kp)?;
    let kd_m = extract_mat3(py, kd)?;
    // The array kernel assumes validated attitudes. Direct binding calls can
    // otherwise turn a zero error quaternion into a valid-looking command.
    math_native::qnormalize_checked(super::controller::feedback_quaternion(qd_v, q_v))
        .map_err(PyValueError::new_err)?;
    let out = native_quaternion_pd_step(
        q_v,
        w_v,
        qd_v,
        wd_v,
        fft_v,
        hm_arr.as_slice()?,
        &ti,
        &wa,
        &kp_m,
        &kd_m,
    );
    Ok(out.to_pyarray(py))
}

/// Return the null-space wheel command u_0 = gain (wheel_momenta - target_momentum), one entry per
/// wheel. wheel_momenta is in N m s. target_momentum is a scalar or has one entry per wheel.
#[pyfunction]
fn hogan_schaub_u0<'py>(
    py: Python<'py>,
    wheel_momenta: &Bound<'_, PyAny>,
    gain: f64,
    target_momentum: &Bound<'_, PyAny>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let hm = py
        .import("numpy")?
        .call_method1("asarray", (wheel_momenta, "float64"))?
        .extract::<PyReadonlyArray1<f64>>()?;
    let h = hm.as_slice()?;
    let target = match parse_desat_target(py, target_momentum)? {
        NativeDesatTarget::Scalar(t) => vec![t; h.len()],
        NativeDesatTarget::PerWheel(v) if v.len() == h.len() => v,
        NativeDesatTarget::PerWheel(_) => {
            return Err(PyValueError::new_err(
                "target_momentum must have one entry per wheel",
            ))
        }
    };
    Ok(native_hogan_schaub_u0(h, gain, &target).to_pyarray(py))
}

/// Return the wheel torque commands (N m) for the body torque tau_c (N m): a_pinv tau_c plus the
/// largest fraction between 0 and 1 of the null-space term null_proj u_0 that keeps every wheel
/// within max_torque. a_pinv is the pseudoinverse of the wheel axis matrix (one row per wheel, 3
/// columns). If a_pinv tau_c alone exceeds a limit, it is clipped and the null-space term is
/// dropped.
#[pyfunction]
fn allocate_l2<'py>(
    py: Python<'py>,
    tau_c: &Bound<'_, PyAny>,
    a_pinv: &Bound<'_, PyAny>,
    null_proj: &Bound<'_, PyAny>,
    u_0: &Bound<'_, PyAny>,
    max_torque: &Bound<'_, PyAny>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let tc = extract_vec3(py, tau_c)?;
    let ap = extract_dmatrix(py, a_pinv)?;
    let np_m = extract_dmatrix(py, null_proj)?;
    let u0_ro = py
        .import("numpy")?
        .call_method1("asarray", (u_0, "float64"))?
        .extract::<PyReadonlyArray1<f64>>()?;
    let mt_ro = py
        .import("numpy")?
        .call_method1("asarray", (max_torque, "float64"))?
        .extract::<PyReadonlyArray1<f64>>()?;
    check_l2_sizes(&ap, &np_m, u0_ro.as_slice()?, mt_ro.as_slice()?)
        .map_err(PyValueError::new_err)?;
    Ok(native_allocate_l2(tc, &ap, &np_m, u0_ro.as_slice()?, mt_ro.as_slice()?).to_pyarray(py))
}

/// Return the wheel torque commands (N m) for the body torque tau_c (N m) with the smallest peak
/// wheel torque, plus the null-space term null_proj u_0 within max_torque. a_pinv is the
/// pseudoinverse of the wheel axis matrix (one row per wheel, 3 columns) and null_basis spans its
/// null space (one row per wheel).
#[pyfunction]
fn allocate_linfinity<'py>(
    py: Python<'py>,
    tau_c: &Bound<'_, PyAny>,
    a_pinv: &Bound<'_, PyAny>,
    null_basis: &Bound<'_, PyAny>,
    null_proj: &Bound<'_, PyAny>,
    u_0: &Bound<'_, PyAny>,
    max_torque: &Bound<'_, PyAny>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let tc = extract_vec3(py, tau_c)?;
    let ap = extract_dmatrix(py, a_pinv)?;
    let nb = extract_dmatrix(py, null_basis)?;
    let np_m = extract_dmatrix(py, null_proj)?;
    let u0_ro = py
        .import("numpy")?
        .call_method1("asarray", (u_0, "float64"))?
        .extract::<PyReadonlyArray1<f64>>()?;
    let mt_ro = py
        .import("numpy")?
        .call_method1("asarray", (max_torque, "float64"))?
        .extract::<PyReadonlyArray1<f64>>()?;
    check_linfinity_sizes(&ap, &nb, &np_m, u0_ro.as_slice()?, mt_ro.as_slice()?)
        .map_err(PyValueError::new_err)?;
    Ok(
        native_allocate_linfinity(tc, &ap, &nb, &np_m, u0_ro.as_slice()?, mt_ro.as_slice()?)
            .to_pyarray(py),
    )
}

/// Return (u_rw, u_mtq): wheel torques (N m) and magnetorquer dipoles (A m^2) that produce the
/// largest feasible part of the body torque tau_ref (N m) along its direction, with the least
/// normalized effort at that torque. a_rw and a_mtq hold the wheel and magnetorquer axes as columns
/// (3 rows), b_body is the magnetic field in body axes (tesla), and rw_max_torque (N m) and
/// mtq_max_dipole (A m^2) are the limits. The result is zero for a zero tau_ref.
type AllocatorOutput<'py> = (Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>);

#[pyfunction]
fn allocate_lp<'py>(
    py: Python<'py>,
    tau_ref: &Bound<'_, PyAny>,
    a_rw: &Bound<'_, PyAny>,
    a_mtq: &Bound<'_, PyAny>,
    b_body: &Bound<'_, PyAny>,
    rw_max_torque: &Bound<'_, PyAny>,
    mtq_max_dipole: &Bound<'_, PyAny>,
) -> PyResult<AllocatorOutput<'py>> {
    let tr = extract_vec3(py, tau_ref)?;
    let arw = extract_dmatrix(py, a_rw)?;
    let amtq = extract_dmatrix(py, a_mtq)?;
    let bb = extract_vec3(py, b_body)?;
    let rw_max_ro = py
        .import("numpy")?
        .call_method1("asarray", (rw_max_torque, "float64"))?
        .extract::<PyReadonlyArray1<f64>>()?;
    let mtq_max_ro = py
        .import("numpy")?
        .call_method1("asarray", (mtq_max_dipole, "float64"))?
        .extract::<PyReadonlyArray1<f64>>()?;
    check_combined_sizes(&arw, &amtq, rw_max_ro.as_slice()?, mtq_max_ro.as_slice()?)
        .map_err(PyValueError::new_err)?;
    let (u_rw, u_mtq) = native_allocate_lp(
        tr,
        &arw,
        &amtq,
        bb,
        rw_max_ro.as_slice()?,
        mtq_max_ro.as_slice()?,
    );
    Ok((u_rw.to_pyarray(py), u_mtq.to_pyarray(py)))
}

/// Return (u_rw, u_mtq): wheel torques (N m) and magnetorquer dipoles (A m^2) within their limits
/// that minimize the squared error between the produced body torque and tau_ref (N m). a_rw and
/// a_mtq hold the wheel and magnetorquer axes as columns (3 rows), b_body is the magnetic field in
/// body axes (tesla), and rw_max_torque (N m) and mtq_max_dipole (A m^2) are the limits.
#[pyfunction]
fn allocate_qp<'py>(
    py: Python<'py>,
    tau_ref: &Bound<'_, PyAny>,
    a_rw: &Bound<'_, PyAny>,
    a_mtq: &Bound<'_, PyAny>,
    b_body: &Bound<'_, PyAny>,
    rw_max_torque: &Bound<'_, PyAny>,
    mtq_max_dipole: &Bound<'_, PyAny>,
) -> PyResult<AllocatorOutput<'py>> {
    let tr = extract_vec3(py, tau_ref)?;
    let arw = extract_dmatrix(py, a_rw)?;
    let amtq = extract_dmatrix(py, a_mtq)?;
    let bb = extract_vec3(py, b_body)?;
    let rw_max_ro = py
        .import("numpy")?
        .call_method1("asarray", (rw_max_torque, "float64"))?
        .extract::<PyReadonlyArray1<f64>>()?;
    let mtq_max_ro = py
        .import("numpy")?
        .call_method1("asarray", (mtq_max_dipole, "float64"))?
        .extract::<PyReadonlyArray1<f64>>()?;
    check_combined_sizes(&arw, &amtq, rw_max_ro.as_slice()?, mtq_max_ro.as_slice()?)
        .map_err(PyValueError::new_err)?;
    let (u_rw, u_mtq) = native_allocate_qp(
        tr,
        &arw,
        &amtq,
        bb,
        rw_max_ro.as_slice()?,
        mtq_max_ro.as_slice()?,
    );
    Ok((u_rw.to_pyarray(py), u_mtq.to_pyarray(py)))
}

pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyFeedforward>()?;
    module.add_class::<PyPassthrough>()?;
    module.add_class::<PyFeedback>()?;
    module.add_class::<PyMRPFeedbackLinearized>()?;
    module.add_class::<PyQuaternionPD>()?;
    module.add_class::<PyDesaturation>()?;
    module.add_class::<PyNoDesaturation>()?;
    module.add_class::<PyHoganSchaubManagement>()?;
    module.add_class::<PyAllocator>()?;
    module.add_class::<PyL2Allocator>()?;
    module.add_class::<PyLInfinityAllocator>()?;
    module.add_class::<PyLPAllocator>()?;
    module.add_class::<PyQPAllocator>()?;
    module.add_class::<PyController>()?;
    module.add_class::<PyNoController>()?;
    module.add_class::<PyBDot>()?;
    module.add_class::<PyBCross>()?;
    module.add_class::<PyLovera>()?;
    module.add_class::<PyWisniewski>()?;
    module.add_class::<PyWisniewskiPD>()?;
    module.add_class::<PyMagSpin>()?;
    module.add_class::<PyAttitudeController>()?;
    module.add_function(wrap_pyfunction!(passthrough_step, module)?)?;
    module.add_function(wrap_pyfunction!(mrp_feedback_linearized_step, module)?)?;
    module.add_function(wrap_pyfunction!(quaternion_pd_step, module)?)?;
    module.add_function(wrap_pyfunction!(hogan_schaub_u0, module)?)?;
    module.add_function(wrap_pyfunction!(allocate_l2, module)?)?;
    module.add_function(wrap_pyfunction!(allocate_linfinity, module)?)?;
    module.add_function(wrap_pyfunction!(allocate_lp, module)?)?;
    module.add_function(wrap_pyfunction!(allocate_qp, module)?)?;
    Ok(())
}
