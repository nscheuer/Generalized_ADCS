use crate::runtime_codes::{
    SENSOR_COARSE_SUN_SENSOR, SENSOR_FINE_EARTH_SENSOR, SENSOR_FINE_SUN_SENSOR, SENSOR_GYROSCOPE,
    SENSOR_MAGNETOMETER,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::pyclass_init::PyClassInitializer;
use pyo3::IntoPyObjectExt;

use super::attitude_mekf_py::{parse_sensor_config, warn_skipped};
use super::augmented_attitude_mekf::{
    self, to_inertia_vec6_from_matrix, AugmentedAttitudeMEKF, AugmentedMeta, AugmentedRuntimeState,
    PsdSpec, AUGMENTED_DIAGNOSTIC_FIELDS,
};
use super::augmented_process::AugmentedProcess;
use super::base::{AttitudeEstimator, Mat3, DIAGNOSTIC_FIELDS};
use super::base_py::quaternion;
use super::base_py::PyAttitudeEstimator;
use super::handoff::AugmentedEstimateHandoff;
use super::handoff_py;
use super::process_model::{ProcessInputs, ProcessModel, ENVIRONMENT_SIZE};
use super::{attitude_ekf, attitude_mekf, attitude_sequential_srukf, attitude_sequential_ukf};

pub(crate) fn vector<const N: usize>(
    py: Python<'_>,
    value: &Bound<'_, PyAny>,
    label: &str,
) -> PyResult<[f64; N]> {
    let arr = py
        .import("numpy")?
        .call_method1("asarray", (value, "float64"))?;
    let shape: Vec<usize> = arr.getattr("shape")?.extract()?;
    if shape != [N] {
        return Err(PyValueError::new_err(format!(
            "{label} must have shape ({N},)"
        )));
    }
    arr.call_method0("tolist")?
        .extract::<Vec<f64>>()?
        .try_into()
        .map_err(|_| PyValueError::new_err(format!("{label} must have shape ({N},)")))
}

pub(crate) fn dyn_vector(
    py: Python<'_>,
    value: &Bound<'_, PyAny>,
    label: &str,
) -> PyResult<Vec<f64>> {
    let arr = py
        .import("numpy")?
        .call_method1("asarray", (value, "float64"))?;
    let ndim: usize = arr.getattr("ndim")?.extract()?;
    if ndim != 1 {
        return Err(PyValueError::new_err(format!(
            "{label} must be a 1D vector"
        )));
    }
    arr.call_method0("tolist")?.extract()
}

pub(crate) fn matrix<const R: usize, const C: usize>(
    py: Python<'_>,
    value: &Bound<'_, PyAny>,
    label: &str,
) -> PyResult<[[f64; C]; R]> {
    let arr = py
        .import("numpy")?
        .call_method1("asarray", (value, "float64"))?;
    let shape: Vec<usize> = arr.getattr("shape")?.extract()?;
    if shape != [R, C] {
        return Err(PyValueError::new_err(format!(
            "{label} must have shape ({R}, {C})"
        )));
    }
    let rows: Vec<Vec<f64>> = arr.call_method0("tolist")?.extract()?;
    Ok(std::array::from_fn(|i| std::array::from_fn(|j| rows[i][j])))
}

pub(crate) fn dyn_square_matrix(
    py: Python<'_>,
    value: &Bound<'_, PyAny>,
    label: &str,
) -> PyResult<Vec<Vec<f64>>> {
    let arr = py
        .import("numpy")?
        .call_method1("asarray", (value, "float64"))?;
    let shape: Vec<usize> = arr.getattr("shape")?.extract()?;
    if shape.len() != 2 || shape[0] != shape[1] {
        return Err(PyValueError::new_err(format!(
            "{label} must be a square 2D matrix"
        )));
    }
    arr.call_method0("tolist")?.extract()
}

pub(crate) fn parse_acc_psd(py: Python<'_>, acceleration_psd: &Bound<'_, PyAny>) -> PyResult<Mat3> {
    let arr = py
        .import("numpy")?
        .call_method1("asarray", (acceleration_psd, "float64"))?;
    if arr.getattr("ndim")?.extract::<usize>()? == 0 {
        let x: f64 = arr.extract()?;
        Ok([[x, 0.0, 0.0], [0.0, x, 0.0], [0.0, 0.0, x]])
    } else {
        matrix::<3, 3>(py, acceleration_psd, "acceleration_psd")
    }
}

pub(crate) fn parse_psd_spec(
    py: Python<'_>,
    value: Option<&Bound<'_, PyAny>>,
) -> PyResult<PsdSpec> {
    let Some(v) = value else {
        return Ok(PsdSpec::Scalar(0.0));
    };
    let arr = py
        .import("numpy")?
        .call_method1("asarray", (v, "float64"))?;
    let ndim: usize = arr.getattr("ndim")?.extract()?;
    match ndim {
        0 => Ok(PsdSpec::Scalar(arr.extract()?)),
        1 => Ok(PsdSpec::Vector(arr.call_method0("tolist")?.extract()?)),
        2 => Ok(PsdSpec::Matrix(arr.call_method0("tolist")?.extract()?)),
        _ => Err(PyValueError::new_err(
            "PSD must be a scalar, 1D vector, or 2D matrix",
        )),
    }
}

/// The PSD as it was given: a float, a vector or a matrix.
pub(crate) fn psd_spec_to_py(py: Python<'_>, spec: &PsdSpec) -> PyResult<Py<PyAny>> {
    let numpy = py.import("numpy")?;
    Ok(match spec {
        PsdSpec::Scalar(value) => value.into_py_any(py)?,
        PsdSpec::Vector(values) => numpy.call_method1("asarray", (values.clone(),))?.into(),
        PsdSpec::Matrix(rows) => numpy.call_method1("asarray", (rows.clone(),))?.into(),
    })
}

pub(crate) fn parse_inertia_vec6(py: Python<'_>, value: &Bound<'_, PyAny>) -> PyResult<[f64; 6]> {
    let arr = py
        .import("numpy")?
        .call_method1("asarray", (value, "float64"))?;
    let shape: Vec<usize> = arr.getattr("shape")?.extract()?;
    if shape == [6] {
        let v: Vec<f64> = arr.call_method0("tolist")?.extract()?;
        if v.iter().any(|x| !x.is_finite()) {
            return Err(PyValueError::new_err("inertia 6-vector must be finite"));
        }
        return Ok([v[0], v[1], v[2], v[3], v[4], v[5]]);
    }
    if shape == [3, 3] {
        let m = matrix::<3, 3>(py, value, "initial_inertia")?;
        return to_inertia_vec6_from_matrix(m).map_err(PyValueError::new_err);
    }
    Err(PyValueError::new_err(
        "inertia must be a 3x3 symmetric matrix or 6-vector [Jxx, Jyy, Jzz, Jxy, Jxz, Jyz]",
    ))
}

pub(crate) fn out<'py>(
    py: Python<'py>,
    value: impl IntoPyObject<'py, Target = PyAny>,
) -> PyResult<Py<PyAny>> {
    Ok(py
        .import("numpy")?
        .call_method1("asarray", (value,))?
        .into())
}

/// Multiplicative extended Kalman filter with optional augmented states for sensor biases, inertia,
/// residual magnetic dipole and external torque.
///
/// Create the filter. quaternion is the scalar-first Hamilton quaternion (w, x, y, z) from GCRF to
/// body axes, rate the body angular velocity in body axes (rad/s) and covariance the N x N error
/// covariance: attitude error (rad^2), rate error ((rad/s)^2), then the enabled blocks in the order
/// sensor biases, inertia (Jxx, Jyy, Jzz, Jxy, Jxz, Jyz in kg m^2), residual dipole (A m^2, body
/// axes) and external torque (N m, body axes). acceleration_psd is the white angular-acceleration
/// spectral density in rad^2/s^3; each block has an estimate switch, an initial value and a
/// random-walk spectral density in its squared unit per second. record names the diagnostic fields
/// to record. propagation, inertia, disturbance_torques and control_noise set the process model as
/// in AttitudeEstimator.
///
#[doc = super::base_py::saturation_help!()]
#[pyclass(name = "AugmentedAttitudeMEKF", extends = PyAttitudeEstimator)]
pub struct PyAugmentedAttitudeMEKF {
    pub(crate) inner: AugmentedAttitudeMEKF,
}

#[pymethods]
impl PyAugmentedAttitudeMEKF {
    /// Configured initial estimate as an `AttitudeEstimate`; `sensors` names
    /// the sensor bias blocks of augmented filters.
    #[pyo3(signature=(sensors=None))]
    fn export_estimate(
        slf: PyRef<'_, Self>,
        py: Python<'_>,
        sensors: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        let info = handoff_py::sensor_info(sensors)?;
        let refs: Vec<(&str, bool)> = info.iter().map(|(n, b)| (n.as_str(), *b)).collect();
        let estimate = AugmentedEstimateHandoff::export_estimate(&slf.inner, &refs)
            .map_err(PyValueError::new_err)?;
        handoff_py::estimate_to_py(py, estimate)
    }

    /// `(estimator, report)`: a copy with the same settings started from
    /// `estimate` (copied, kept and dropped blocks in the report).
    #[pyo3(signature=(estimate, sensors=None))]
    fn import_estimate(
        slf: PyRef<'_, Self>,
        py: Python<'_>,
        estimate: &Bound<'_, PyAny>,
        sensors: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        let estimate = handoff_py::estimate_from_py(py, estimate)?;
        let info = handoff_py::sensor_info(sensors)?;
        let refs: Vec<(&str, bool)> = info.iter().map(|(n, b)| (n.as_str(), *b)).collect();
        let (inner, report) =
            AugmentedEstimateHandoff::import_estimate(&slf.inner, &estimate, &refs)
                .map_err(PyValueError::new_err)?;
        let base = AttitudeEstimator::new(
            inner.quaternion,
            inner.rate,
            [[0.0; 6]; 6],
            inner.acceleration_psd,
            Vec::new(),
        )
        .map_err(PyValueError::new_err)?
        .with_options(slf.as_ref().inner.options.clone());
        let init = PyClassInitializer::from(PyAttitudeEstimator { inner: base })
            .add_subclass(Self { inner });
        handoff_py::handoff_result(py, Py::new(py, init)?.into_py_any(py)?, report)
    }

    #[new]
    #[pyo3(signature=(
        quaternion,
        rate,
        covariance,
        acceleration_psd,
        *,
        sensor_bias_psd=None,
        initial_sensor_bias=None,
        estimate_inertia=false,
        initial_inertia=None,
        inertia_psd=None,
        estimate_residual_dipole=false,
        initial_residual_dipole=None,
        residual_dipole_psd=None,
        estimate_external_torque=false,
        initial_external_torque=None,
        external_torque_psd=None,
        propagation="dynamics",
        inertia=None,
        disturbance_torques=None,
        control_noise=None,
        saturation_policy="discard",
        saturation_inflation=None,
        record=None
    ))]
    fn new(
        py: Python<'_>,
        quaternion: &Bound<'_, PyAny>,
        rate: &Bound<'_, PyAny>,
        covariance: &Bound<'_, PyAny>,
        acceleration_psd: &Bound<'_, PyAny>,
        sensor_bias_psd: Option<&Bound<'_, PyAny>>,
        initial_sensor_bias: Option<&Bound<'_, PyAny>>,
        estimate_inertia: bool,
        initial_inertia: Option<&Bound<'_, PyAny>>,
        inertia_psd: Option<&Bound<'_, PyAny>>,
        estimate_residual_dipole: bool,
        initial_residual_dipole: Option<&Bound<'_, PyAny>>,
        residual_dipole_psd: Option<&Bound<'_, PyAny>>,
        estimate_external_torque: bool,
        initial_external_torque: Option<&Bound<'_, PyAny>>,
        external_torque_psd: Option<&Bound<'_, PyAny>>,
        propagation: &str,
        inertia: Option<&Bound<'_, PyAny>>,
        disturbance_torques: Option<&Bound<'_, PyAny>>,
        control_noise: Option<&Bound<'_, PyAny>>,
        saturation_policy: &str,
        saturation_inflation: Option<f64>,
        record: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<(Self, PyAttitudeEstimator)> {
        let q = vector(py, quaternion, "quaternion")?;
        let w = vector(py, rate, "rate")?;
        let cov = dyn_square_matrix(py, covariance, "covariance")?;
        let acc_psd = parse_acc_psd(py, acceleration_psd)?;
        let sb_psd = parse_psd_spec(py, sensor_bias_psd)?;
        let init_sb = match initial_sensor_bias {
            Some(v) if !v.is_none() => Some(dyn_vector(py, v, "initial_sensor_bias")?),
            _ => None,
        };
        let init_j = match initial_inertia {
            Some(v) if !v.is_none() => Some(parse_inertia_vec6(py, v)?),
            _ => None,
        };
        let j_psd = parse_psd_spec(py, inertia_psd)?;
        let init_d = match initial_residual_dipole {
            Some(v) if !v.is_none() => Some(vector::<3>(py, v, "initial_residual_dipole")?),
            _ => None,
        };
        let d_psd = parse_psd_spec(py, residual_dipole_psd)?;
        let init_t = match initial_external_torque {
            Some(v) if !v.is_none() => Some(vector::<3>(py, v, "initial_external_torque")?),
            _ => None,
        };
        let t_psd = parse_psd_spec(py, external_torque_psd)?;
        let mut options = super::base_py::propagation_options(
            py,
            propagation,
            inertia,
            disturbance_torques,
            control_noise,
        )?;
        options.saturation =
            super::process_model::SaturationSettings::new(saturation_policy, saturation_inflation)
                .map_err(PyValueError::new_err)?;
        if options.propagation == super::process_model::Propagation::ConstantRate
            && (estimate_inertia || estimate_residual_dipole || estimate_external_torque)
        {
            return Err(PyValueError::new_err(
                "estimating inertia, dipole or external torque requires dynamics propagation",
            ));
        }
        let rec = match record {
            Some(v) if !v.is_none() => v.extract::<Vec<String>>()?,
            _ => Vec::new(),
        };

        let inner = AugmentedAttitudeMEKF::new(
            q,
            w,
            cov,
            acc_psd,
            sb_psd,
            init_sb,
            estimate_inertia,
            init_j,
            j_psd,
            estimate_residual_dipole,
            init_d,
            d_psd,
            estimate_external_torque,
            init_t,
            t_psd,
            options.inertia,
            rec,
        )
        .map_err(PyValueError::new_err)?;

        let base = AttitudeEstimator::new(q, w, [[0.0; 6]; 6], acc_psd, Vec::new())
            .map_err(PyValueError::new_err)?
            .with_options(options);
        Ok((Self { inner }, PyAttitudeEstimator { inner: base }))
    }

    #[getter]
    fn quaternion(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        out(py, self.inner.quaternion.to_vec())
    }
    #[setter]
    fn set_quaternion(&mut self, py: Python<'_>, value: &Bound<'_, PyAny>) -> PyResult<()> {
        self.inner.quaternion = vector(py, value, "quaternion")?;
        Ok(())
    }

    #[getter]
    fn rate(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        out(py, self.inner.rate.to_vec())
    }
    #[setter]
    fn set_rate(&mut self, py: Python<'_>, value: &Bound<'_, PyAny>) -> PyResult<()> {
        self.inner.rate = vector(py, value, "rate")?;
        Ok(())
    }

    #[getter]
    fn covariance(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        out(py, self.inner.covariance.clone())
    }
    #[setter]
    fn set_covariance(&mut self, py: Python<'_>, value: &Bound<'_, PyAny>) -> PyResult<()> {
        self.inner.covariance = dyn_square_matrix(py, value, "covariance")?;
        Ok(())
    }

    #[getter]
    fn acceleration_psd(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        out(py, self.inner.acceleration_psd.to_vec())
    }
    #[setter]
    fn set_acceleration_psd(&mut self, py: Python<'_>, value: &Bound<'_, PyAny>) -> PyResult<()> {
        self.inner.acceleration_psd = parse_acc_psd(py, value)?;
        Ok(())
    }

    #[getter]
    fn record(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        Ok(py
            .import("builtins")?
            .getattr("frozenset")?
            .call1((self.inner.record.clone(),))?
            .into())
    }
    #[setter]
    fn set_record(&mut self, value: &Bound<'_, PyAny>) -> PyResult<()> {
        let rec: Vec<String> = value.extract()?;
        if rec.iter().any(|name| {
            !DIAGNOSTIC_FIELDS.contains(&name.as_str())
                && !AUGMENTED_DIAGNOSTIC_FIELDS.contains(&name.as_str())
        }) {
            return Err(PyValueError::new_err("unknown estimator diagnostic field"));
        }
        self.inner.record = rec;
        Ok(())
    }

    #[getter]
    fn estimate_inertia(&self) -> bool {
        self.inner.estimate_inertia
    }
    #[getter]
    fn initial_inertia(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        out(py, self.inner.initial_inertia.to_vec())
    }
    #[getter]
    fn inertia_psd(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        out(py, self.inner.inertia_psd.to_vec())
    }
    #[getter]
    fn estimate_residual_dipole(&self) -> bool {
        self.inner.estimate_residual_dipole
    }
    #[getter]
    fn initial_residual_dipole(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        out(py, self.inner.initial_residual_dipole.to_vec())
    }
    #[getter]
    fn residual_dipole_psd(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        out(py, self.inner.residual_dipole_psd.to_vec())
    }
    #[getter]
    fn estimate_external_torque(&self) -> bool {
        self.inner.estimate_external_torque
    }
    #[getter]
    fn initial_external_torque(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        out(py, self.inner.initial_external_torque.to_vec())
    }
    #[getter]
    fn external_torque_psd(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        out(py, self.inner.external_torque_psd.to_vec())
    }
    #[getter]
    fn inertia(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        match self.inner.inertia {
            Some(m) => out(py, m.to_vec()),
            None => Ok(py.None()),
        }
    }
    #[getter]
    fn sensor_bias_psd(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        psd_spec_to_py(py, &self.inner.sensor_bias_psd)
    }
    #[getter]
    fn initial_sensor_bias(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        match &self.inner.initial_sensor_bias {
            Some(v) => out(py, v.clone()),
            None => Ok(py.None()),
        }
    }

    /// Return (quaternion, rate, covariance, acceleration_psd) of the configured initial estimate,
    /// with the N x N covariance, for one simulation run.
    fn prepare(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let values = [
            out(py, self.inner.quaternion.to_vec())?,
            out(py, self.inner.rate.to_vec())?,
            out(py, self.inner.covariance.clone())?,
            out(py, self.inner.acceleration_psd.to_vec())?,
        ];
        Ok(pyo3::types::PyTuple::new(py, values)?.into_any().unbind())
    }

    /// Return (aug_state, aug_psd, aug_meta, sensor_bias_map, nominal_inertia) for the given sensor
    /// list. aug_state holds the initial augmented states and aug_psd their random-walk spectral
    /// densities, aug_meta the layout of the blocks and sensor_bias_map the first bias state and
    /// bias width of each sensor (-1 without bias states). nominal_inertia in kg m^2 is the inertia
    /// of the estimator if set, else satellite_inertia, else the identity.
    #[pyo3(signature=(sensors=None, satellite_inertia=None))]
    fn build_augmented_config(
        &self,
        py: Python<'_>,
        sensors: Option<&Bound<'_, PyAny>>,
        satellite_inertia: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        let mut sensor_info: Vec<(String, bool)> = Vec::new();
        if let Some(seq) = sensors.filter(|s| !s.is_none()) {
            for item in seq.try_iter()? {
                let s = item?;
                let cls_name = s.get_type().name()?.extract::<String>()?;
                let est_bias = if s.hasattr("estimate_bias")? {
                    s.getattr("estimate_bias")?
                        .extract::<bool>()
                        .unwrap_or(false)
                } else {
                    false
                };
                sensor_info.push((cls_name, est_bias));
            }
        }
        let sensor_refs: Vec<(&str, bool)> = sensor_info
            .iter()
            .map(|(name, eb)| (name.as_str(), *eb))
            .collect();
        let sat_j = match satellite_inertia {
            Some(v) if !v.is_none() => Some(matrix::<3, 3>(py, v, "satellite_inertia")?),
            _ => None,
        };
        let (aug_state, aug_psd, aug_meta, sensor_bias_map, nom_inertia) = self
            .inner
            .build_augmented_config(&sensor_refs, sat_j)
            .map_err(PyValueError::new_err)?;

        let sbm_rows: Vec<Vec<i64>> = sensor_bias_map
            .iter()
            .map(|r| vec![r[0] as i64, r[1] as i64])
            .collect();
        let meta_arr = py
            .import("numpy")?
            .call_method1("asarray", (aug_meta.as_i64_array().to_vec(), "int64"))?
            .into_py_any(py)?;
        let sbm_arr = if sbm_rows.is_empty() {
            py.import("numpy")?
                .call_method1("empty", ((0usize, 2usize), "int64"))?
                .into_py_any(py)?
        } else {
            py.import("numpy")?
                .call_method1("asarray", (sbm_rows, "int64"))?
                .into_py_any(py)?
        };
        let values = [
            out(py, aug_state)?,
            out(py, aug_psd)?,
            meta_arr,
            sbm_arr,
            out(py, nom_inertia.to_vec())?,
        ];
        Ok(pyo3::types::PyTuple::new(py, values)?.into_any().unbind())
    }
}

pub(crate) fn parse_bias_map(
    py: Python<'_>,
    value: &Bound<'_, PyAny>,
    codes: &[i64],
    n_bias: usize,
) -> PyResult<Vec<[isize; 2]>> {
    let array = py
        .import("numpy")?
        .call_method1("asarray", (value, "int64"))?;
    let shape = array.getattr("shape")?.extract::<(usize, usize)>().ok();
    if !matches!(shape, Some((rows, 2)) if rows <= codes.len()) {
        return Err(PyValueError::new_err(
            "sensor_bias_map must have two columns and at most one row per sensor",
        ));
    }
    let rows: Vec<[isize; 2]> = array.call_method0("tolist")?.extract()?;
    for (i, (&[offset, width], code)) in rows.iter().zip(codes).enumerate() {
        if offset == -1 && width == -1 {
            continue;
        }
        let expected = match *code {
            SENSOR_GYROSCOPE | SENSOR_MAGNETOMETER => 3,
            SENSOR_COARSE_SUN_SENSOR => 1,
            SENSOR_FINE_SUN_SENSOR | SENSOR_FINE_EARTH_SENSOR => 2,
            _ => 0,
        };
        if expected == 0 || width != expected || offset < 0 || offset > n_bias as isize - width {
            return Err(PyValueError::new_err(
                "sensor_bias_map entry outside the configured bias block",
            ));
        }
        for &[other, size] in &rows[..i] {
            if other >= 0 && offset < other + size && other < offset + width {
                return Err(PyValueError::new_err("overlapping sensor_bias_map rows"));
            }
        }
    }
    Ok(rows)
}

pub(crate) fn parse_meta(
    py: Python<'_>,
    value: &Bound<'_, PyAny>,
    n: usize,
    n_total: usize,
    psd_size: usize,
) -> PyResult<AugmentedMeta> {
    let arr: Vec<i64> = py
        .import("numpy")?
        .call_method1("asarray", (value, "int64"))?
        .call_method0("tolist")?
        .extract()?;
    if arr.len() != 8 {
        return Err(PyValueError::new_err("aug_meta must have length 8"));
    }
    if n_total != 6 + n || psd_size != n {
        return Err(PyValueError::new_err(
            "augmented state, covariance and PSD dimensions must agree",
        ));
    }
    if arr[7] != n as i64 || arr[0] < 0 || arr[0] > n as i64 {
        return Err(PyValueError::new_err("invalid aug_meta dimensions"));
    }
    for i in [1, 3, 5] {
        let width = if i == 1 { 6 } else { 3 };
        if arr[i] == 0 {
            continue;
        }
        let start = arr[i + 1];
        if arr[i] != 1 || start < arr[0] || start > n as i64 - width {
            return Err(PyValueError::new_err("invalid aug_meta block layout"));
        }
        // Biases occupy the prefix. Other active blocks may occur in any order.
        for j in (1..i).step_by(2) {
            if arr[j] == 1 {
                let other = arr[j + 1];
                let other_width = if j == 1 { 6 } else { 3 };
                if start < other + other_width && other < start + width {
                    return Err(PyValueError::new_err("overlapping aug_meta blocks"));
                }
            }
        }
    }
    Ok(AugmentedMeta {
        n_bias: arr[0] as usize,
        estimate_inertia: arr[1] == 1,
        idx_inertia: arr[2] as usize,
        estimate_residual_dipole: arr[3] == 1,
        idx_dipole: arr[4] as usize,
        estimate_external_torque: arr[5] == 1,
        idx_torque: arr[6] as usize,
        n_aug: arr[7] as usize,
    })
}

pub(crate) fn flat_matrix(
    py: Python<'_>,
    value: &Bound<'_, PyAny>,
    label: &str,
) -> PyResult<(Vec<f64>, usize)> {
    let m = dyn_square_matrix(py, value, label)?;
    let n = m.len();
    let mut flat = Vec::with_capacity(n * n);
    for r in m {
        flat.extend_from_slice(&r);
    }
    Ok((flat, n))
}

/// Propagate an augmented MEKF state over dt seconds and return (q, w, aug_state, p). q is the
/// scalar-first quaternion from GCRF to body axes, w the body rate in body axes (rad/s), aug_state
/// the augmented states with random-walk spectral densities aug_psd and layout aug_meta, and p the
/// covariance of the attitude error, the rate error and aug_state. The rate follows the rigid-body
/// equations with nominal_inertia (kg m^2), applied_torque (N m, body axes), wheel_momentum (N m s,
/// body axes) and the inertial magnetic field mag_field_i (tesla) when inertia, residual dipole or
/// external torque is estimated; otherwise it is held constant.
#[pyfunction]
fn predict_augmented(
    py: Python<'_>,
    q: &Bound<'_, PyAny>,
    w: &Bound<'_, PyAny>,
    aug_state: &Bound<'_, PyAny>,
    p: &Bound<'_, PyAny>,
    acceleration_psd: &Bound<'_, PyAny>,
    aug_psd: &Bound<'_, PyAny>,
    aug_meta: &Bound<'_, PyAny>,
    nominal_inertia: &Bound<'_, PyAny>,
    applied_torque: &Bound<'_, PyAny>,
    wheel_momentum: &Bound<'_, PyAny>,
    mag_field_i: &Bound<'_, PyAny>,
    dt: f64,
) -> PyResult<Py<PyAny>> {
    let q_v = quaternion(py, q)?;
    let w_v = vector::<3>(py, w, "w")?;
    let aug_v = dyn_vector(py, aug_state, "aug_state")?;
    let (p_flat, n_total) = flat_matrix(py, p, "p")?;
    let acc_v = parse_acc_psd(py, acceleration_psd)?;
    let apsd_v = dyn_vector(py, aug_psd, "aug_psd")?;
    let meta = parse_meta(py, aug_meta, aug_v.len(), n_total, apsd_v.len())?;
    let nom_j = matrix::<3, 3>(py, nominal_inertia, "nominal_inertia")?;
    let app_t = vector::<3>(py, applied_torque, "applied_torque")?;
    let wh_h = vector::<3>(py, wheel_momentum, "wheel_momentum")?;
    let mag_i = vector::<3>(py, mag_field_i, "mag_field_i")?;

    let (qn, wn, an, pn) = augmented_attitude_mekf::predict_augmented(
        q_v, w_v, &aug_v, &p_flat, n_total, acc_v, &apsd_v, &meta, nom_j, app_t, wh_h, mag_i, dt,
    )
    .map_err(PyValueError::new_err)?;

    let p_rows: Vec<Vec<f64>> = pn.chunks(n_total).map(|c| c.to_vec()).collect();
    let tuple = [
        out(py, qn.to_vec())?,
        out(py, wn.to_vec())?,
        out(py, an)?,
        out(py, p_rows)?,
    ];
    Ok(pyo3::types::PyTuple::new(py, tuple)?.into_any().unbind())
}

/// Apply one Kalman correction to an augmented MEKF state and return (q, w, aug_state, p). residual
/// is the measurement residual, h its Jacobian with respect to the attitude error, the rate error
/// and aug_state, and r_cov the measurement noise covariance. The update uses the Joseph form and
/// resets the attitude error into q.
#[pyfunction]
fn correct_augmented(
    py: Python<'_>,
    q: &Bound<'_, PyAny>,
    w: &Bound<'_, PyAny>,
    aug_state: &Bound<'_, PyAny>,
    p: &Bound<'_, PyAny>,
    residual: &Bound<'_, PyAny>,
    h: &Bound<'_, PyAny>,
    r_cov: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    let q_v = quaternion(py, q)?;
    let w_v = vector::<3>(py, w, "w")?;
    let aug_v = dyn_vector(py, aug_state, "aug_state")?;
    let (p_flat, n_total) = flat_matrix(py, p, "p")?;
    let res_v = dyn_vector(py, residual, "residual")?;
    let h_rows: Vec<Vec<f64>> = py
        .import("numpy")?
        .call_method1("asarray", (h, "float64"))?
        .call_method0("tolist")?
        .extract()?;
    if h_rows.len() != res_v.len() || h_rows.iter().any(|row| row.len() != n_total) {
        return Err(PyValueError::new_err("invalid measurement Jacobian shape"));
    }
    let mut h_flat = Vec::with_capacity(res_v.len() * n_total);
    for r in h_rows {
        h_flat.extend_from_slice(&r);
    }
    let (r_flat, _) = flat_matrix(py, r_cov, "r_cov")?;

    let (qn, wn, an, pn) = augmented_attitude_mekf::correct_augmented(
        q_v, w_v, &aug_v, &p_flat, n_total, &res_v, &h_flat, &r_flat,
    )
    .map_err(PyValueError::new_err)?;

    let p_rows: Vec<Vec<f64>> = pn.chunks(n_total).map(|c| c.to_vec()).collect();
    let tuple = [
        out(py, qn.to_vec())?,
        out(py, wn.to_vec())?,
        out(py, an)?,
        out(py, p_rows)?,
    ];
    Ok(pyo3::types::PyTuple::new(py, tuple)?.into_any().unbind())
}

/// Predict an augmented MEKF state over dt seconds as predict_augmented, then apply each valid
/// reading in sensor order, and return (q, w, aug_state, p). sensor_bias_map gives the first bias
/// state and bias width of each sensor, readings is the flat reading vector, sensor_config the
/// sensor configuration arrays of the Python backend and references an array of shape (3, 3) whose
/// rows are the inertial magnetic field (tesla), the vector to the Sun and the vector to the Earth
/// centre. A fourth row, as attitude_references of the Python backend returns, is accepted and not
/// read.
#[pyfunction]
#[pyo3(signature=(q, w, aug_state, p, acceleration_psd, aug_psd, aug_meta, sensor_bias_map, nominal_inertia, applied_torque, wheel_momentum, dt, readings, sensor_config, references=None))]
fn step_augmented(
    py: Python<'_>,
    q: &Bound<'_, PyAny>,
    w: &Bound<'_, PyAny>,
    aug_state: &Bound<'_, PyAny>,
    p: &Bound<'_, PyAny>,
    acceleration_psd: &Bound<'_, PyAny>,
    aug_psd: &Bound<'_, PyAny>,
    aug_meta: &Bound<'_, PyAny>,
    sensor_bias_map: &Bound<'_, PyAny>,
    nominal_inertia: &Bound<'_, PyAny>,
    applied_torque: &Bound<'_, PyAny>,
    wheel_momentum: &Bound<'_, PyAny>,
    dt: f64,
    readings: &Bound<'_, PyAny>,
    sensor_config: &Bound<'_, PyAny>,
    references: Option<&Bound<'_, PyAny>>,
) -> PyResult<Py<PyAny>> {
    let q_v = quaternion(py, q)?;
    let w_v = vector::<3>(py, w, "w")?;
    let aug_v = dyn_vector(py, aug_state, "aug_state")?;
    let (p_flat, n_total) = flat_matrix(py, p, "p")?;
    let acc_v = parse_acc_psd(py, acceleration_psd)?;
    let apsd_v = dyn_vector(py, aug_psd, "aug_psd")?;
    let meta = parse_meta(py, aug_meta, aug_v.len(), n_total, apsd_v.len())?;
    let nom_j = matrix::<3, 3>(py, nominal_inertia, "nominal_inertia")?;
    let app_t = vector::<3>(py, applied_torque, "applied_torque")?;
    let wh_h = vector::<3>(py, wheel_momentum, "wheel_momentum")?;
    let reading: Vec<f64> = py
        .import("numpy")?
        .call_method1("asarray", (readings, "float64"))?
        .call_method0("ravel")?
        .extract()?;
    let cfg = parse_sensor_config(py, sensor_config, references)?;
    let sbm = parse_bias_map(py, sensor_bias_map, &cfg.code, meta.n_bias)?;

    let (qn, wn, an, pn) = augmented_attitude_mekf::step_augmented(
        q_v, w_v, &aug_v, &p_flat, n_total, acc_v, &apsd_v, &meta, &sbm, nom_j, app_t, wh_h, dt,
        &reading, &cfg,
    )
    .map_err(PyValueError::new_err)?;
    warn_skipped(py, &cfg)?;

    let p_rows: Vec<Vec<f64>> = pn.chunks(n_total).map(|c| c.to_vec()).collect();
    let tuple = [
        out(py, qn.to_vec())?,
        out(py, wn.to_vec())?,
        out(py, an)?,
        out(py, p_rows)?,
    ];
    Ok(pyo3::types::PyTuple::new(py, tuple)?.into_any().unbind())
}

/// Rows of an `(n, 3)` array.
fn rows3(py: Python<'_>, value: &Bound<'_, PyAny>, label: &str) -> PyResult<Vec<[f64; 3]>> {
    let rows: Vec<Vec<f64>> = py
        .import("numpy")?
        .call_method1("asarray", (value, "float64"))?
        .call_method1("reshape", (-1, 3))?
        .call_method0("tolist")?
        .extract()?;
    rows.into_iter()
        .map(|row| {
            row.try_into()
                .map_err(|_| PyValueError::new_err(format!("{label} must have shape (n, 3)")))
        })
        .collect()
}

fn meta_of(py: Python<'_>, value: &Bound<'_, PyAny>, n: usize) -> PyResult<AugmentedMeta> {
    parse_meta(py, value, n, 6 + n, n)
}

/// Angular acceleration of the standalone augmented prediction.
#[pyfunction]
fn omega_dot(
    py: Python<'_>,
    q: &Bound<'_, PyAny>,
    w: &Bound<'_, PyAny>,
    aug_state: &Bound<'_, PyAny>,
    aug_meta: &Bound<'_, PyAny>,
    nominal_inertia: &Bound<'_, PyAny>,
    applied_torque: &Bound<'_, PyAny>,
    wheel_momentum: &Bound<'_, PyAny>,
    mag_field_i: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    let state = dyn_vector(py, aug_state, "aug_state")?;
    let value = augmented_attitude_mekf::omega_dot(
        vector::<4>(py, q, "q")?,
        vector::<3>(py, w, "w")?,
        &state,
        &meta_of(py, aug_meta, state.len())?,
        matrix::<3, 3>(py, nominal_inertia, "nominal_inertia")?,
        vector::<3>(py, applied_torque, "applied_torque")?,
        vector::<3>(py, wheel_momentum, "wheel_momentum")?,
        vector::<3>(py, mag_field_i, "mag_field_i")?,
    )
    .map_err(PyValueError::new_err)?;
    out(py, value.to_vec())
}

/// `d omega_dot / d [dtheta, w, aug_state]`, 3 x (6 + n).
#[pyfunction]
fn omega_dot_jacobian(
    py: Python<'_>,
    q: &Bound<'_, PyAny>,
    w: &Bound<'_, PyAny>,
    aug_state: &Bound<'_, PyAny>,
    aug_meta: &Bound<'_, PyAny>,
    nominal_inertia: &Bound<'_, PyAny>,
    applied_torque: &Bound<'_, PyAny>,
    wheel_momentum: &Bound<'_, PyAny>,
    mag_field_i: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    let state = dyn_vector(py, aug_state, "aug_state")?;
    let jacobian = augmented_attitude_mekf::omega_dot_jacobian(
        vector::<4>(py, q, "q")?,
        vector::<3>(py, w, "w")?,
        &state,
        &meta_of(py, aug_meta, state.len())?,
        matrix::<3, 3>(py, nominal_inertia, "nominal_inertia")?,
        vector::<3>(py, applied_torque, "applied_torque")?,
        vector::<3>(py, wheel_momentum, "wheel_momentum")?,
        vector::<3>(py, mag_field_i, "mag_field_i")?,
    )
    .map_err(PyValueError::new_err)?;
    let cols = 6 + state.len();
    out(
        py,
        jacobian
            .chunks(cols)
            .map(|c| c.to_vec())
            .collect::<Vec<_>>(),
    )
}

/// The simulation's process model at the step start with the augmented
/// parameters `state`: (angular acceleration, its Jacobian
/// `[d/d dtheta, d/d w, d/d state]`, 3 x (6 + n)).
#[pyfunction]
fn process_rate(
    py: Python<'_>,
    flags: u32,
    inertia: &Bound<'_, PyAny>,
    wheel_axes: &Bound<'_, PyAny>,
    wheel_inertias: &Bound<'_, PyAny>,
    mtq_axes: &Bound<'_, PyAny>,
    normals: &Bound<'_, PyAny>,
    arms: &Bound<'_, PyAny>,
    areas: &Bound<'_, PyAny>,
    drag_coefficients: &Bound<'_, PyAny>,
    optical_coefficients: &Bound<'_, PyAny>,
    dipole: &Bound<'_, PyAny>,
    mu: f64,
    commands: &Bound<'_, PyAny>,
    momentum: &Bound<'_, PyAny>,
    start: &Bound<'_, PyAny>,
    end: &Bound<'_, PyAny>,
    meta: &Bound<'_, PyAny>,
    q: &Bound<'_, PyAny>,
    w: &Bound<'_, PyAny>,
    state: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    let wheel_axes = rows3(py, wheel_axes, "wheel_axes")?;
    let mtq_axes = rows3(py, mtq_axes, "mtq_axes")?;
    let noise = vec![0.0; wheel_axes.len() + mtq_axes.len()];
    let model = ProcessModel::new(
        flags,
        matrix::<3, 3>(py, inertia, "inertia")?,
        wheel_axes,
        dyn_vector(py, wheel_inertias, "wheel_inertias")?,
        mtq_axes,
        &noise,
        rows3(py, normals, "normals")?,
        rows3(py, arms, "arms")?,
        dyn_vector(py, areas, "areas")?,
        dyn_vector(py, drag_coefficients, "drag_coefficients")?,
        rows3(py, optical_coefficients, "optical_coefficients")?,
        vector::<3>(py, dipole, "dipole")?,
        mu,
    )
    .map_err(PyValueError::new_err)?;
    let inputs = ProcessInputs {
        commands: dyn_vector(py, commands, "commands")?,
        momentum: dyn_vector(py, momentum, "momentum")?,
        start: vector::<ENVIRONMENT_SIZE>(py, start, "start")?,
        end: vector::<ENVIRONMENT_SIZE>(py, end, "end")?,
    };
    let state = dyn_vector(py, state, "state")?;
    let (q, w) = (vector::<4>(py, q, "q")?, vector::<3>(py, w, "w")?);
    let mut process = AugmentedProcess::new(&model, inputs, meta_of(py, meta, state.len())?);
    let rate = process
        .acceleration(q, w, &state)
        .map_err(PyValueError::new_err)?;
    let columns = process
        .parameter_jacobian(q, w, &state)
        .map_err(PyValueError::new_err)?;
    let (f, _) = process
        .error_jacobians(q, w)
        .map_err(PyValueError::new_err)?;
    let n = state.len();
    let jacobian: Vec<Vec<f64>> = (0..3)
        .map(|i| {
            let mut row = f[i + 3].to_vec();
            row.extend_from_slice(&columns[i * n..(i + 1) * n]);
            row
        })
        .collect();
    let tuple = [out(py, rate.to_vec())?, out(py, jacobian)?];
    Ok(pyo3::types::PyTuple::new(py, tuple)?.into_any().unbind())
}

/// Rows of a row-major `rows x cols` buffer (`rows` empty rows when `cols` is 0).
fn rows_of(data: &[f64], rows: usize, cols: usize) -> Vec<Vec<f64>> {
    if cols == 0 {
        return vec![Vec::new(); rows];
    }
    data.chunks(cols).map(<[f64]>::to_vec).collect()
}

/// Test support for the exact RK4 transition (issue #882, part 4). `kind`:
/// "propagate" -> (q+, w+) of `propagate` with the parameters `state`
/// substituted and `steps` substeps (0: from w); "transition" -> (q+, w+,
/// Phi, Gamma, parameter columns) of `error_transition`; "ekf_transition"
/// -> (q+, w+, F, Gamma) of the EKF's dynamics transition; "predict_mekf",
/// "predict_ekf", "predict_augmented" -> (q+, w+, P+) of the filters'
/// dynamics predictions with covariance `p`; "predict_ukf", "predict_srukf",
/// "predict_batched_ukf", "predict_augmented_ukf", "predict_augmented_srukf"
/// -> the same of the unscented filters (default alpha, beta, kappa; the
/// batched UKF predicts with the sequential UKF's prediction).
#[pyfunction]
#[pyo3(signature = (
    kind, flags, inertia, wheel_axes, wheel_inertias, mtq_axes, normals, arms, areas,
    drag_coefficients, optical_coefficients, dipole, mu, commands, momentum, start, end, meta,
    q, w, state, dt, steps=0, control_noise=None, p=None, acceleration_psd=None, aug_psd=None
))]
fn process_jacobians(
    py: Python<'_>,
    kind: &str,
    flags: u32,
    inertia: &Bound<'_, PyAny>,
    wheel_axes: &Bound<'_, PyAny>,
    wheel_inertias: &Bound<'_, PyAny>,
    mtq_axes: &Bound<'_, PyAny>,
    normals: &Bound<'_, PyAny>,
    arms: &Bound<'_, PyAny>,
    areas: &Bound<'_, PyAny>,
    drag_coefficients: &Bound<'_, PyAny>,
    optical_coefficients: &Bound<'_, PyAny>,
    dipole: &Bound<'_, PyAny>,
    mu: f64,
    commands: &Bound<'_, PyAny>,
    momentum: &Bound<'_, PyAny>,
    start: &Bound<'_, PyAny>,
    end: &Bound<'_, PyAny>,
    meta: &Bound<'_, PyAny>,
    q: &Bound<'_, PyAny>,
    w: &Bound<'_, PyAny>,
    state: &Bound<'_, PyAny>,
    dt: f64,
    steps: usize,
    control_noise: Option<&Bound<'_, PyAny>>,
    p: Option<&Bound<'_, PyAny>>,
    acceleration_psd: Option<&Bound<'_, PyAny>>,
    aug_psd: Option<&Bound<'_, PyAny>>,
) -> PyResult<Py<PyAny>> {
    let err = |e: &'static str| PyValueError::new_err(e);
    let wheel_axes = rows3(py, wheel_axes, "wheel_axes")?;
    let mtq_axes = rows3(py, mtq_axes, "mtq_axes")?;
    let noise = match control_noise {
        Some(value) => dyn_vector(py, value, "control_noise")?,
        None => vec![0.0; wheel_axes.len() + mtq_axes.len()],
    };
    let model = ProcessModel::new(
        flags,
        matrix::<3, 3>(py, inertia, "inertia")?,
        wheel_axes,
        dyn_vector(py, wheel_inertias, "wheel_inertias")?,
        mtq_axes,
        &noise,
        rows3(py, normals, "normals")?,
        rows3(py, arms, "arms")?,
        dyn_vector(py, areas, "areas")?,
        dyn_vector(py, drag_coefficients, "drag_coefficients")?,
        rows3(py, optical_coefficients, "optical_coefficients")?,
        vector::<3>(py, dipole, "dipole")?,
        mu,
    )
    .map_err(err)?;
    let inputs = ProcessInputs {
        commands: dyn_vector(py, commands, "commands")?,
        momentum: dyn_vector(py, momentum, "momentum")?,
        start: vector::<ENVIRONMENT_SIZE>(py, start, "start")?,
        end: vector::<ENVIRONMENT_SIZE>(py, end, "end")?,
    };
    let state = dyn_vector(py, state, "state")?;
    let n = state.len();
    let (q, w) = (vector::<4>(py, q, "q")?, vector::<3>(py, w, "w")?);
    let psd = match acceleration_psd {
        Some(value) => matrix::<3, 3>(py, value, "acceleration_psd")?,
        None => [[0.0; 3]; 3],
    };
    let mut process = AugmentedProcess::new(&model, inputs, meta_of(py, meta, n)?);
    match kind {
        "propagate" => {
            let (qn, wn) = process
                .propagate_with(q, w, &state, dt, steps)
                .map_err(err)?;
            let values = [out(py, qn.to_vec())?, out(py, wn.to_vec())?];
            return Ok(pyo3::types::PyTuple::new(py, values)?.into_any().unbind());
        }
        "transition" => {
            let t = process.transition(q, w, &state, dt).map_err(err)?;
            let values = [
                out(py, t.quaternion.to_vec())?,
                out(py, t.rate.to_vec())?,
                out(py, t.phi.to_vec())?,
                out(py, rows_of(&t.gamma, 6, noise.len()))?,
                out(py, rows_of(&t.parameters, 6, n))?,
            ];
            return Ok(pyo3::types::PyTuple::new(py, values)?.into_any().unbind());
        }
        _ => {}
    }
    process.acceleration(q, w, &state).map_err(err)?;
    let (local, interval) = process.substituted();
    if kind == "ekf_transition" {
        let (qn, wn, f, gamma) =
            attitude_ekf::dynamics_transition(q, w, local, interval, dt).map_err(err)?;
        let values = [
            out(py, qn.to_vec())?,
            out(py, wn.to_vec())?,
            out(py, f.to_vec())?,
            out(py, rows_of(&gamma, 7, noise.len()))?,
        ];
        return Ok(pyo3::types::PyTuple::new(py, values)?.into_any().unbind());
    }
    let p = p.ok_or_else(|| PyValueError::new_err("the predictions need a covariance p"))?;
    let (qn, wn, rows) = match kind {
        "predict_mekf" => {
            let (qn, wn, next) = attitude_mekf::predict_dynamics(
                q,
                w,
                matrix::<6, 6>(py, p, "p")?,
                psd,
                dt,
                local,
                interval,
            )
            .map_err(err)?;
            (qn, wn, next.iter().map(|r| r.to_vec()).collect::<Vec<_>>())
        }
        "predict_ekf" => {
            let (qn, wn, next) = attitude_ekf::predict_dynamics(
                q,
                w,
                matrix::<7, 7>(py, p, "p")?,
                psd,
                dt,
                local,
                interval,
            )
            .map_err(err)?;
            (qn, wn, next.iter().map(|r| r.to_vec()).collect::<Vec<_>>())
        }
        "predict_ukf" | "predict_batched_ukf" => {
            let (qn, wn, next) = attitude_sequential_ukf::predict_with(
                q,
                w,
                matrix::<6, 6>(py, p, "p")?,
                psd,
                dt,
                1.0,
                2.0,
                0.0,
                Some((local, interval)),
            )
            .map_err(err)?;
            (qn, wn, next.iter().map(|r| r.to_vec()).collect::<Vec<_>>())
        }
        "predict_srukf" => {
            let (qn, wn, next) = attitude_sequential_srukf::predict_dynamics(
                q,
                w,
                matrix::<6, 6>(py, p, "p")?,
                psd,
                dt,
                1.0,
                2.0,
                0.0,
                local,
                interval,
            )
            .map_err(err)?;
            (qn, wn, next.iter().map(|r| r.to_vec()).collect::<Vec<_>>())
        }
        "predict_augmented" | "predict_augmented_ukf" | "predict_augmented_srukf" => {
            let size = 6 + n;
            let (covariance, columns) = flat_matrix(py, p, "p")?;
            if columns != size || covariance.len() != size * size {
                return Err(PyValueError::new_err("p must have shape (6 + n, 6 + n)"));
            }
            let walk = match aug_psd {
                Some(value) => dyn_vector(py, value, "aug_psd")?,
                None => vec![0.0; n],
            };
            let mut runtime = AugmentedRuntimeState {
                quaternion: q,
                rate: w,
                aug_state: state.clone(),
                covariance,
                n_total: size,
                acceleration_psd: psd,
                aug_psd: walk,
                aug_meta: meta_of(py, meta, n)?,
                sensor_bias_map: Vec::new(),
                nominal_inertia: matrix::<3, 3>(py, inertia, "inertia")?,
            };
            if kind == "predict_augmented" {
                process.predict_mekf(&mut runtime, dt).map_err(err)?;
            } else {
                // The augmented filters' default kappa is 3 - (6 + n).
                let tuning = [1.0, 2.0, 3.0 - size as f64];
                process
                    .predict_ukf(&mut runtime, dt, tuning, kind == "predict_augmented_srukf")
                    .map_err(err)?;
            }
            (
                runtime.quaternion,
                runtime.rate,
                rows_of(&runtime.covariance, size, size),
            )
        }
        _ => return Err(PyValueError::new_err("unknown kind")),
    };
    let values = [out(py, qn.to_vec())?, out(py, wn.to_vec())?, out(py, rows)?];
    Ok(pyo3::types::PyTuple::new(py, values)?.into_any().unbind())
}

/// The standalone augmented prediction's exact RK4 step: (q+, w+, the
/// error-state rows `[d/d dtheta, d/d w, d/d aug_state]`, 6 x (6 + n)).
#[pyfunction]
fn standalone_transition(
    py: Python<'_>,
    q: &Bound<'_, PyAny>,
    w: &Bound<'_, PyAny>,
    aug_state: &Bound<'_, PyAny>,
    aug_meta: &Bound<'_, PyAny>,
    nominal_inertia: &Bound<'_, PyAny>,
    applied_torque: &Bound<'_, PyAny>,
    wheel_momentum: &Bound<'_, PyAny>,
    mag_field_i: &Bound<'_, PyAny>,
    dt: f64,
) -> PyResult<Py<PyAny>> {
    let state = dyn_vector(py, aug_state, "aug_state")?;
    let (qn, wn, rows) = augmented_attitude_mekf::rk4_transition_state(
        vector::<4>(py, q, "q")?,
        vector::<3>(py, w, "w")?,
        &state,
        &meta_of(py, aug_meta, state.len())?,
        matrix::<3, 3>(py, nominal_inertia, "nominal_inertia")?,
        vector::<3>(py, applied_torque, "applied_torque")?,
        vector::<3>(py, wheel_momentum, "wheel_momentum")?,
        vector::<3>(py, mag_field_i, "mag_field_i")?,
        dt,
    )
    .map_err(PyValueError::new_err)?;
    let values = [
        out(py, qn.to_vec())?,
        out(py, wn.to_vec())?,
        out(py, rows_of(&rows, 6, 6 + state.len()))?,
    ];
    Ok(pyo3::types::PyTuple::new(py, values)?.into_any().unbind())
}

pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyAugmentedAttitudeMEKF>()?;
    module.add_function(wrap_pyfunction!(predict_augmented, module)?)?;
    module.add_function(wrap_pyfunction!(correct_augmented, module)?)?;
    module.add_function(wrap_pyfunction!(step_augmented, module)?)?;
    module.add_function(wrap_pyfunction!(omega_dot, module)?)?;
    module.add_function(wrap_pyfunction!(omega_dot_jacobian, module)?)?;
    module.add_function(wrap_pyfunction!(process_rate, module)?)?;
    module.add_function(wrap_pyfunction!(process_jacobians, module)?)?;
    module.add_function(wrap_pyfunction!(standalone_transition, module)?)?;
    Ok(())
}
