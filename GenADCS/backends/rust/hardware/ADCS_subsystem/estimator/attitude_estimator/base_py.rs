use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use super::base::{AttitudeEstimator, Mat3};
use super::process_model::PropagationOptions;

macro_rules! saturation_help {
    () => {
        "saturation_policy controls gyro and magnetometer axes at their limits.
'discard' (default) skips clipped axes. 'as_reported' uses the reported values.
'censored' uses a one-sided observation. 'inflate' multiplies the affected
noise variances by saturation_inflation, a finite factor greater than one
required only for 'inflate'. The raw sensor readings stay unchanged."
    };
}
pub(super) use saturation_help;

/// Convert the plain filters' propagation keyword arguments.
pub(crate) fn propagation_options(
    py: Python<'_>,
    propagation: &str,
    inertia: Option<&PyAny>,
    disturbance_torques: Option<&PyAny>,
    control_noise: Option<&PyAny>,
) -> PyResult<PropagationOptions> {
    let inertia = match inertia.filter(|v| !v.is_none()) {
        Some(value) => Some(matrix::<3>(py, value, "inertia")?),
        None => None,
    };
    let names = match disturbance_torques.filter(|v| !v.is_none()) {
        Some(value) => value.extract::<Vec<String>>()?,
        None => Vec::new(),
    };
    let noise = match control_noise.filter(|v| !v.is_none()) {
        Some(value) => {
            let array = py
                .import("numpy")?
                .call_method1("asarray", (value, "float64"))?;
            if array.getattr("ndim")?.extract::<usize>()? != 1 {
                return Err(PyValueError::new_err(
                    "control_noise must be a finite nonnegative 1-D array",
                ));
            }
            Some(array.call_method0("tolist")?.extract::<Vec<f64>>()?)
        }
        None => None,
    };
    PropagationOptions::new(propagation, inertia, names, noise).map_err(PyValueError::new_err)
}

/// Read the quaternion argument of a filter step function, rejecting a zero
/// quaternion as Python's quaternion normalization does.
pub(crate) fn quaternion(py: Python<'_>, value: &PyAny) -> PyResult<[f64; 4]> {
    let q = vector::<4>(py, value, "quaternion")?;
    if math_native::qnorm(q) == 0.0 {
        return Err(PyValueError::new_err("quaternion must have nonzero norm"));
    }
    Ok(q)
}

fn vector<const N: usize>(py: Python<'_>, value: &PyAny, label: &str) -> PyResult<[f64; N]> {
    let array = py
        .import("numpy")?
        .call_method1("asarray", (value, "float64"))?;
    let shape: Vec<usize> = array.getattr("shape")?.extract()?;
    if shape != [N] {
        return Err(PyValueError::new_err(format!(
            "{label} must have shape ({N},)"
        )));
    }
    let values: Vec<f64> = array.call_method0("tolist")?.extract()?;
    values
        .try_into()
        .map_err(|_| PyValueError::new_err(format!("{label} must have shape ({N},)")))
}
fn matrix<const N: usize>(py: Python<'_>, value: &PyAny, label: &str) -> PyResult<[[f64; N]; N]> {
    let array = py
        .import("numpy")?
        .call_method1("asarray", (value, "float64"))?;
    let shape: Vec<usize> = array.getattr("shape")?.extract()?;
    if shape != [N, N] {
        return Err(PyValueError::new_err(format!(
            "{label} must have shape ({N}, {N})"
        )));
    }
    let rows: Vec<Vec<f64>> = array.call_method0("tolist")?.extract()?;
    Ok(std::array::from_fn(|i| std::array::from_fn(|j| rows[i][j])))
}
fn as_array(py: Python<'_>, values: impl IntoPy<PyObject>) -> PyResult<PyObject> {
    Ok(py
        .import("numpy")?
        .call_method1("asarray", (values,))?
        .into())
}

#[doc = super::base_py::saturation_help!()]
#[pyclass(name = "AttitudeEstimator", subclass)]
pub struct PyAttitudeEstimator {
    pub(crate) inner: AttitudeEstimator,
}

#[pymethods]
impl PyAttitudeEstimator {
    #[new]
    #[pyo3(signature=(quaternion,rate,covariance,acceleration_psd,record=None,propagation="dynamics",inertia=None,disturbance_torques=None,control_noise=None, saturation_policy="discard", saturation_inflation=None))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        quaternion: &PyAny,
        rate: &PyAny,
        covariance: &PyAny,
        acceleration_psd: &PyAny,
        record: Option<&PyAny>,
        propagation: &str,
        inertia: Option<&PyAny>,
        disturbance_torques: Option<&PyAny>,
        control_noise: Option<&PyAny>,
        saturation_policy: &str,
        saturation_inflation: Option<f64>,
    ) -> PyResult<Self> {
        let mut options =
            propagation_options(py, propagation, inertia, disturbance_torques, control_noise)?;
        options.saturation =
            super::process_model::SaturationSettings::new(saturation_policy, saturation_inflation)
                .map_err(PyValueError::new_err)?;
        let q = vector(py, quaternion, "quaternion")?;
        let w = vector(py, rate, "rate")?;
        let p = matrix::<6>(py, covariance, "covariance")?;
        let acc_array = py
            .import("numpy")?
            .call_method1("asarray", (acceleration_psd, "float64"))?;
        let acceleration: Mat3 = if acc_array.getattr("ndim")?.extract::<usize>()? == 0 {
            let scalar: f64 = acc_array.extract()?;
            [[scalar, 0., 0.], [0., scalar, 0.], [0., 0., scalar]]
        } else {
            matrix::<3>(py, acceleration_psd, "acceleration_psd")?
        };
        let record = match record {
            Some(r) => r.extract::<Vec<String>>()?,
            None => Vec::new(),
        };
        let inner = AttitudeEstimator::new(q, w, p, acceleration, record)
            .map_err(PyValueError::new_err)?
            .with_options(options);
        Ok(Self { inner })
    }
    /// ``"dynamics"`` or ``"constant_rate"`` mean propagation.
    #[getter]
    fn propagation(&self) -> &'static str {
        self.inner.options.propagation.name()
    }
    #[getter]
    fn inertia(&self, py: Python<'_>) -> PyResult<PyObject> {
        match self.inner.options.inertia {
            Some(j) => as_array(py, j.to_vec()),
            None => Ok(py.None()),
        }
    }
    #[getter]
    fn disturbance_torques(&self, py: Python<'_>) -> PyObject {
        pyo3::types::PyTuple::new(py, self.inner.options.disturbance_torques.clone()).into()
    }
    #[getter]
    fn saturation_policy(&self) -> &'static str {
        self.inner.options.saturation.name
    }
    #[getter]
    fn saturation_inflation(&self) -> Option<f64> {
        self.inner.options.saturation.inflation
    }
    #[getter]
    fn control_noise(&self, py: Python<'_>) -> PyResult<PyObject> {
        match &self.inner.options.control_noise {
            Some(noise) => as_array(py, noise.clone()),
            None => Ok(py.None()),
        }
    }
    #[getter]
    fn quaternion(&self, py: Python<'_>) -> PyResult<PyObject> {
        as_array(py, self.inner.quaternion.to_vec())
    }
    #[setter]
    fn set_quaternion(&mut self, py: Python<'_>, value: &PyAny) -> PyResult<()> {
        self.inner.quaternion = vector(py, value, "quaternion")?;
        Ok(())
    }
    #[getter]
    fn rate(&self, py: Python<'_>) -> PyResult<PyObject> {
        as_array(py, self.inner.rate.to_vec())
    }
    #[setter]
    fn set_rate(&mut self, py: Python<'_>, value: &PyAny) -> PyResult<()> {
        self.inner.rate = vector(py, value, "rate")?;
        Ok(())
    }
    #[getter]
    fn covariance(&self, py: Python<'_>) -> PyResult<PyObject> {
        as_array(py, self.inner.covariance.to_vec())
    }
    #[setter]
    fn set_covariance(&mut self, py: Python<'_>, value: &PyAny) -> PyResult<()> {
        self.inner.covariance = matrix(py, value, "covariance")?;
        Ok(())
    }
    #[getter]
    fn acceleration_psd(&self, py: Python<'_>) -> PyResult<PyObject> {
        as_array(py, self.inner.acceleration_psd.to_vec())
    }
    #[setter]
    fn set_acceleration_psd(&mut self, py: Python<'_>, value: &PyAny) -> PyResult<()> {
        let arr = py
            .import("numpy")?
            .call_method1("asarray", (value, "float64"))?;
        self.inner.acceleration_psd = if arr.getattr("ndim")?.extract::<usize>()? == 0 {
            let x: f64 = arr.extract()?;
            [[x, 0., 0.], [0., x, 0.], [0., 0., x]]
        } else {
            matrix(py, value, "acceleration_psd")?
        };
        Ok(())
    }
    #[getter]
    fn record(&self, py: Python<'_>) -> PyResult<PyObject> {
        Ok(py
            .import("builtins")?
            .getattr("frozenset")?
            .call1((self.inner.record.clone(),))?
            .into())
    }
    #[setter]
    fn set_record(&mut self, value: &PyAny) -> PyResult<()> {
        self.inner.record = value.extract::<Vec<String>>()?;
        Ok(())
    }
    fn prepare(&self, py: Python<'_>) -> PyResult<PyObject> {
        let (q, w, p, a) = self.inner.prepare();
        let values = [
            as_array(py, q.to_vec())?,
            as_array(py, w.to_vec())?,
            as_array(py, p.to_vec())?,
            as_array(py, a.to_vec())?,
        ];
        Ok(pyo3::types::PyTuple::new(py, values).into())
    }
}
