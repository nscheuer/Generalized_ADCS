use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};

use super::Sensor;
use bias_native::bias::Bias;

/// Bind required inputs before converting any arrays or advancing sensor noise.
/// Each pair holds a public parameter name and its original Rust spelling.
/// The two names share one slot. Explicit None is a supplied argument.
pub(super) fn bind_inputs<'py, const N: usize>(
    args: &Bound<'py, PyTuple>,
    kwargs: Option<&Bound<'py, PyDict>>,
    names: [(&str, &str); N],
) -> PyResult<[Bound<'py, PyAny>; N]> {
    if args.len() > N {
        return Err(PyTypeError::new_err(format!(
            "expected {N} positional arguments, got {}",
            args.len()
        )));
    }
    let mut slots: [Option<Bound<'py, PyAny>>; N] = std::array::from_fn(|_| None);
    for (slot, value) in slots.iter_mut().zip(args.iter()) {
        *slot = Some(value);
    }
    if let Some(kwargs) = kwargs {
        for (key, value) in kwargs.iter() {
            let name: &str = key.extract()?;
            let index = names
                .iter()
                .position(|&(preferred, legacy)| name == preferred || name == legacy)
                .ok_or_else(|| {
                    PyTypeError::new_err(format!("unexpected keyword argument '{name}'"))
                })?;
            if slots[index].replace(value).is_some() {
                return Err(PyTypeError::new_err(format!(
                    "multiple values for argument '{}'",
                    names[index].0
                )));
            }
        }
    }
    if let Some(index) = slots.iter().position(Option::is_none) {
        return Err(PyTypeError::new_err(format!(
            "missing required argument '{}'",
            names[index].0
        )));
    }
    Ok(slots.map(|slot| slot.expect("all required arguments were checked")))
}

fn model_values(py: Python<'_>, value: &Bound<'_, PyAny>) -> PyResult<Vec<f64>> {
    py.import("numpy")?
        .call_method1("asarray", (value, "float64"))?
        .call_method0("ravel")?
        .call_method0("tolist")?
        .extract()
}

/// Read a sensor's `bias` argument when it is a bias model: any object with
/// the GenADCS `Bias` attributes (`bias`, `std_bias`, `bounds` and, when
/// present, `drift_rate` and `scale_factor_error`). A constant bias gives `None`.
pub(super) fn bias_model(py: Python<'_>, value: &Bound<'_, PyAny>) -> PyResult<Option<Bias>> {
    if !value.hasattr("std_bias")? {
        return Ok(None);
    }
    let bias = model_values(py, &value.getattr("bias")?)?;
    let (lower, upper): (Bound<'_, PyAny>, Bound<'_, PyAny>) =
        value.getattr("bounds")?.extract()?;
    let size = bias.len();
    let optional = |name: &str| -> PyResult<Vec<f64>> {
        if value.hasattr(name)? {
            model_values(py, &value.getattr(name)?)
        } else {
            Ok(vec![0.0])
        }
    };
    let drift_rate = optional("drift_rate")?;
    let scale_factor_error = optional("scale_factor_error")?;
    Bias::new(
        bias,
        model_values(py, &value.getattr("std_bias")?)?,
        model_values(py, &lower)?,
        model_values(py, &upper)?,
        vec![size],
    )
    .and_then(|model| model.with_drift_rate(drift_rate))
    .and_then(|model| model.with_scale_factor_error(scale_factor_error))
    .map(Some)
    .map_err(PyValueError::new_err)
}

/// A sensor's model as a `GenADCS.backends.rust.bias.Bias`.
pub(super) fn bias_model_object(py: Python<'_>, model: &Bias) -> PyResult<Py<PyAny>> {
    let kwargs = pyo3::types::PyDict::new(py);
    kwargs.set_item("drift_rate", model.drift_rate.clone())?;
    kwargs.set_item("scale_factor_error", model.scale_factor_error.clone())?;
    Ok(py
        .import("GenADCS.backends.rust.bias")?
        .getattr("Bias")?
        .call(
            (
                model.bias.clone(),
                model.std_bias.clone(),
                (model.lower_bound.clone(), model.upper_bound.clone()),
            ),
            Some(&kwargs),
        )?
        .unbind())
}

/// The optional standard-normal draw of `advance_bias`.
pub(super) fn bias_draw(
    py: Python<'_>,
    draw: Option<&Bound<'_, PyAny>>,
) -> PyResult<Option<Vec<f64>>> {
    draw.map(|values| model_values(py, values)).transpose()
}

pub(super) fn vector<const N: usize>(
    py: Python<'_>,
    value: &Bound<'_, PyAny>,
    label: &str,
) -> PyResult<[f64; N]> {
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
        .map_err(|_| PyValueError::new_err(format!("{label} must have {N} components")))
}

pub(super) fn matrix3(py: Python<'_>, value: &Bound<'_, PyAny>) -> PyResult<Vec<Vec<f64>>> {
    let array = py
        .import("numpy")?
        .call_method1("asarray", (value, "float64"))?;
    let shape: Vec<usize> = array.getattr("shape")?.extract()?;
    if shape != [3, 3] {
        return Err(PyValueError::new_err("noise must be a 3x3 covariance"));
    }
    let matrix: Vec<Vec<f64>> = array.call_method0("tolist")?.extract()?;
    if matrix.len() != 3 || matrix.iter().any(|row| row.len() != 3) {
        return Err(PyValueError::new_err("noise must be a 3x3 covariance"));
    }
    Ok(matrix)
}

pub(super) fn array<'py>(
    py: Python<'py>,
    values: impl IntoPyObject<'py, Target = PyAny>,
) -> PyResult<Py<PyAny>> {
    Ok(py
        .import("numpy")?
        .call_method1("asarray", (values,))?
        .unbind())
}

/// Common three-axis sensor configuration; noise is a 3 x 3 covariance.
///
/// Position is in body-frame metres. The scalar-first quaternions orientation and misalignment map
/// body axes to sensor axes in that order and are normalized. saturation_value must be positive.
/// bias is a constant 3-vector or a GenADCS Bias model; the sensor keeps a copy of the model in
/// bias_model, and bias is always the current bias vector. The keyword-only owner names the
/// sensor in bias-model size errors (default "Sensor").
#[pyclass(name = "Sensor")]
pub struct PySensor {
    inner: Sensor,
}

#[pymethods]
impl PySensor {
    #[new]
    #[pyo3(signature=(position, orientation, misalignment, saturation_value, noise, bias, estimate_bias=false, *, owner=None))]
    fn new(
        py: Python<'_>,
        position: &Bound<'_, PyAny>,
        orientation: &Bound<'_, PyAny>,
        misalignment: &Bound<'_, PyAny>,
        saturation_value: f64,
        noise: &Bound<'_, PyAny>,
        bias: &Bound<'_, PyAny>,
        estimate_bias: bool,
        owner: Option<&str>,
    ) -> PyResult<Self> {
        let position = vector::<3>(py, position, "position")?;
        let orientation = vector::<4>(py, orientation, "orientation")?;
        let misalignment = vector::<4>(py, misalignment, "misalignment")?;
        let model = bias_model(py, bias)?;
        let bias = match model {
            Some(_) => [0.0; 3],
            None => vector::<3>(py, bias, "bias")?,
        };
        let noise = matrix3(py, noise)?;
        let mut inner = Sensor::new(
            &position,
            &orientation,
            &misalignment,
            saturation_value,
            &noise,
            &bias,
        )
        .map_err(PyValueError::new_err)?;
        if let Some(model) = model {
            inner
                .set_bias_model(
                    &model,
                    owner.filter(|name| !name.is_empty()).unwrap_or("Sensor"),
                )
                .map_err(PyValueError::new_err)?;
        }
        inner.estimate_bias = estimate_bias;
        Ok(Self { inner })
    }

    #[getter]
    fn position(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        array(py, self.inner.position.to_vec())
    }
    #[setter]
    fn set_position(&mut self, py: Python<'_>, value: &Bound<'_, PyAny>) -> PyResult<()> {
        self.inner.position = vector(py, value, "position")?;
        Ok(())
    }

    #[getter]
    fn orientation(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        array(py, self.inner.orientation.to_vec())
    }
    #[setter]
    fn set_orientation(&mut self, py: Python<'_>, value: &Bound<'_, PyAny>) -> PyResult<()> {
        self.inner.orientation = vector(py, value, "orientation")?;
        Ok(())
    }

    #[getter]
    fn misalignment(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        array(py, self.inner.misalignment.to_vec())
    }
    #[setter]
    fn set_misalignment(&mut self, py: Python<'_>, value: &Bound<'_, PyAny>) -> PyResult<()> {
        self.inner.misalignment = vector(py, value, "misalignment")?;
        Ok(())
    }

    #[getter]
    fn saturation_value(&self) -> f64 {
        self.inner.saturation_value
    }
    #[setter]
    fn set_saturation_value(&mut self, value: f64) {
        self.inner.saturation_value = value;
    }

    #[getter]
    fn noise(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        array(py, self.inner.noise.to_vec())
    }
    #[setter]
    fn set_noise(&mut self, py: Python<'_>, value: &Bound<'_, PyAny>) -> PyResult<()> {
        let rows = matrix3(py, value)?;
        self.inner.noise = std::array::from_fn(|i| std::array::from_fn(|j| rows[i][j]));
        Ok(())
    }

    #[getter]
    fn bias(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        array(py, self.inner.bias.to_vec())
    }
    #[setter]
    fn set_bias(&mut self, py: Python<'_>, value: &Bound<'_, PyAny>) -> PyResult<()> {
        self.inner.bias = vector(py, value, "bias")?;
        Ok(())
    }

    #[getter]
    fn bias_model(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        bias_model_object(py, &self.inner.bias_model)
    }
    /// Advance the sensor bias by elapsed_seconds (s) with optional standard normal draws.
    ///
    /// Drift plus a random-walk step of the bias model. Without a draw the model's own Philox stream
    /// is used.
    #[pyo3(signature = (elapsed_seconds, standard_normal_draw=None))]
    fn advance_bias(
        &mut self,
        py: Python<'_>,
        elapsed_seconds: f64,
        standard_normal_draw: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        let draw = bias_draw(py, standard_normal_draw)?;
        self.inner
            .advance_bias(elapsed_seconds, draw.as_deref())
            .map_err(PyValueError::new_err)
    }

    #[getter]
    fn enabled(&self) -> bool {
        self.inner.enabled
    }
    #[setter]
    fn set_enabled(&mut self, value: bool) {
        self.inner.enabled = value;
    }

    #[getter]
    fn estimate_bias(&self) -> bool {
        self.inner.estimate_bias
    }
    #[setter]
    fn set_estimate_bias(&mut self, value: bool) {
        self.inner.estimate_bias = value;
    }

    /// Return whether the sensor is enabled; the base sensor has no visibility limits.
    fn availability(&self) -> bool {
        self.inner.availability()
    }
}
