/// Magnetic dipole actuator (magnetorquer) with a dipole axis fixed in the body.
///
/// Create a magnetorquer at body-frame position (m). orientation is the positive dipole direction
/// in body axes (finite and nonzero). max_dipole bounds the commanded dipole magnitude in A m^2.
#[pyclass(name = "Magnetorquer")]
pub struct Magnetorquer {
    #[pyo3(get, set)]
    position: Py<PyAny>,
    #[pyo3(get, set)]
    orientation: Py<PyAny>,
    max_dipole: f64,
    #[pyo3(get, set)]
    misalignment: Py<PyAny>,
    noise: f64,
    bias: f64,
    #[pyo3(get, set)]
    enabled: bool,
    #[pyo3(get, set)]
    name: Option<String>,
}

#[pymethods]
impl Magnetorquer {
    #[new]
    #[pyo3(signature = (position, orientation, max_dipole, misalignment=None, noise=0.0, bias=0.0, enabled=true, name=None))]
    fn new(
        py: Python<'_>,
        position: Py<PyAny>,
        orientation: Py<PyAny>,
        max_dipole: f64,
        misalignment: Option<Py<PyAny>>,
        noise: f64,
        bias: f64,
        enabled: bool,
        name: Option<String>,
    ) -> PyResult<Self> {
        let axis = py.import("numpy")?.call_method1("asarray", (&orientation,))?;
        if axis.getattr("shape")?.extract::<(usize,)>().ok() != Some((3,)) {
            return Err(PyValueError::new_err("orientation has an invalid shape"));
        }
        validate_max_dipole(max_dipole).map_err(PyValueError::new_err)?;
        if !noise.is_finite() || noise < 0.0 {
            return Err(PyValueError::new_err("noise must be finite and nonnegative"));
        }
        if !bias.is_finite() {
            return Err(PyValueError::new_err("bias must be finite"));
        }
        Ok(Self {
            position,
            orientation,
            max_dipole,
            misalignment: match misalignment {
                Some(m) => m,
                None => (0.0, 0.0, 0.0).into_py_any(py)?,
            },
            noise,
            bias,
            enabled,
            name,
        })
    }

    #[getter]
    fn max_dipole(&self) -> f64 {
        self.max_dipole
    }

    #[setter]
    fn set_max_dipole(&mut self, value: f64) -> PyResult<()> {
        validate_max_dipole(value).map_err(PyValueError::new_err)?;
        self.max_dipole = value;
        Ok(())
    }

    #[getter]
    fn noise(&self) -> f64 {
        self.noise
    }

    #[setter]
    fn set_noise(&mut self, value: f64) -> PyResult<()> {
        if !value.is_finite() || value < 0.0 {
            return Err(PyValueError::new_err("noise must be finite and nonnegative"));
        }
        self.noise = value;
        Ok(())
    }

    #[getter]
    fn bias(&self) -> f64 {
        self.bias
    }

    #[setter]
    fn set_bias(&mut self, value: f64) -> PyResult<()> {
        if !value.is_finite() {
            return Err(PyValueError::new_err("bias must be finite"));
        }
        self.bias = value;
        Ok(())
    }
}

/// Return the unit dipole axis in body axes for a magnetorquer orientation. Raises ValueError for a
/// zero or non-finite vector.
#[pyfunction]
#[pyo3(name = "magnetorquer_axis")]
fn magnetorquer_axis_py(py: Python<'_>, orientation: Py<PyAny>) -> PyResult<[f64; 3]> {
    let message = "magnetorquer orientation must be a nonzero finite vector";
    let values: Vec<f64> = py
        .import("numpy")?
        .call_method1("asarray", (orientation,))?
        .call_method1("astype", ("float64",))?
        .call_method0("ravel")?
        .call_method0("tolist")?
        .extract()?;
    let axis: [f64; 3] = values.try_into().map_err(|_| PyValueError::new_err(message))?;
    magnetorquer_axis(axis).map_err(PyValueError::new_err)
}
