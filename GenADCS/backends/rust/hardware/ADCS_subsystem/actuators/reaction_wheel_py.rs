/// A reaction wheel with flat, three-component position, orientation and
/// misalignment vectors. Components must be finite, and the orientation
/// must have a nonzero finite norm. The constructor defaults misalignment
/// to zero when omitted or set to None.
///
/// Misalignment is not modelled: simulation setup rejects a nonzero value.
/// To simulate a tilted wheel, set the tilted orientation on the real
/// satellite and keep the nominal axis in the model satellite.
///
/// Assign a new vector to update both the Python reference and the native
/// values. An invalid assignment leaves both unchanged. Editing a retained
/// list or array in place bypasses the setter.
#[pyclass(name = "ReactionWheel")]
pub struct ReactionWheel {
    position: Py<PyAny>,
    orientation: Py<PyAny>,
    rotational_inertia: f64,
    max_torque: f64,
    max_momentum: f64,
    misalignment: Py<PyAny>,
    noise: f64,
    bias: f64,
    enabled: bool,
    #[pyo3(get, set)]
    name: Option<String>,
    #[pyo3(get)]
    speed_sensor: Option<Py<PyAny>>,
    native: ReactionWheelData,
}

fn owned_speed_sensor(py: Python<'_>, sensor: Option<Py<PyAny>>) -> PyResult<Option<Py<PyAny>>> {
    sensor
        .map(|value| {
            py.import("GenADCS.backends.shared.wheel_speed")?
                .call_method1("owned_speed_sensor", (value,))
                .and_then(|copy| copy.into_py_any(py))
        })
        .transpose()
}

#[pymethods]
impl ReactionWheel {
    #[new]
    #[pyo3(signature = (position, orientation, rotational_inertia, max_torque, max_momentum, misalignment=None, noise=0.0, bias=0.0, enabled=true, name=None, speed_sensor=None))]
    fn new(
        py: Python<'_>,
        position: Py<PyAny>,
        orientation: Py<PyAny>,
        rotational_inertia: f64,
        max_torque: f64,
        max_momentum: f64,
        misalignment: Option<Py<PyAny>>,
        noise: f64,
        bias: f64,
        enabled: bool,
        name: Option<String>,
        speed_sensor: Option<Py<PyAny>>,
    ) -> PyResult<Self> {
        let misalignment = match misalignment {
            Some(m) => m,
            None => (0.0, 0.0, 0.0).into_py_any(py)?,
        };
        let native = ReactionWheelData::new(
            wheel_vector(py, &position, WheelVector::Position)?,
            wheel_vector(py, &orientation, WheelVector::Orientation)?,
            rotational_inertia,
            max_torque,
            max_momentum,
            wheel_vector(py, &misalignment, WheelVector::Misalignment)?,
            noise,
            bias,
            enabled,
        )
        .map_err(PyValueError::new_err)?;
        Ok(Self {
            position,
            orientation,
            rotational_inertia,
            max_torque,
            max_momentum,
            misalignment,
            noise,
            bias,
            enabled,
            name,
            speed_sensor: owned_speed_sensor(py, speed_sensor)?,
            native,
        })
    }

    #[setter]
    fn set_speed_sensor(&mut self, py: Python<'_>, value: Option<Py<PyAny>>) -> PyResult<()> {
        self.speed_sensor = owned_speed_sensor(py, value)?;
        Ok(())
    }

    #[getter]
    fn position(&self, py: Python<'_>) -> Py<PyAny> {
        self.position.clone_ref(py)
    }

    #[setter]
    fn set_position(&mut self, py: Python<'_>, value: Py<PyAny>) -> PyResult<()> {
        let vector = wheel_vector(py, &value, WheelVector::Position)?;
        WheelVector::Position.validate(&vector).map_err(PyValueError::new_err)?;
        self.native.position = vector;
        self.position = value;
        Ok(())
    }

    #[getter]
    fn orientation(&self, py: Python<'_>) -> Py<PyAny> {
        self.orientation.clone_ref(py)
    }

    #[setter]
    fn set_orientation(&mut self, py: Python<'_>, value: Py<PyAny>) -> PyResult<()> {
        let vector = wheel_vector(py, &value, WheelVector::Orientation)?;
        WheelVector::Orientation.validate(&vector).map_err(PyValueError::new_err)?;
        self.native.orientation = vector;
        self.orientation = value;
        Ok(())
    }

    #[getter]
    fn rotational_inertia(&self) -> f64 {
        self.rotational_inertia
    }

    #[setter]
    fn set_rotational_inertia(&mut self, value: f64) -> PyResult<()> {
        validate_wheel_limit(value, "rotational_inertia must be finite and positive")
            .map_err(PyValueError::new_err)?;
        self.rotational_inertia = value;
        self.native.rotational_inertia = value;
        Ok(())
    }

    #[getter]
    fn max_torque(&self) -> f64 {
        self.max_torque
    }

    #[setter]
    fn set_max_torque(&mut self, value: f64) -> PyResult<()> {
        validate_wheel_limit(value, "max_torque must be finite and positive")
            .map_err(PyValueError::new_err)?;
        self.max_torque = value;
        self.native.max_torque = value;
        Ok(())
    }

    #[getter]
    fn max_momentum(&self) -> f64 {
        self.max_momentum
    }

    #[setter]
    fn set_max_momentum(&mut self, value: f64) -> PyResult<()> {
        validate_wheel_limit(value, "max_momentum must be finite and positive")
            .map_err(PyValueError::new_err)?;
        self.max_momentum = value;
        self.native.max_momentum = value;
        Ok(())
    }

    #[getter]
    fn misalignment(&self, py: Python<'_>) -> Py<PyAny> {
        self.misalignment.clone_ref(py)
    }

    #[setter]
    fn set_misalignment(&mut self, py: Python<'_>, value: Py<PyAny>) -> PyResult<()> {
        let vector = wheel_vector(py, &value, WheelVector::Misalignment)?;
        WheelVector::Misalignment.validate(&vector).map_err(PyValueError::new_err)?;
        self.native.misalignment = vector;
        self.misalignment = value;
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
        self.native.noise = value;
        Ok(())
    }

    #[getter]
    fn bias(&self) -> f64 {
        self.bias
    }

    #[setter]
    fn set_bias(&mut self, value: f64) -> PyResult<()> {
        validate_wheel_scalar(value)?;
        self.bias = value;
        self.native.bias = value;
        Ok(())
    }

    #[getter]
    fn enabled(&self) -> bool {
        self.enabled
    }

    #[setter]
    fn set_enabled(&mut self, value: bool) {
        self.enabled = value;
        self.native.enabled = value;
    }
}

fn validate_wheel_scalar(value: f64) -> PyResult<()> {
    if value.is_finite() {
        Ok(())
    } else {
        Err(PyValueError::new_err(
            "reaction wheel values must be finite",
        ))
    }
}

/// Convert a flat, real wheel vector without flattening matrices or dropping
/// imaginary components. Keep conversion failures as the cause of a field error.
fn wheel_vector(py: Python<'_>, value: &Py<PyAny>, field: WheelVector) -> PyResult<Vec<f64>> {
    use pyo3::exceptions::{PyOverflowError, PyTypeError};

    let numpy = py.import("numpy")?;
    let conversion_error = |cause: PyErr| {
        if cause.is_instance_of::<PyValueError>(py)
            || cause.is_instance_of::<PyTypeError>(py)
            || cause.is_instance_of::<PyOverflowError>(py)
        {
            let error = PyValueError::new_err(field.error());
            error.set_cause(py, Some(cause));
            error
        } else {
            cause
        }
    };
    let array = numpy.call_method1("asarray", (value,)).map_err(conversion_error)?;
    let kind = array.getattr("dtype")?.getattr("kind")?.extract::<char>()?;
    if array.getattr("shape")?.extract::<Vec<usize>>()? != [3]
        || matches!(kind, 'c' | 'M' | 'm' | 'V')
    {
        return Err(PyValueError::new_err(field.error()));
    }
    // Object arrays can hide complex scalars from NumPy's dtype check.
    if kind == 'O' {
        for item in array.try_iter()? {
            if numpy
                .call_method1("iscomplexobj", (item?,))?
                .extract::<bool>()?
            {
                return Err(PyValueError::new_err(field.error()));
            }
        }
    }
    array
        .call_method1("astype", ("float64",))
        .map_err(conversion_error)?
        .call_method0("tolist")?
        .extract()
}

fn python_vector(py: Python<'_>, value: &Py<PyAny>) -> PyResult<Vec<f64>> {
    if value.bind(py).is_none() {
        return Ok(Vec::new());
    }
    let values: Vec<f64> = py
        .import("numpy")?
        .call_method1("asarray", (value,))?
        .call_method1("astype", ("float64",))?
        .call_method0("ravel")?
        .call_method0("tolist")?
        .extract()?;
    if values.iter().any(|value| !value.is_finite()) {
        return Err(PyValueError::new_err(
            "reaction wheel values must be finite",
        ));
    }
    Ok(values)
}

/// Return the unit spin axis in body axes for a wheel orientation. Raises ValueError for a zero or
/// non-finite vector.
#[pyfunction]
#[pyo3(name = "reaction_wheel_axis")]
fn reaction_wheel_axis_py(py: Python<'_>, orientation: Py<PyAny>) -> PyResult<[f64; 3]> {
    let message = "reaction wheel orientation must be a nonzero finite vector";
    let values: Vec<f64> = py
        .import("numpy")?
        .call_method1("asarray", (orientation,))?
        .call_method1("astype", ("float64",))?
        .call_method0("ravel")?
        .call_method0("tolist")?
        .extract()?;
    let axis: [f64; 3] = values.try_into().map_err(|_| PyValueError::new_err(message))?;
    reaction_wheel_axis(axis).map_err(PyValueError::new_err)
}
