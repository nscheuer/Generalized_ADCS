/// Thruster that applies a force along a direction fixed in the body.
///
/// Create a thruster at body-frame position (m). orientation is the nominal thrust direction in
/// body axes. thrust is the magnitude in N and isp the specific impulse in s. misalignment holds
/// small Euler angles (rx, ry, rz) in rad. bias is a constant thrust offset in N and noise a thrust
/// noise level in N. The thruster starts off unless enabled=True.
#[pyclass(name = "Thruster")]
pub struct Thruster {
    position: Py<PyAny>,
    orientation: Py<PyAny>,
    thrust: f64,
    isp: f64,
    misalignment: Py<PyAny>,
    noise: f64,
    bias: f64,
    #[pyo3(get, set)]
    enabled: bool,
    #[pyo3(get, set)]
    name: Option<String>,
    native: ThrusterData,
}

#[pymethods]
impl Thruster {
    #[new]
    #[pyo3(signature = (position, orientation, thrust, isp, misalignment=None, noise=0.0, bias=0.0, enabled=false, name=None))]
    fn new(
        py: Python<'_>,
        position: Py<PyAny>,
        orientation: Py<PyAny>,
        thrust: f64,
        isp: f64,
        misalignment: Option<Py<PyAny>>,
        noise: f64,
        bias: f64,
        enabled: bool,
        name: Option<String>,
    ) -> PyResult<Self> {
        let misalignment = match misalignment {
            Some(m) => m,
            None => (0.0, 0.0, 0.0).into_py_any(py)?,
        };
        let pos_vec = thruster_vec3(py, &position)?;
        let ori_vec = thruster_vec3(py, &orientation)?;
        let mis_vec = thruster_vec3(py, &misalignment)?;
        let native = ThrusterData::new(
            pos_vec,
            ori_vec,
            thrust,
            isp,
            mis_vec,
            noise,
            bias,
            enabled,
            name.clone(),
        )
        .map_err(PyValueError::new_err)?;
        Ok(Self {
            position,
            orientation,
            thrust,
            isp,
            misalignment,
            noise,
            bias,
            enabled,
            name,
            native,
        })
    }

    #[getter]
    fn position(&self, py: Python<'_>) -> Py<PyAny> {
        self.position.clone_ref(py)
    }

    #[setter]
    fn set_position(&mut self, py: Python<'_>, value: Py<PyAny>) -> PyResult<()> {
        self.native.position = thruster_vec3(py, &value)?;
        self.position = value;
        Ok(())
    }

    #[getter]
    fn orientation(&self, py: Python<'_>) -> Py<PyAny> {
        self.orientation.clone_ref(py)
    }

    #[setter]
    fn set_orientation(&mut self, py: Python<'_>, value: Py<PyAny>) -> PyResult<()> {
        let v = thruster_vec3(py, &value)?;
        if v[0] * v[0] + v[1] * v[1] + v[2] * v[2] <= 0.0 {
            return Err(PyValueError::new_err(
                "thruster orientation must be a nonzero finite vector",
            ));
        }
        self.native.orientation = v;
        self.orientation = value;
        Ok(())
    }

    #[getter]
    fn thrust(&self) -> f64 {
        self.thrust
    }

    #[setter]
    fn set_thrust(&mut self, value: f64) -> PyResult<()> {
        if !value.is_finite() || value < 0.0 {
            return Err(PyValueError::new_err(
                "thrust must be finite and nonnegative",
            ));
        }
        self.thrust = value;
        self.native.thrust = value;
        Ok(())
    }

    #[getter]
    fn isp(&self) -> f64 {
        self.isp
    }

    #[setter]
    fn set_isp(&mut self, value: f64) -> PyResult<()> {
        if !value.is_finite() || value <= 0.0 {
            return Err(PyValueError::new_err("isp must be finite and positive"));
        }
        self.isp = value;
        self.native.isp = value;
        Ok(())
    }

    #[getter]
    fn misalignment(&self, py: Python<'_>) -> Py<PyAny> {
        self.misalignment.clone_ref(py)
    }

    #[setter]
    fn set_misalignment(&mut self, py: Python<'_>, value: Py<PyAny>) -> PyResult<()> {
        self.native.misalignment = thruster_vec3(py, &value)?;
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
        if !value.is_finite() {
            return Err(PyValueError::new_err("bias must be finite"));
        }
        self.bias = value;
        self.native.bias = value;
        Ok(())
    }
}

fn thruster_vec3(py: Python<'_>, value: &Py<PyAny>) -> PyResult<[f64; 3]> {
    let values = python_vector(py, value)?;
    values
        .try_into()
        .map_err(|_| PyValueError::new_err("thruster vector must have 3 elements"))
}
