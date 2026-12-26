/// Rotation stored as a unit scalar-first Hamilton quaternion (w, x, y, z). As an attitude it maps
/// GCRF to body axes, v_body = R(q) v_gcrf.
///
/// Create a quaternion from four finite values (identity by default) and normalize it. convention
/// is Hamilton (scalar-first, the default) or JPL (scalar-last x, y, z, w, stored as the Hamilton
/// quaternion w, -x, -y, -z).
#[pyclass]
struct Quaternion {
    q: [f64; 4],
    convention: String,
}
#[pymethods]
impl Quaternion {
    #[new]
    #[pyo3(signature=(values=None, convention="Hamilton"))]
    fn new(py: Python<'_>, values: Option<&Bound<'_, PyAny>>, convention: &str) -> PyResult<Self> {
        let name = convention.to_lowercase();
        let input = match values {
            Some(x) => fixed::<4>(py, x, "quaternion")?,
            None => [1., 0., 0., 0.],
        };
        let (q, stored) = match name.as_str() {
            "hamilton" | "h" => (qnormalize(input)?, "Hamilton"),
            "jpl" | "j" => (
                qnormalize([input[3], -input[0], -input[1], -input[2]])?,
                "JPL",
            ),
            _ => {
                return Err(PyValueError::new_err(
                    "convention must be 'Hamilton' or 'JPL'",
                ))
            }
        };
        Ok(Self {
            q,
            convention: stored.into(),
        })
    }
    /// Return the identity rotation.
    #[staticmethod]
    fn identity() -> Self {
        Self {
            q: [1., 0., 0., 0.],
            convention: "Hamilton".into(),
        }
    }
    /// Create the rotation by angle (rad) about axis, a nonzero 3-vector of any length.
    #[staticmethod]
    fn from_axis_angle(py: Python<'_>, axis: &Bound<'_, PyAny>, angle: f64) -> PyResult<Self> {
        let q = _axis_angle_to_quaternion(py, axis, angle)?;
        Self::new(py, Some(q.bind(py)), "Hamilton")
    }
    /// Create the rotation from a rotation vector, the rotation axis scaled by the angle in rad.
    #[staticmethod]
    fn from_rotation_vector(py: Python<'_>, rotation_vector: &Bound<'_, PyAny>) -> PyResult<Self> {
        let q = rotation_vector_to_quaternion(py, rotation_vector)?;
        Self::new(py, Some(q.bind(py)), "Hamilton")
    }
    /// Create the rotation from a 3 x 3 direction cosine matrix. Raises ValueError unless the
    /// matrix is a proper rotation (orthonormal with determinant +1).
    #[staticmethod]
    fn from_dcm(py: Python<'_>, matrix: &Bound<'_, PyAny>) -> PyResult<Self> {
        let a = mat3(py, matrix, "matrix")?;
        if !proper_dcm(a) {
            return Err(PyValueError::new_err(
                "matrix must be a proper rotation matrix",
            ));
        }
        let q = _dcm_to_quaternion(py, matrix)?;
        Self::new(py, Some(q.bind(py)), "Hamilton")
    }
    #[getter]
    fn components(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        pyvec(
            py,
            if self.convention == "JPL" {
                [-self.q[1], -self.q[2], -self.q[3], self.q[0]]
            } else {
                self.q
            },
        )
    }
    #[getter]
    fn hamilton_components(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        pyvec(py, self.q)
    }
    #[getter]
    fn convention(&self) -> String {
        self.convention.clone()
    }
    #[getter]
    fn norm(&self) -> f64 {
        qnorm(self.q)
    }
    /// Return the four components in the named convention. Hamilton gives (w, x, y, z) and JPL
    /// gives (-x, -y, -z, w) of the stored Hamilton quaternion.
    #[pyo3(signature=(convention="Hamilton"))]
    fn as_convention(&self, py: Python<'_>, convention: &str) -> PyResult<Py<PyAny>> {
        let k = convention.to_lowercase();
        match k.as_str() {
            "hamilton" | "h" => pyvec(py, self.q),
            "jpl" | "j" => pyvec(py, [-self.q[1], -self.q[2], -self.q[3], self.q[0]]),
            _ => Err(PyValueError::new_err(
                "convention must be 'Hamilton' or 'JPL'",
            )),
        }
    }
    /// Return a Quaternion for the same rotation whose components property uses the named
    /// convention (Hamilton or JPL).
    #[pyo3(signature=(convention="Hamilton"))]
    fn to_convention(&self, py: Python<'_>, convention: &str) -> PyResult<Self> {
        let v = self.as_convention(py, convention)?;
        Self::new(py, Some(v.bind(py)), convention)
    }
    /// Return a copy with unit norm.
    fn normalized(&self) -> Self {
        Self {
            q: self.q,
            convention: "Hamilton".into(),
        }
    }
    /// Return the conjugate (w, -x, -y, -z), which is the inverse rotation.
    fn conjugate(&self) -> Self {
        Self {
            q: qconj(self.q),
            convention: "Hamilton".into(),
        }
    }
    /// Return the inverse rotation.
    fn inverse(&self) -> PyResult<Self> {
        Ok(Self {
            q: qinv(self.q)?,
            convention: "Hamilton".into(),
        })
    }
    /// Return the product self times other, which applies other first and then self.
    fn multiply(&self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(Self {
            q: qmul(self.q, quatarg(py, other)?),
            convention: "Hamilton".into(),
        })
    }
    fn __mul__(&self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        self.multiply(py, other)
    }
    /// Rotate a 3-vector by this rotation and return R v. For an attitude this maps GCRF
    /// coordinates into body axes.
    fn rotate(&self, py: Python<'_>, vector_i: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        pyvec(py, qrotate(self.q, fixed(py, vector_i, "vector")?))
    }
    /// Map a 3-vector from inertial (GCRF) coordinates into body axes, v_body = R v_inertial. Same
    /// as rotate.
    fn inertial_to_body(&self, py: Python<'_>, vector_i: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        self.rotate(py, vector_i)
    }
    /// Map a 3-vector from body axes into inertial (GCRF) coordinates with the inverse rotation.
    fn body_to_inertial(&self, py: Python<'_>, vector_b: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        pyvec(py, qrotate(qconj(self.q), fixed(py, vector_b, "vector")?))
    }
    /// Return the 3 x 3 direction cosine matrix R as an array. For an attitude, v_body = R v_gcrf.
    fn to_dcm(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        Ok(pymat(py, &qdcm(self.q)))
    }
    /// Return this rotation times the inverse of reference, the rotation from reference to this
    /// one.
    fn relative_to(&self, py: Python<'_>, reference: &Bound<'_, PyAny>) -> PyResult<Self> {
        let r = quatarg(py, reference)?;
        let mut q = qnormalize(qmul(self.q, qinv(r)?))?;
        if q[0] < 0. {
            q = q.map(|v| -v)
        }
        Ok(Self {
            q,
            convention: "Hamilton".into(),
        })
    }
    #[pyo3(signature=(dtype=None))]
    fn __array__(&self, py: Python<'_>, dtype: Option<&Bound<'_, PyAny>>) -> PyResult<Py<PyAny>> {
        let a = pyvec(py, self.q)?;
        let np = py.import("numpy")?;
        let out = if let Some(d) = dtype {
            np.call_method1("asarray", (a, d))?
        } else {
            np.call_method1("asarray", (a,))?
        };
        Ok(out.call_method0("copy")?.into())
    }
    fn __repr__(&self) -> String {
        format!(
            "Quaternion({:?}, convention='Hamilton', frame='q_B<-I')",
            self.q
        )
    }
}
