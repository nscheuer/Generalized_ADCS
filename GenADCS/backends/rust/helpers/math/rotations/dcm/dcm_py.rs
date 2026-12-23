fn dcmarg(py: Python<'_>, x: &Bound<'_, PyAny>) -> PyResult<M> {
    if x.hasattr("as_matrix")? {
        mat3(py, &x.call_method0("as_matrix")?, "DCM")
    } else {
        mat3(py, x, "DCM")
    }
}
/// Rotation stored as a 3 x 3 direction cosine matrix R. As an attitude it maps GCRF to body axes,
/// v_body = R v_gcrf.
///
/// Create a DCM from a 3 x 3 matrix (identity by default). Raises ValueError unless the matrix is a
/// proper rotation (orthonormal with determinant +1).
// The Python class is named DCM.
#[allow(clippy::upper_case_acronyms)]
#[pyclass]
struct DCM {
    m: M,
}
#[pymethods]
impl DCM {
    #[new]
    #[pyo3(signature=(matrix=None))]
    fn new(py: Python<'_>, matrix: Option<&Bound<'_, PyAny>>) -> PyResult<Self> {
        let m = if let Some(v) = matrix {
            mat3(py, v, "DCM")?
        } else {
            dcm_identity_native()
        };
        if !dcm_is_proper_native(m) {
            return Err(PyValueError::new_err(
                "DCM must be a proper rotation matrix",
            ));
        }
        Ok(Self { m })
    }
    /// Return the identity rotation.
    #[staticmethod]
    fn identity() -> Self {
        Self { m: dcm_identity_native() }
    }
    /// Create the rotation by angle (rad) about axis, a nonzero 3-vector of any length.
    #[staticmethod]
    fn from_axis_angle(py: Python<'_>, axis: &Bound<'_, PyAny>, angle: f64) -> PyResult<Self> {
        let m = axis_angle_to_dcm(py, axis, angle)?;
        Self::new(py, Some(m.bind(py)))
    }
    /// Create the rotation from a rotation vector, the rotation axis scaled by the angle in rad.
    #[staticmethod]
    fn from_rotation_vector(py: Python<'_>, rotation_vector: &Bound<'_, PyAny>) -> PyResult<Self> {
        let q = rotation_vector_to_quaternion(py, rotation_vector)?;
        let m = _quaternion_to_dcm(py, q.bind(py))?;
        Self::new(py, Some(m.bind(py)))
    }
    /// Create the rotation from a Quaternion object.
    #[staticmethod]
    fn from_quaternion(py: Python<'_>, quaternion: &Bound<'_, PyAny>) -> PyResult<Self> {
        let quaternion = quatarg(py, quaternion)?;
        Self {
            m: qdcm(quaternion),
        }
        .validate()
    }
    /// Create the rotation from a 3 x 3 direction cosine matrix. Raises ValueError unless the
    /// matrix is a proper rotation (orthonormal with determinant +1).
    #[staticmethod]
    fn from_dcm(py: Python<'_>, matrix: &Bound<'_, PyAny>) -> PyResult<Self> {
        Self::new(py, Some(matrix))
    }
    #[getter]
    fn components(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        Ok(pymat(py, &self.m))
    }
    #[getter]
    fn hamilton_components(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        _dcm_to_quaternion(py, pymat(py, &self.m).bind(py))
    }
    #[getter]
    fn norm(&self) -> f64 {
        dcm_orthogonality_error_native(self.m)
    }
    #[getter]
    fn orthogonality_error(&self) -> f64 {
        dcm_orthogonality_error_native(self.m)
    }
    /// Return the 3 x 3 matrix as an array.
    fn as_matrix(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        Ok(pymat(py, &self.m))
    }
    /// Return the 3 x 3 matrix as an array.
    fn to_dcm(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        Ok(pymat(py, &self.m))
    }
    /// Return the rotation as a Quaternion object.
    fn to_quaternion(&self, py: Python<'_>) -> PyResult<Quaternion> {
        let q = _dcm_to_quaternion(py, pymat(py, &self.m).bind(py))?;
        Quaternion::new(py, Some(q.bind(py)), "Hamilton")
    }
    /// Return a copy with re-orthonormalized columns (Gram-Schmidt, keeping the direction of the
    /// first column).
    fn normalized(&self, py: Python<'_>) -> PyResult<Self> {
        let m = normalize_dcm(py, pymat(py, &self.m).bind(py))?;
        Self::new(py, Some(m.bind(py)))
    }
    /// Return the inverse rotation.
    fn inverse(&self) -> Self {
        Self { m: dcm_inverse_native(self.m) }
    }
    /// Return the inverse rotation.
    fn conjugate(&self) -> Self {
        self.inverse()
    }
    /// Return the product self times other, which applies other first and then self.
    fn multiply(&self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        let b = dcmarg(py, other)?;
        Self { m: dcm_multiply_native(self.m, b) }.validate()
    }
    fn __mul__(&self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        self.multiply(py, other)
    }
    /// Rotate a 3-vector by this rotation and return R v. For an attitude this maps GCRF
    /// coordinates into body axes.
    fn rotate(&self, py: Python<'_>, vector_i: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        pyvec(
            py,
            dcm_rotate_native(self.m, fixed(py, vector_i, "vector")?),
        )
    }
    /// Map a 3-vector from inertial (GCRF) coordinates into body axes, v_body = R v_inertial. Same
    /// as rotate.
    fn inertial_to_body(&self, py: Python<'_>, vector_i: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        self.rotate(py, vector_i)
    }
    /// Map a 3-vector from body axes into inertial (GCRF) coordinates with the inverse rotation.
    fn body_to_inertial(&self, py: Python<'_>, vector_b: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        pyvec(
            py,
            dcm_rotate_native(dcm_inverse_native(self.m), fixed(py, vector_b, "vector")?),
        )
    }
    /// Return this rotation times the inverse of reference, the rotation from reference to this
    /// one.
    fn relative_to(&self, py: Python<'_>, reference: &Bound<'_, PyAny>) -> PyResult<Self> {
        Self {
            m: dcm_relative_native(self.m, dcmarg(py, reference)?),
        }
        .validate()
    }
    #[pyo3(signature=(dtype=None))]
    fn __array__(&self, py: Python<'_>, dtype: Option<&Bound<'_, PyAny>>) -> PyResult<Py<PyAny>> {
        let a = pymat(py, &self.m);
        let np = py.import("numpy")?;
        let out = if let Some(d) = dtype {
            np.call_method1("asarray", (a, d))?
        } else {
            np.call_method1("asarray", (a,))?
        };
        Ok(out.call_method0("copy")?.into())
    }
}
impl DCM {
    fn validate(self) -> PyResult<Self> {
        if dcm_is_proper_native(self.m) {
            Ok(self)
        } else {
            Err(PyValueError::new_err(
                "DCM must be a proper rotation matrix",
            ))
        }
    }
}
