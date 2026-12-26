/// Rotation stored as modified Rodrigues parameters, v / (1 + w) for the unit scalar-first Hamilton
/// quaternion (w, v) with w >= 0. As an attitude it maps GCRF to body axes.
///
/// Create the parameters from a finite 3-vector (zero by default). A vector with norm above 1 is
/// replaced by its shadow set.
// Named like the Python and C++ MRP types.
#[allow(clippy::upper_case_acronyms)]
#[pyclass(name = "Modified_Rodriguez_Parameters")]
struct MRP {
    p: [f64; 3],
}
#[pymethods]
impl MRP {
    #[new]
    #[pyo3(signature=(values=None))]
    fn new(py: Python<'_>, values: Option<&Bound<'_, PyAny>>) -> PyResult<Self> {
        let mut p = if let Some(v) = values {
            fixed::<3>(py, v, "rotation parameters")?
        } else {
            [0.; 3]
        };
        let n = dot(&p, &p);
        if n > 1.0 {
            p = p.map(|v| -v / n)
        }
        Ok(Self { p })
    }
    /// Return the identity rotation.
    #[staticmethod]
    fn identity() -> Self {
        Self { p: [0.; 3] }
    }
    /// Create the rotation from a Quaternion object.
    #[staticmethod]
    fn from_quaternion(py: Python<'_>, quaternion: &Bound<'_, PyAny>) -> PyResult<Self> {
        let quaternion = pyvec(py, quatarg(py, quaternion)?)?;
        let p = quaternion_to_mrp(py, quaternion.bind(py))?;
        Self::new(py, Some(p.bind(py)))
    }
    /// Create the rotation from the four components (w, x, y, z) of a scalar-first Hamilton
    /// quaternion.
    #[staticmethod]
    fn from_quaternion_array(py: Python<'_>, quaternion: &Bound<'_, PyAny>) -> PyResult<Self> {
        let p = quaternion_to_mrp(py, quaternion)?;
        Self::new(py, Some(p.bind(py)))
    }
    /// Create the rotation by angle (rad) about axis, a nonzero 3-vector of any length.
    #[staticmethod]
    fn from_axis_angle(py: Python<'_>, axis: &Bound<'_, PyAny>, angle: f64) -> PyResult<Self> {
        let q = _axis_angle_to_quaternion(py, axis, angle)?;
        Self::from_quaternion(py, q.bind(py))
    }
    /// Create the rotation from a rotation vector, the rotation axis scaled by the angle in rad.
    #[staticmethod]
    fn from_rotation_vector(py: Python<'_>, rotation_vector: &Bound<'_, PyAny>) -> PyResult<Self> {
        let q = rotation_vector_to_quaternion(py, rotation_vector)?;
        Self::from_quaternion(py, q.bind(py))
    }
    /// Create the rotation from a 3 x 3 direction cosine matrix. Raises ValueError unless the
    /// matrix is a proper rotation (orthonormal with determinant +1).
    #[staticmethod]
    fn from_dcm(py: Python<'_>, matrix: &Bound<'_, PyAny>) -> PyResult<Self> {
        let q = Quaternion::from_dcm(py, matrix)?;
        Self::from_quaternion(py, q.into_py_any(py)?.bind(py))
    }
    /// Return the shadow set -p / (p . p), which describes the same rotation. Raises ValueError for
    /// the identity.
    fn switch_shadow_set(&self) -> PyResult<Self> {
        let n = dot(&self.p, &self.p);
        if n == 0. {
            return Err(PyValueError::new_err(
                "the identity MRP has no finite shadow set",
            ));
        }
        Ok(Self {
            p: self.p.map(|v| -v / n),
        })
    }
    #[getter]
    fn components(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        pyvec(py, self.p)
    }
    #[getter]
    fn hamilton_components(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        mrp_to_quaternion(py, pyvec(py, self.p)?.bind(py))
    }
    #[getter]
    fn norm(&self) -> f64 {
        dot(&self.p, &self.p).sqrt()
    }
    /// Return the three parameters as an array.
    fn as_vector(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        pyvec(py, self.p)
    }
    /// Return the rotation as a Quaternion object.
    fn to_quaternion(&self, py: Python<'_>) -> PyResult<Quaternion> {
        Quaternion::new(
            py,
            Some(mrp_to_quaternion(py, pyvec(py, self.p)?.bind(py))?.bind(py)),
            "Hamilton",
        )
    }
    /// Return the 3 x 3 direction cosine matrix R as an array. For an attitude, v_body = R v_gcrf.
    fn to_dcm(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.to_quaternion(py)?.to_dcm(py)
    }
    /// Rotate a 3-vector by this rotation and return R v. For an attitude this maps GCRF
    /// coordinates into body axes.
    fn rotate(&self, py: Python<'_>, vector_i: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        self.to_quaternion(py)?.rotate(py, vector_i)
    }
    /// Map a 3-vector from inertial (GCRF) coordinates into body axes, v_body = R v_inertial. Same
    /// as rotate.
    fn inertial_to_body(&self, py: Python<'_>, vector_i: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        self.rotate(py, vector_i)
    }
    /// Map a 3-vector from body axes into inertial (GCRF) coordinates with the inverse rotation.
    fn body_to_inertial(&self, py: Python<'_>, vector_b: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        self.to_quaternion(py)?.body_to_inertial(py, vector_b)
    }
    /// Return a copy in the primary set (norm at most 1).
    fn normalized(&self) -> Self {
        let n = dot(&self.p, &self.p);
        Self {
            p: if n > 1.0 {
                self.p.map(|v| -v / n)
            } else {
                self.p
            },
        }
    }
    /// Return the inverse rotation.
    fn conjugate(&self, py: Python<'_>) -> PyResult<Self> {
        Self::from_quaternion(
            py,
            self.to_quaternion(py)?
                .conjugate()
                .into_py_any(py)?
                .bind(py),
        )
    }
    /// Return the inverse rotation.
    fn inverse(&self, py: Python<'_>) -> PyResult<Self> {
        self.conjugate(py)
    }
    /// Return the product self times other, which applies other first and then self.
    fn multiply(&self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        let a = self.to_quaternion(py)?;
        let b = Quaternion::new(
            py,
            Some(pyvec(py, quatarg(py, other)?)?.bind(py)),
            "Hamilton",
        )?;
        Self::from_quaternion(
            py,
            a.multiply(py, b.into_py_any(py)?.bind(py))?
                .into_py_any(py)?
                .bind(py),
        )
    }
    /// Return this rotation times the inverse of reference, the rotation from reference to this
    /// one.
    fn relative_to(&self, py: Python<'_>, reference: &Bound<'_, PyAny>) -> PyResult<Self> {
        let a = self.to_quaternion(py)?;
        let b = Quaternion::new(
            py,
            Some(pyvec(py, quatarg(py, reference)?)?.bind(py)),
            "Hamilton",
        )?;
        Self::from_quaternion(
            py,
            a.relative_to(py, b.into_py_any(py)?.bind(py))?
                .into_py_any(py)?
                .bind(py),
        )
    }
    fn __mul__(&self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        self.multiply(py, other)
    }
    #[pyo3(signature=(dtype=None))]
    fn __array__(&self, py: Python<'_>, dtype: Option<&Bound<'_, PyAny>>) -> PyResult<Py<PyAny>> {
        let a = pyvec(py, self.p)?;
        let n = py.import("numpy")?;
        let out = if let Some(d) = dtype {
            n.call_method1("asarray", (a, d))?
        } else {
            n.call_method1("asarray", (a,))?
        };
        Ok(out.call_method0("copy")?.into())
    }
}
