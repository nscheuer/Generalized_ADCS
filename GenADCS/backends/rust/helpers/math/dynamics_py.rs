fn wheel_axes(
    py: Python<'_>,
    value: &Bound<'_, PyAny>,
    expected: usize,
) -> PyResult<Vec<[f64; 3]>> {
    let rows: Vec<Vec<f64>> = py
        .import("numpy")?
        .call_method1("asarray", (value,))?
        .call_method1("astype", ("float64",))?
        .call_method0("tolist")?
        .extract()?;
    if rows.len() != expected || rows.iter().any(|row| row.len() != 3) {
        return Err(PyValueError::new_err(
            "wheel_axes row count must match wheel vector size",
        ));
    }
    rows.into_iter()
        .map(|row| {
            row.try_into()
                .map_err(|_| PyValueError::new_err("wheel_axes must have three columns"))
        })
        .collect()
}

/// Return the rate of each wheel's spin momentum relative to the body (N m), the motor torque minus
/// the rotor inertia times the body angular acceleration along the spin axis. Motor torques are in
/// N m, the body angular acceleration in rad/s^2 in body axes, the spin axes are rows of an N x 3
/// matrix and the rotor inertias are positive, in kg m^2.
#[pyfunction]
fn relative_wheel_momentum_derivative(
    py: Python<'_>,
    motor_torque: &Bound<'_, PyAny>,
    angular_acceleration_b: &Bound<'_, PyAny>,
    wheel_axes_b: &Bound<'_, PyAny>,
    wheel_inertias: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    let torque = vals(py, motor_torque, "motor_torque")?;
    let alpha = fixed::<3>(py, angular_acceleration_b, "angular_acceleration_b")?;
    // tolist() alone would discard the width of an empty axes matrix.
    let matrix = py
        .import("numpy")?
        .call_method1("asarray", (wheel_axes_b, "float64"))?;
    if matrix.getattr("shape")?.extract::<(usize, usize)>().ok() != Some((torque.len(), 3)) {
        return Err(PyValueError::new_err(
            "expected one torque, axis and inertia per wheel",
        ));
    }
    let axes: Vec<[f64; 3]> = matrix.call_method0("tolist")?.extract()?;
    let inertias = vals(py, wheel_inertias, "wheel_inertias")?;
    pyvec(
        py,
        relative_wheel_momentum_derivative_native(&torque, alpha, &axes, &inertias)
            .map_err(PyValueError::new_err)?,
    )
}

/// Deprecated form of relative_wheel_momentum_derivative that assumes a rotor inertia of 1 kg m^2
/// and emits a DeprecationWarning. Returns the wheel torque (N m) minus the body angular
/// acceleration (rad/s^2) along each spin axis.
#[pyfunction]
fn wheel_momentum_derivative(
    py: Python<'_>,
    wheel_torque: &Bound<'_, PyAny>,
    angular_acceleration_b: &Bound<'_, PyAny>,
    wheel_axes_b: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    PyErr::warn(
        py,
        &py.get_type::<pyo3::exceptions::PyDeprecationWarning>(),
        c"wheel_momentum_derivative assumes unit rotor inertia. Use relative_wheel_momentum_derivative with wheel_inertias.",
        1,
    )?;
    let torque = vals(py, wheel_torque, "wheel_torque")?;
    let angular_acceleration_b = fixed::<3>(py, angular_acceleration_b, "angular_acceleration")?;
    let wheel_axes_b = wheel_axes(py, wheel_axes_b, torque.len())?;
    pyvec(
        py,
        wheel_momentum_derivative_native(&torque, angular_acceleration_b, &wheel_axes_b)
            .map_err(PyValueError::new_err)?,
    )
}

/// Return the body angular acceleration (rad/s^2) from Euler's equations for a rigid body. The
/// inputs are in body axes: angular velocity (rad/s), torque (N m) and the 3 x 3 inertia (kg m^2).
#[pyfunction]
fn rigid_body_angular_acceleration(
    py: Python<'_>,
    angular_velocity_b: &Bound<'_, PyAny>,
    torque_b: &Bound<'_, PyAny>,
    inertia_b: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    let angular_velocity_b = fixed::<3>(py, angular_velocity_b, "angular_velocity")?;
    let torque = fixed::<3>(py, torque_b, "torque")?;
    let inertia = mat3(py, inertia_b, "inertia")?;
    pyvec(
        py,
        rigid_body_angular_acceleration_native(angular_velocity_b, torque, inertia)
            .map_err(PyValueError::new_err)?,
    )
}

/// Return the body angular acceleration (rad/s^2) of a bus that carries reaction wheels. The inputs
/// are in body axes: angular velocity (rad/s), wheel momentum per wheel (N m s), wheel spin axes as
/// rows of an N x 3 matrix, torque on the bus (N m) and the 3 x 3 bus inertia (kg m^2).
#[pyfunction]
fn wheel_coupled_angular_acceleration(
    py: Python<'_>,
    angular_velocity_b: &Bound<'_, PyAny>,
    wheel_momentum: &Bound<'_, PyAny>,
    wheel_axes_b: &Bound<'_, PyAny>,
    torque_b: &Bound<'_, PyAny>,
    bus_inertia_b: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    let angular_velocity_b = fixed::<3>(py, angular_velocity_b, "angular_velocity")?;
    let momentum = vals(py, wheel_momentum, "wheel_momentum")?;
    let wheel_axes_b = wheel_axes(py, wheel_axes_b, momentum.len())?;
    let torque = fixed::<3>(py, torque_b, "torque")?;
    let inertia = mat3(py, bus_inertia_b, "bus_inertia")?;
    pyvec(
        py,
        wheel_coupled_angular_acceleration_native(
            angular_velocity_b,
            &momentum,
            &wheel_axes_b,
            torque,
            inertia,
        )
        .map_err(PyValueError::new_err)?,
    )
}
