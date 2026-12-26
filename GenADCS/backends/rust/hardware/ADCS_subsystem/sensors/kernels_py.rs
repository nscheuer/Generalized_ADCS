use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyModule;

use super::kernels as k;

fn arr<const N: usize>(py: Python<'_>, value: &Bound<'_, PyAny>) -> PyResult<[f64; N]> {
    let values: Vec<f64> = py
        .import("numpy")?
        .call_method1("asarray", (value, "float64"))?
        .call_method0("ravel")?
        .extract()?;
    values
        .try_into()
        .map_err(|_| pyo3::exceptions::PyValueError::new_err(format!("expected {N} values")))
}
fn mat3(py: Python<'_>, value: &Bound<'_, PyAny>) -> PyResult<k::Mat3> {
    let rows: Vec<Vec<f64>> = py
        .import("numpy")?
        .call_method1("asarray", (value, "float64"))?
        .call_method0("tolist")?
        .extract()?;
    if rows.len() != 3 || rows.iter().any(|r| r.len() != 3) {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "expected a 3x3 matrix",
        ));
    }
    Ok(std::array::from_fn(|i| std::array::from_fn(|j| rows[i][j])))
}
fn mat2(py: Python<'_>, value: &Bound<'_, PyAny>) -> PyResult<k::Mat2> {
    let rows: Vec<Vec<f64>> = py
        .import("numpy")?
        .call_method1("asarray", (value, "float64"))?
        .call_method0("tolist")?
        .extract()?;
    if rows.len() != 2 || rows.iter().any(|r| r.len() != 2) {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "expected a 2x2 matrix",
        ));
    }
    Ok(std::array::from_fn(|i| std::array::from_fn(|j| rows[i][j])))
}
fn rows(py: Python<'_>, value: &Bound<'_, PyAny>) -> PyResult<Vec<Vec<f64>>> {
    py.import("numpy")?
        .call_method1("asarray", (value, "float64"))?
        .call_method0("tolist")?
        .extract()
}
fn out<'py>(py: Python<'py>, value: impl IntoPyObject<'py, Target = PyAny>) -> PyResult<Py<PyAny>> {
    Ok(py
        .import("numpy")?
        .call_method1("asarray", (value,))?
        .unbind())
}
// Direct callers of the bindings supply their own standard-normal draws.
// The sensor classes and simulation samplers manage their draws separately.
fn required_draw<'a>(
    draw: Option<&'a Bound<'a, PyAny>>,
    sensor: &str,
) -> PyResult<&'a Bound<'a, PyAny>> {
    draw.ok_or_else(|| {
        PyValueError::new_err(format!(
            "{sensor} requires noise_draw when noise is enabled"
        ))
    })
}

fn measurement_noise<T>(
    enabled: bool,
    draw: Option<&Bound<'_, PyAny>>,
    sensor: &str,
    parse: impl FnOnce(&Bound<'_, PyAny>) -> PyResult<T>,
) -> PyResult<k::MeasurementNoise<T>> {
    if enabled {
        Ok(k::MeasurementNoise::Draw(parse(required_draw(
            draw, sensor,
        )?)?))
    } else {
        Ok(k::MeasurementNoise::Off)
    }
}

/// Magnetometer or accelerometer reading in sensor axes from an inertial vector.
///
/// attitude is the scalar-first GCRF-to-body quaternion; orientation then misalignment map body
/// axes to sensor axes. The reading is the rotated vector, plus bias when with_bias, plus
/// noise_cholesky @ noise_draw when with_noise, clamped per axis to +/- saturation. noise_draw
/// holds three standard normals and is required when with_noise. Units follow the inputs.
#[pyfunction]
#[pyo3(signature=(vector,attitude,orientation,misalignment,bias,noise_cholesky,saturation,with_bias,with_noise,noise_draw=None))]
fn vector_measurement(
    py: Python<'_>,
    vector: &Bound<'_, PyAny>,
    attitude: &Bound<'_, PyAny>,
    orientation: &Bound<'_, PyAny>,
    misalignment: &Bound<'_, PyAny>,
    bias: &Bound<'_, PyAny>,
    noise_cholesky: &Bound<'_, PyAny>,
    saturation: f64,
    with_bias: bool,
    with_noise: bool,
    noise_draw: Option<&Bound<'_, PyAny>>,
) -> PyResult<Py<PyAny>> {
    let noise = measurement_noise(with_noise, noise_draw, "Magnetometer/Accelerometer", |x| {
        arr(py, x)
    })?;
    out(
        py,
        k::vector_measurement(
            arr(py, vector)?,
            arr(py, attitude)?,
            arr(py, orientation)?,
            arr(py, misalignment)?,
            arr(py, bias)?,
            mat3(py, noise_cholesky)?,
            saturation,
            with_bias,
            noise,
        ),
    )
}

/// Gyroscope reading in sensor axes from the body angular rate.
///
/// angular_velocity_body is in body axes (rad/s); orientation then misalignment map body axes to
/// sensor axes. The reading adds bias when with_bias and noise_cholesky @ noise_draw when
/// with_noise, then clamps per axis to +/- saturation. noise_draw holds three standard normals and
/// is required when with_noise.
#[pyfunction]
#[pyo3(signature=(angular_velocity_body,orientation,misalignment,bias,noise_cholesky,saturation,with_bias,with_noise,noise_draw=None))]
fn rate_measurement(
    py: Python<'_>,
    angular_velocity_body: &Bound<'_, PyAny>,
    orientation: &Bound<'_, PyAny>,
    misalignment: &Bound<'_, PyAny>,
    bias: &Bound<'_, PyAny>,
    noise_cholesky: &Bound<'_, PyAny>,
    saturation: f64,
    with_bias: bool,
    with_noise: bool,
    noise_draw: Option<&Bound<'_, PyAny>>,
) -> PyResult<Py<PyAny>> {
    let noise = measurement_noise(with_noise, noise_draw, "Gyroscope", |x| arr(py, x))?;
    out(
        py,
        k::rate_measurement(
            arr(py, angular_velocity_body)?,
            arr(py, orientation)?,
            arr(py, misalignment)?,
            arr(py, bias)?,
            mat3(py, noise_cholesky)?,
            saturation,
            with_bias,
            noise,
        ),
    )
}

/// Earthshine reading of one photodiode: the earthshine factor times its cosine to nadir.
///
/// The factor is albedo (earth_radius / |position|)^2 max(r_hat . s_hat, 0): a Lambertian Earth
/// seen as a point at the sub-satellite point (GenADCS 0.2.2; Bhanderi and Bak 2005 give the full
/// model), zero over the night side. sun_from_earth is the Sun position from the Earth's centre and
/// position the satellite position, both inertial (GCRF) in metres like earth_radius. attitude,
/// orientation, misalignment, normal and sensitivity are as in scalar_sun_measurement. No bias,
/// noise or clamp is applied.
#[pyfunction]
fn earthshine_measurement(
    py: Python<'_>,
    sun_from_earth: &Bound<'_, PyAny>,
    position: &Bound<'_, PyAny>,
    attitude: &Bound<'_, PyAny>,
    orientation: &Bound<'_, PyAny>,
    misalignment: &Bound<'_, PyAny>,
    normal: &Bound<'_, PyAny>,
    sensitivity: f64,
    albedo: f64,
    earth_radius: f64,
) -> PyResult<f64> {
    Ok(k::earthshine_measurement(
        arr(py, sun_from_earth)?,
        arr(py, position)?,
        arr(py, attitude)?,
        arr(py, orientation)?,
        arr(py, misalignment)?,
        arr(py, normal)?,
        sensitivity,
        albedo,
        earth_radius,
    ))
}
/// Coarse Sun photodiode reading: sensitivity times the cosine between normal and the Sun.
///
/// sun_inertial is the inertial (GCRF) Sun direction of any length and attitude the scalar-first
/// GCRF-to-body quaternion. normal is in sensor axes; orientation then misalignment map body axes
/// to sensor axes. The cosine is floored at zero. earthshine (from earthshine_measurement) is
/// added first, then bias when with_bias and noise_std * noise_draw when with_noise; the result
/// is clamped to [0, saturation]. noise_draw is one standard normal, a number or a one-element
/// array as in the Python kernel, and is required when with_noise.
#[pyfunction]
#[pyo3(signature=(sun_inertial,attitude,orientation,misalignment,normal,sensitivity,bias,noise_std,saturation,with_bias,with_noise,noise_draw=None,earthshine=0.0))]
fn scalar_sun_measurement(
    py: Python<'_>,
    sun_inertial: &Bound<'_, PyAny>,
    attitude: &Bound<'_, PyAny>,
    orientation: &Bound<'_, PyAny>,
    misalignment: &Bound<'_, PyAny>,
    normal: &Bound<'_, PyAny>,
    sensitivity: f64,
    bias: f64,
    noise_std: f64,
    saturation: f64,
    with_bias: bool,
    with_noise: bool,
    noise_draw: Option<&Bound<'_, PyAny>>,
    earthshine: f64,
) -> PyResult<f64> {
    let noise = measurement_noise(with_noise, noise_draw, "CoarseSunSensor", |x| {
        arr::<1>(py, x).map(|[draw]| draw).map_err(|_| {
            PyValueError::new_err("CoarseSunSensor noise_draw must hold one standard normal")
        })
    })?;
    Ok(k::scalar_sun_measurement_with_earthshine(
        arr(py, sun_inertial)?,
        arr(py, attitude)?,
        arr(py, orientation)?,
        arr(py, misalignment)?,
        arr(py, normal)?,
        sensitivity,
        bias,
        noise_std,
        saturation,
        with_bias,
        noise,
        earthshine,
    ))
}

/// Two angles (rad) of an inertial direction for a fine Sun or Earth sensor.
///
/// direction_inertial goes to sensor axes s by attitude (scalar-first, GCRF to body), then
/// orientation and misalignment; the angles are atan2(s_x, s_z) and atan2(s_y, s_z). bias (two
/// values, rad) is added when with_bias and noise_cholesky (2 x 2) @ noise_draw when with_noise.
/// noise_draw holds two standard normals and is required then. No field-of-view check or clamp.
#[pyfunction]
#[pyo3(signature=(direction_inertial,attitude,orientation,misalignment,bias,noise_cholesky,with_bias,with_noise,noise_draw=None))]
fn fine_direction_measurement(
    py: Python<'_>,
    direction_inertial: &Bound<'_, PyAny>,
    attitude: &Bound<'_, PyAny>,
    orientation: &Bound<'_, PyAny>,
    misalignment: &Bound<'_, PyAny>,
    bias: &Bound<'_, PyAny>,
    noise_cholesky: &Bound<'_, PyAny>,
    with_bias: bool,
    with_noise: bool,
    noise_draw: Option<&Bound<'_, PyAny>>,
) -> PyResult<Py<PyAny>> {
    let noise = measurement_noise(
        with_noise,
        noise_draw,
        "FineSunSensor/FineEarthSensor",
        |x| arr(py, x),
    )?;
    out(
        py,
        k::fine_direction_measurement(
            arr(py, direction_inertial)?,
            arr(py, attitude)?,
            arr(py, orientation)?,
            arr(py, misalignment)?,
            arr(py, bias)?,
            mat2(py, noise_cholesky)?,
            with_bias,
            noise,
        ),
    )
}

/// GNSS reading: the inertial position and velocity stacked as six values.
///
/// bias (six values) is added when with_bias. When with_noise the lower triangle of the 6 x 6
/// Cholesky factor noise_cholesky times noise_draw (six standard normals, required then) is added.
/// Units follow the inputs (m and m/s in GenADCS).
#[pyfunction]
#[pyo3(signature=(position_inertial,velocity_inertial,bias,noise_cholesky,with_bias,with_noise,noise_draw=None))]
fn gnss_measurement(
    py: Python<'_>,
    position_inertial: &Bound<'_, PyAny>,
    velocity_inertial: &Bound<'_, PyAny>,
    bias: &Bound<'_, PyAny>,
    noise_cholesky: &Bound<'_, PyAny>,
    with_bias: bool,
    with_noise: bool,
    noise_draw: Option<&Bound<'_, PyAny>>,
) -> PyResult<Py<PyAny>> {
    let noise = measurement_noise(with_noise, noise_draw, "GNSS", |x| {
        let draw: Vec<f64> = x.extract()?;
        draw.try_into()
            .map_err(|_| PyValueError::new_err("GNSS noise_draw must have six components"))
    })?;
    let mut chol = [[0.0; 6]; 6];
    if with_noise {
        let matrix = rows(py, noise_cholesky)?;
        if matrix.len() != 6 || matrix.iter().any(|r| r.len() != 6) {
            return Err(PyValueError::new_err(
                "GNSS noise_cholesky must be a 6x6 matrix",
            ));
        }
        for (dst, src) in chol.iter_mut().zip(matrix) {
            dst.copy_from_slice(&src);
        }
    }
    out(
        py,
        k::gnss_measurement(
            arr(py, position_inertial)?,
            arr(py, velocity_inertial)?,
            py.import("numpy")?
                .call_method1("asarray", (bias, "float64"))?
                .call_method0("ravel")?
                .extract()?,
            chol,
            with_bias,
            noise,
        ),
    )
}

/// Star tracker reading: the scalar-first GCRF-to-sensor quaternion.
///
/// It is misalignment * orientation * attitude (Hamilton products, normalized), with attitude the
/// GCRF-to-body quaternion. When with_noise, the small rotation of
/// small_rotation_noise_quaternion_from_cholesky is applied on the left, in sensor axes.
#[pyfunction]
#[pyo3(signature=(attitude,orientation,misalignment,noise_cholesky,with_noise,noise_draw=None))]
fn star_tracker_measurement(
    py: Python<'_>,
    attitude: &Bound<'_, PyAny>,
    orientation: &Bound<'_, PyAny>,
    misalignment: &Bound<'_, PyAny>,
    noise_cholesky: &Bound<'_, PyAny>,
    with_noise: bool,
    noise_draw: Option<&Bound<'_, PyAny>>,
) -> PyResult<Py<PyAny>> {
    let noise = measurement_noise(with_noise, noise_draw, "AutonomousStarTracker", |x| {
        arr(py, x)
    })?;
    out(
        py,
        k::star_tracker_measurement(
            arr(py, attitude)?,
            arr(py, orientation)?,
            arr(py, misalignment)?,
            mat3(py, noise_cholesky)?,
            noise,
        ),
    )
}

/// Small-rotation noise quaternion: [1, eta / 2] normalized, scalar first.
///
/// eta = noise_cholesky @ noise_draw is a rotation vector in rad. noise_draw holds three standard
/// normals and is required.
#[pyfunction]
#[pyo3(signature=(noise_cholesky,noise_draw=None))]
fn small_rotation_noise_quaternion_from_cholesky(
    py: Python<'_>,
    noise_cholesky: &Bound<'_, PyAny>,
    noise_draw: Option<&Bound<'_, PyAny>>,
) -> PyResult<Py<PyAny>> {
    let draw = required_draw(noise_draw, "AutonomousStarTracker rotation noise")?;
    out(
        py,
        k::small_rotation_noise_quaternion_from_cholesky(mat3(py, noise_cholesky)?, arr(py, draw)?),
    )
}

/// Rotation-vector residual (rad) between two scalar-first quaternions.
///
/// Returns 2 vec(q) for q = measured_attitude * conj(estimated_attitude), with the sign chosen so
/// the scalar part is non-negative. The small rotation is expressed in the frame the two
/// quaternions map into.
#[pyfunction]
fn star_tracker_residual(
    py: Python<'_>,
    measured_attitude: &Bound<'_, PyAny>,
    estimated_attitude: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    out(
        py,
        k::star_tracker_residual(arr(py, measured_attitude)?, arr(py, estimated_attitude)?),
    )
}
/// Jacobian of the star tracker residual with respect to an MRP attitude error.
///
/// For p = delta_mrp it is 4 / (1 + |p|^2)^2 ((1 + |p|^2) I - 2 p p^T), the derivative of
/// 2 vec(q(p)).
#[pyfunction]
fn star_tracker_mrp_jacobian(py: Python<'_>, delta_mrp: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    out(py, k::star_tracker_mrp_jacobian(arr(py, delta_mrp)?))
}
/// Attitude information M^T C^-1 M (1/rad^2, body axes) of one star tracker reading.
///
/// M is the body-to-sensor rotation of orientation then misalignment and C = noise_covariance, the
/// 3 x 3 sensor-axis covariance in rad^2.
#[pyfunction]
fn star_tracker_information(
    py: Python<'_>,
    noise_covariance: &Bound<'_, PyAny>,
    orientation: &Bound<'_, PyAny>,
    misalignment: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    out(
        py,
        k::star_tracker_information(
            mat3(py, noise_covariance)?,
            arr(py, orientation)?,
            arr(py, misalignment)?,
        ),
    )
}
/// Attitude information H^T C^-1 H (body axes) of one magnetometer reading.
///
/// field_inertial (T, GCRF) maps to f in sensor axes. H = [f]x M and
/// C = noise_covariance + M R field_covariance R^T M^T, where R is the rotation of attitude
/// (scalar-first, GCRF to body) and M the body-to-sensor rotation of orientation then
/// misalignment.
#[pyfunction]
fn magnetometer_information(
    py: Python<'_>,
    field_inertial: &Bound<'_, PyAny>,
    attitude: &Bound<'_, PyAny>,
    orientation: &Bound<'_, PyAny>,
    misalignment: &Bound<'_, PyAny>,
    noise_covariance: &Bound<'_, PyAny>,
    field_covariance: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    out(
        py,
        k::magnetometer_information(
            arr(py, field_inertial)?,
            arr(py, attitude)?,
            arr(py, orientation)?,
            arr(py, misalignment)?,
            mat3(py, noise_covariance)?,
            mat3(py, field_covariance)?,
        ),
    )
}
/// Whether a coarse Sun sensor sees the Sun.
///
/// True when enabled and sun_visible, sun_inertial is nonzero and the Sun lies within
/// fov_half_angle (rad) of normal. normal is in sensor axes and attitude is the scalar-first
/// GCRF-to-body quaternion.
#[pyfunction]
fn coarse_sun_available(
    py: Python<'_>,
    sun_inertial: &Bound<'_, PyAny>,
    attitude: &Bound<'_, PyAny>,
    orientation: &Bound<'_, PyAny>,
    misalignment: &Bound<'_, PyAny>,
    normal: &Bound<'_, PyAny>,
    fov_half_angle: f64,
    enabled: bool,
    sun_visible: bool,
) -> PyResult<bool> {
    Ok(k::coarse_sun_available(
        arr(py, sun_inertial)?,
        arr(py, attitude)?,
        arr(py, orientation)?,
        arr(py, misalignment)?,
        arr(py, normal)?,
        fov_half_angle,
        enabled,
        sun_visible,
    ))
}
/// Attitude information (body axes) of one coarse Sun reading.
///
/// It is (sensitivity^2 / noise_variance) d d^T with d = n x s, where n is normal and s the unit
/// Sun direction, both in body axes. Zero for a zero sun_inertial; the field of view and the cosine
/// floor are not checked.
#[pyfunction]
fn coarse_sun_information(
    py: Python<'_>,
    sun_inertial: &Bound<'_, PyAny>,
    attitude: &Bound<'_, PyAny>,
    orientation: &Bound<'_, PyAny>,
    misalignment: &Bound<'_, PyAny>,
    normal: &Bound<'_, PyAny>,
    sensitivity: f64,
    noise_variance: f64,
) -> PyResult<Py<PyAny>> {
    out(
        py,
        k::coarse_sun_information(
            arr(py, sun_inertial)?,
            arr(py, attitude)?,
            arr(py, orientation)?,
            arr(py, misalignment)?,
            arr(py, normal)?,
            sensitivity,
            noise_variance,
        ),
    )
}
/// Whether a fine Sun or Earth sensor sees direction_inertial.
///
/// True when enabled and visible and both angles of fine_direction_measurement are within
/// fov_half_angles (two values, rad) in magnitude.
#[pyfunction]
fn fine_direction_available(
    py: Python<'_>,
    direction_inertial: &Bound<'_, PyAny>,
    attitude: &Bound<'_, PyAny>,
    orientation: &Bound<'_, PyAny>,
    misalignment: &Bound<'_, PyAny>,
    fov_half_angles: &Bound<'_, PyAny>,
    enabled: bool,
    visible: bool,
) -> PyResult<bool> {
    Ok(k::fine_direction_available(
        arr(py, direction_inertial)?,
        arr(py, attitude)?,
        arr(py, orientation)?,
        arr(py, misalignment)?,
        arr(py, fov_half_angles)?,
        enabled,
        visible,
    ))
}

pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(vector_measurement, module)?)?;
    module.add_function(wrap_pyfunction!(rate_measurement, module)?)?;
    module.add_function(wrap_pyfunction!(scalar_sun_measurement, module)?)?;
    module.add_function(wrap_pyfunction!(earthshine_measurement, module)?)?;
    module.add_function(wrap_pyfunction!(fine_direction_measurement, module)?)?;
    module.add_function(wrap_pyfunction!(gnss_measurement, module)?)?;
    module.add_function(wrap_pyfunction!(star_tracker_measurement, module)?)?;
    module.add_function(wrap_pyfunction!(
        small_rotation_noise_quaternion_from_cholesky,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(star_tracker_residual, module)?)?;
    module.add_function(wrap_pyfunction!(star_tracker_mrp_jacobian, module)?)?;
    module.add_function(wrap_pyfunction!(star_tracker_information, module)?)?;
    module.add_function(wrap_pyfunction!(magnetometer_information, module)?)?;
    module.add_function(wrap_pyfunction!(coarse_sun_available, module)?)?;
    module.add_function(wrap_pyfunction!(coarse_sun_information, module)?)?;
    module.add_function(wrap_pyfunction!(fine_direction_available, module)?)?;
    Ok(())
}
