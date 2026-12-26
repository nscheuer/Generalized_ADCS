use super::{derivative_vec, project_wheel_momentum, BodyDisturbances, Runtime};
use crate::runtime_codes::{
    ATMOSPHERE_NONE, ATMOSPHERE_NRLMSISE00, ATMOSPHERE_SMAD, MAGNETIC_CHAOS8, MAGNETIC_IGRF14,
    MAGNETIC_WMM,
};
use numpy::ToPyArray;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

pub(super) fn numbers(py: Python<'_>, value: &Bound<'_, PyAny>) -> PyResult<Vec<f64>> {
    let values: Vec<f64> = py
        .import("numpy")?
        .call_method1("asarray", (value,))?
        .call_method1("astype", ("float64",))?
        .call_method0("tolist")?
        .extract()?;
    if values.iter().any(|value| !value.is_finite()) {
        return Err(PyValueError::new_err("values must be finite"));
    }
    Ok(values)
}

fn matrix3(py: Python<'_>, value: &Bound<'_, PyAny>) -> PyResult<[[f64; 3]; 3]> {
    let rows: Vec<Vec<f64>> = py
        .import("numpy")?
        .call_method1("asarray", (value,))?
        .call_method1("astype", ("float64",))?
        .call_method0("tolist")?
        .extract()?;
    if rows.len() != 3
        || rows
            .iter()
            .any(|row| row.len() != 3 || row.iter().any(|value| !value.is_finite()))
    {
        return Err(PyValueError::new_err("matrix must be a finite 3x3 matrix"));
    }
    Ok([
        rows[0].clone().try_into().unwrap(),
        rows[1].clone().try_into().unwrap(),
        rows[2].clone().try_into().unwrap(),
    ])
}

fn rows3(py: Python<'_>, value: &Bound<'_, PyAny>) -> PyResult<Vec<[f64; 3]>> {
    let rows: Vec<Vec<f64>> = py
        .import("numpy")?
        .call_method1("asarray", (value,))?
        .call_method1("astype", ("float64",))?
        .call_method0("tolist")?
        .extract()?;
    rows.into_iter()
        .map(|row| {
            row.try_into()
                .map_err(|_| PyValueError::new_err("rows must contain three values"))
        })
        .collect()
}

pub(super) fn py_array(py: Python<'_>, values: &[f64]) -> Py<PyAny> {
    values.to_pyarray(py).into_any().unbind()
}

fn space_weather_from_py(
    py: Python<'_>,
    value: &Bound<'_, PyAny>,
) -> PyResult<atmosphere_native::SpaceWeatherIndices> {
    let mut indices = atmosphere_native::SpaceWeatherIndices::default();
    if !value.hasattr("sw_pinned")? {
        return Ok(indices);
    }
    // NaN marks an unpinned index, so these are read without the finite check.
    let raw = |name: &str| -> PyResult<Vec<f64>> {
        py.import("numpy")?
            .call_method1("asarray", (value.getattr(name)?,))?
            .call_method1("astype", ("float64",))?
            .call_method0("tolist")?
            .extract()
    };
    indices.pinned = raw("sw_pinned")?
        .try_into()
        .map_err(|_| PyValueError::new_err("sw_pinned must contain three values"))?;
    indices.fallback = numbers(py, &value.getattr("sw_fallback")?)?
        .try_into()
        .map_err(|_| PyValueError::new_err("sw_fallback must contain three values"))?;
    let f107 = numbers(py, &value.getattr("sw_f107")?)?;
    if !f107.is_empty() {
        let record = atmosphere_native::SpaceWeather::new(
            value.getattr("sw_start_jd")?.extract()?,
            f107,
            numbers(py, &value.getattr("sw_f107a")?)?,
            numbers(py, &value.getattr("sw_ap")?)?,
        )
        .map_err(PyValueError::new_err)?;
        indices.record = Some(std::sync::Arc::new(record));
    }
    Ok(indices)
}

impl Runtime {
    pub(super) fn from_py(py: Python<'_>, value: &Bound<'_, PyAny>) -> PyResult<Self> {
        Self::from_py_with_ephemerides(py, value, &mut Default::default())
    }

    pub(super) fn from_py_with_ephemerides(
        py: Python<'_>,
        value: &Bound<'_, PyAny>,
        ephemerides: &mut ephemeris_native::EphemerisCache,
    ) -> PyResult<Self> {
        let normals = rows3(py, &value.getattr("normals")?)?;
        let arms = rows3(py, &value.getattr("arms")?)?;
        let areas = numbers(py, &value.getattr("areas")?)?;
        let drag_coefficients = numbers(py, &value.getattr("drag_coefficients")?)?;
        let optical_coefficients = rows3(py, &value.getattr("optical_coefficients")?)?;
        let dipole_values = numbers(py, &value.getattr("dipole")?)?;
        let dipole: [f64; 3] = dipole_values
            .try_into()
            .map_err(|_| PyValueError::new_err("dipole must be a finite 3-vector"))?;
        let srp_force = value.getattr("srp_force")?.extract()?;
        let srp_torque = value.getattr("srp_torque")?.extract()?;
        let third_body = value.getattr("third_body")?.extract()?;
        let residual_dipole: bool = value.getattr("residual_dipole")?.extract()?;
        let atmosphere = match value.getattr("atmosphere_kind") {
            Err(_) => atmosphere_native::NativeAtmosphere::Nrlmsise,
            Ok(kind) => match kind.extract::<i32>()? {
                ATMOSPHERE_SMAD => atmosphere_native::NativeAtmosphere::Smad(
                    atmosphere_native::SmadTable::from_tables(
                        numbers(py, &value.getattr("atmosphere_altitude_km")?)?,
                        numbers(py, &value.getattr("atmosphere_density")?)?,
                    )
                    .map_err(PyValueError::new_err)?,
                ),
                // With no atmosphere configured the runtime supplies 150/150/4.
                ATMOSPHERE_NRLMSISE00 | ATMOSPHERE_NONE => {
                    atmosphere_native::NativeAtmosphere::Nrlmsise
                }
                _ => {
                    return Err(PyValueError::new_err(
                        "drag requires NRLMSISE00 or SMADAtmosphere",
                    ))
                }
            },
        };

        let ephemeris = if srp_force || srp_torque || third_body {
            let path: String = match value.getattr("ephemeris_path") {
                Ok(path) => path.extract()?,
                Err(_) => {
                    let package_file: String =
                        py.import("GenADCS")?.getattr("__file__")?.extract()?;
                    std::path::Path::new(&package_file)
                        .parent()
                        .ok_or_else(|| {
                            PyValueError::new_err("cannot locate GenADCS package directory")
                        })?
                        .join("kernels/environment/ephemeris/de421/de421.bsp")
                        .to_string_lossy()
                        .into_owned()
                }
            };
            Some(
                ephemerides
                    .load(std::path::Path::new(&path))
                    .map_err(PyValueError::new_err)?,
            )
        } else {
            None
        };

        let sentman = match value.getattr("sentman_parameters") {
            Ok(values) => {
                let force: bool = value.getattr("sentman_force")?.extract()?;
                let torque: bool = value.getattr("sentman_torque")?.extract()?;
                let values = numbers(py, &values)?;
                if values.len() != 4 {
                    return Err(PyValueError::new_err(
                        "sentman_parameters must have 4 values",
                    ));
                }
                (force || torque).then_some(super::SentmanDrag {
                    force,
                    torque,
                    parameters: super::sentman_kernel::SentmanParameters {
                        gas_temperature: values[0],
                        wall_temperature: values[1],
                        accommodation: values[2],
                        molecular_mass_amu: values[3],
                    },
                })
            }
            Err(_) => None,
        };

        let mtq_axes = rows3(py, &value.getattr("mtq_axes")?)?;
        let mtq_max_dipole = numbers(py, &value.getattr("mtq_max_dipole")?)?;
        let dipole_commands = numbers(py, &value.getattr("dipole_commands")?)?;
        let magnetic =
            if residual_dipole || !dipole_commands.is_empty() {
                let kind: i32 = value.getattr("magnetic_kind")?.extract()?;
                Some(match kind {
                    MAGNETIC_IGRF14 => magnetic_native::NativeMagneticField::igrf14()
                        .map_err(PyValueError::new_err)?,
                    MAGNETIC_CHAOS8 => magnetic_native::NativeMagneticField::chaos8(
                        value.getattr("magnetic_include_static")?.extract()?,
                    )
                    .map_err(PyValueError::new_err)?,
                    MAGNETIC_WMM => magnetic_native::NativeMagneticField::wmm()
                        .map_err(PyValueError::new_err)?,
                    _ => return Err(PyValueError::new_err("unsupported magnetic model")),
                })
            } else {
                None
            };

        let wheel_axes = rows3(py, &value.getattr("wheel_axes")?)?;
        let wheel_inertias = numbers(py, &value.getattr("wheel_inertias")?)?;
        let inverse_bus_inertia = matrix3(py, &value.getattr("inverse_bus_inertia")?)?;
        let wheel_commands = numbers(py, &value.getattr("wheel_commands")?)?;
        let wheel_max_momentum = numbers(py, &value.getattr("wheel_max_momentum")?)?;
        let thruster_axes = rows3(py, &value.getattr("thruster_axes")?)?;
        let thruster_arms = rows3(py, &value.getattr("thruster_arms")?)?;
        let thruster_thrust = numbers(py, &value.getattr("thruster_thrust")?)?;
        let thruster_enabled: Vec<bool> = py
            .import("numpy")?
            .call_method1("asarray", (value.getattr("thruster_enabled")?,))?
            .call_method1("astype", ("bool",))?
            .call_method0("tolist")?
            .extract()?;

        let factor_rows: Vec<Vec<Vec<f64>>> = value
            .getattr("disturbance_factors")?
            .call_method0("tolist")?
            .extract()?;
        let mut factors = Vec::with_capacity(factor_rows.len());
        for rows in factor_rows {
            if rows.len() != 3 || rows.iter().any(|row| row.len() != 3) {
                return Err(PyValueError::new_err("disturbance factors must be 3x3"));
            }
            factors.push([
                [rows[0][0], rows[0][1], rows[0][2]],
                [rows[1][0], rows[1][1], rows[1][2]],
                [rows[2][0], rows[2][1], rows[2][2]],
            ]);
        }
        let vector3 = |name: &str| -> PyResult<[f64; 3]> {
            numbers(py, &value.getattr(name)?)?
                .try_into()
                .map_err(|_| PyValueError::new_err(format!("{name} must be a finite 3-vector")))
        };
        let torque_nominal = vector3("disturbance_torque_nominal")?;
        let force_nominal = vector3("disturbance_force_nominal")?;
        let profiles: Vec<super::body_disturbances::Profile> = value
            .getattr("disturbance_profiles")?
            .call_method0("tolist")?
            .extract()?;
        if !profiles.is_empty() && profiles.len() != factors.len() {
            return Err(PyValueError::new_err(
                "disturbance profiles must match factors",
            ));
        }
        let body_disturbances = BodyDisturbances {
            torque_nominal,
            force_nominal,
            factors,
            profiles,
            arms: rows3(py, &value.getattr("disturbance_arms")?)?,
            is_force: value
                .getattr("disturbance_is_force")?
                .call_method0("tolist")?
                .extract()?,
            streams: value
                .getattr("disturbance_streams")?
                .call_method0("tolist")?
                .extract()?,
            seed: value.getattr("disturbance_seed")?.extract()?,
            body_fixed_force: value.getattr("body_fixed_force")?.extract()?,
            torque_b: std::cell::Cell::new(torque_nominal),
            force_b: std::cell::Cell::new(force_nominal),
        };
        let runtime = Self {
            mu: value.getattr("mu")?.extract()?,
            radius: value.getattr("radius")?.extract()?,
            mass: value.getattr("mass")?.extract()?,
            inertia: matrix3(py, &value.getattr("inertia")?)?,
            inverse_inertia: matrix3(py, &value.getattr("inverse_inertia")?)?,
            zonals: numbers(py, &value.getattr("zonals")?)?,
            normals,
            arms,
            areas,
            drag_coefficients,
            optical_coefficients,
            dipole,
            drag_force: value.getattr("drag_force")?.extract()?,
            drag_torque: value.getattr("drag_torque")?.extract()?,
            sentman,
            srp_force,
            srp_torque,
            gravity_gradient: value.getattr("gravity_gradient")?.extract()?,
            third_body,
            atmosphere,
            space_weather: space_weather_from_py(py, value)?,
            ephemeris,
            magnetic,
            wheel_axes,
            wheel_inertias,
            inverse_bus_inertia,
            wheel_commands,
            wheel_max_momentum,
            mtq_axes,
            mtq_max_dipole,
            dipole_commands,
            thruster_axes,
            thruster_arms,
            thruster_thrust,
            thruster_enabled,
            body_disturbances,
        };
        runtime.validate().map_err(PyValueError::new_err)?;
        Ok(runtime)
    }
}

/// Return coupled state rates per second at UTC Julian date jd.
#[pyfunction]
pub(super) fn derivative(
    py: Python<'_>,
    y: &Bound<'_, PyAny>,
    jd: f64,
    runtime: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    let y = numbers(py, y)?;
    let runtime = Runtime::from_py(py, runtime)?;
    let result = derivative_vec(&y, jd, &runtime).map_err(PyValueError::new_err)?;
    Ok(py_array(py, &result))
}

/// Enforce wheel momentum limits (N m s) and adjust the body rate (rad/s).
#[pyfunction]
pub(super) fn project(
    py: Python<'_>,
    y: &Bound<'_, PyAny>,
    runtime: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    let mut y = numbers(py, y)?;
    let runtime = Runtime::from_py(py, runtime)?;
    project_wheel_momentum(&mut y, &runtime).map_err(PyValueError::new_err)?;
    Ok(py_array(py, &y))
}
