#![allow(non_local_definitions)]
use numpy::{PyArrayMethods, ToPyArray};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

include!("_geometry.rs");
include!("_geometry_py.rs");
pub mod srp_model {
    #[path = "projected_area.rs"]
    mod projected_area;
    pub use projected_area::{
        projected_area_srp, projected_area_srp_force, projected_area_srp_torque,
        projected_area_srp_with_rot, Quaternion, Vector3,
    };
}
include!("srp_model/projected_area_py.rs");
pub mod residual_dipole_model {
    #[path = "static.rs"]
    mod static_model;
    pub use static_model::static_residual_dipole_torque;
}
include!("residual_dipole_model/static_py.rs");
#[path = "_body_disturbances.rs"]
mod body_disturbances;
pub mod constant_torque_model {
    #[path = "constant.rs"]
    mod constant;
    pub use constant::{constant_torque, DISTURBANCE_STREAM};
}
include!("constant_torque_model/constant_py.rs");
pub mod body_fixed_force_model {
    #[path = "body_fixed.rs"]
    mod body_fixed;
    pub(crate) use body_fixed::force_and_torque;
    pub use body_fixed::{body_fixed_force, body_fixed_force_body};
}
include!("body_fixed_force_model/body_fixed_py.rs");
include!("third_body_model/lunisolar.rs");
include!("zonal_model/zonal.rs");

pub mod drag_model;
pub mod gravity_gradient_model;
pub use drag_model::{projected_area_drag_force, projected_area_drag_torque};
pub use gravity_gradient_model::static_gravity_gradient_torque;
include!("third_body_model/lunisolar_py.rs");
include!("zonal_model/zonal_py.rs");

#[cfg(test)]
#[path = "../../../tests/backends/rust/dynamics/body_fixed_force_model/test_body_fixed.rs"]
mod test_body_fixed_force_model;
#[cfg(test)]
#[path = "../../../tests/backends/rust/dynamics/constant_torque_model/test_constant.rs"]
mod test_constant_torque_model;
#[cfg(test)]
#[path = "../../../tests/backends/rust/dynamics/drag_model/test_projected_area.rs"]
mod test_drag_model;
#[cfg(test)]
#[path = "../../../tests/backends/rust/dynamics/drag_model/test_sentman.rs"]
mod test_drag_model_sentman;
#[cfg(test)]
#[path = "../../../tests/backends/rust/dynamics/gravity_gradient_model/test_static.rs"]
mod test_gravity_gradient_model;
#[cfg(test)]
#[path = "../../../tests/backends/rust/dynamics/residual_dipole_model/test_static.rs"]
mod test_residual_dipole_model;
#[cfg(test)]
#[path = "../../../tests/backends/rust/dynamics/srp_model/test_projected_area.rs"]
mod test_srp_model;
#[cfg(test)]
#[path = "../../../tests/backends/rust/dynamics/third_body_model/test_lunisolar.rs"]
mod test_third_body_model;
#[cfg(test)]
#[path = "../../../tests/backends/rust/dynamics/zonal_model/test_zonal.rs"]
mod test_zonal_model;

#[pymodule(gil_used = true)]
fn _dynamics(_py: Python<'_>, m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(drag_model::projected_area_drag_force, m)?)?;
    m.add_function(wrap_pyfunction!(drag_model::projected_area_drag_torque, m)?)?;
    m.add_function(wrap_pyfunction!(drag_model::sentman_drag_coefficients, m)?)?;
    m.add_function(wrap_pyfunction!(drag_model::sentman_drag_force, m)?)?;
    m.add_function(wrap_pyfunction!(drag_model::sentman_drag_torque, m)?)?;
    m.add_function(wrap_pyfunction!(drag_model::sentman_face_forces, m)?)?;
    m.add_function(wrap_pyfunction!(drag_model::sentman_reemission_ratio, m)?)?;
    m.add_function(wrap_pyfunction!(drag_model::sentman_speed_ratio, m)?)?;
    m.add_function(wrap_pyfunction!(
        drag_model::validate_sentman_parameters,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(projected_area_srp_force, m)?)?;
    m.add_function(wrap_pyfunction!(projected_area_srp_torque, m)?)?;
    m.add_function(wrap_pyfunction!(static_residual_dipole_torque, m)?)?;
    m.add_function(wrap_pyfunction!(
        gravity_gradient_model::static_gravity_gradient_torque,
        m
    )?)?;
    m.add("SUN_MU_M3_S2", SUN_MU_M3_S2)?;
    m.add("MOON_MU_M3_S2", MOON_MU_M3_S2)?;
    m.add_function(wrap_pyfunction!(lunisolar_acceleration, m)?)?;
    m.add_function(wrap_pyfunction!(zonal_gravity_force, m)?)?;
    m.add_function(wrap_pyfunction!(constant_torque, m)?)?;
    m.add_function(wrap_pyfunction!(body_fixed_force, m)?)?;
    m.add(
        "DISTURBANCE_STREAM",
        constant_torque_model::DISTURBANCE_STREAM,
    )?;
    Ok(())
}
