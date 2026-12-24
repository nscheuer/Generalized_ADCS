#![allow(non_local_definitions)]
use nalgebra::{Matrix3, SVector};
use numpy::ToPyArray;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use std::f64::consts::PI;

#[allow(dead_code)]
#[path = "../../earth_constants.rs"]
mod earth_constants;

pub type V = [f64; 3];
pub type M = Matrix3<f64>;
/// Nominal mean angular velocity of the Earth, rad/s: the WGS 84 and GRS80
/// defining value (NIMA TR8350.2, eq. 3-6 and Table 3.1; IERS Conventions
/// (2010), Table 1.2). It gives the velocity of an Earth-fixed point in an
/// inertial frame (omega x r). The other WGS 84 rate, 7.2921158553e-5 rad/s
/// (TR8350.2 eq. 3-10), is measured in a frame that precesses with the
/// equinox and is not used for that.
pub const EARTH_ROTATION_RATE_RAD_S: f64 = crate::earth_constants::EARTH_ROTATION_RATE_RAD_S;

include!("common.rs");
include!("common_py.rs");
include!("frames.rs");
include!("frames_py.rs");
pub mod conversions;
mod conversions_py;
use conversions_py::*;

#[cfg(test)]
#[path = "../../../../../tests/backends/rust/helpers/math/frames/test_frames.rs"]
mod frame_tests;

#[cfg(test)]
#[path = "../../../../../tests/backends/rust/helpers/math/frames/test_conversions.rs"]
mod conversion_tests;

#[pymodule(gil_used = true)]
fn _frames(_py: Python<'_>, m: &Bound<'_, PyModule>) -> PyResult<()> {
    macro_rules! add{($($f:ident),*)=>{$(m.add_function(wrap_pyfunction!($f,m)?)?;)*}}
    add!(
        inertial_to_body_matrix,
        body_to_inertial_matrix,
        inertial_to_body,
        body_to_inertial,
        transform_vector,
        transform_covariance,
        gcrf_to_lvlh_matrix,
        gcrf_to_ecef_matrix,
        gcrf_to_ecef_matrix_rate,
        ecef_to_gcrf_matrix,
        gcrf_to_teme_matrix,
        teme_to_gcrf_matrix,
        teme_to_ecef_matrix,
        ecef_to_teme_matrix,
        frame_rotation,
        convert_vector,
        ecef_to_geodetic,
        gcrf_position_to_geodetic
    );
    m.add("EARTH_ROTATION_RATE_RAD_S", EARTH_ROTATION_RATE_RAD_S)?;
    Ok(())
}
