#![allow(non_local_definitions)]

#[allow(dead_code)]
#[path = "../helpers/earth_constants.rs"]
mod earth_constants;

mod attitude_state;
mod attitude_state_py;
mod internal_state;
mod internal_state_py;
mod orbital_state;
mod orbital_state_py;
mod state;
mod state_py;
mod state_types;
pub mod state_validation;
// SGP4 and TLE code shared with the propagation crate (OrbitalState.from_tle).
#[allow(dead_code)]
#[path = "../propagation/orbital_propagators/sgp4_orbital_propagator.rs"]
mod sgp4_orbital_propagator;
#[allow(dead_code)]
#[path = "../propagation/orbital_propagators/tle.rs"]
mod tle;

pub use attitude_state_py::AttitudeState;
pub use internal_state_py::{InternalState, WheelMomentumState};
pub use orbital_state_py::OrbitalState;
pub use state_py::State;

pub use attitude_state::AttitudeState as NativeAttitudeState;
pub use internal_state::InternalState as NativeInternalState;
pub use orbital_state::OrbitalState as NativeOrbitalState;
pub use state::State as NativeState;

use pyo3::prelude::*;

#[pymodule(gil_used = true)]
fn _state(_py: Python<'_>, module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<crate::attitude_state_py::AttitudeState>()?;
    module.add_class::<crate::internal_state_py::InternalState>()?;
    module.add_class::<crate::internal_state_py::WheelMomentumState>()?;
    module.add_class::<crate::orbital_state_py::OrbitalState>()?;
    module.add_class::<crate::state_py::State>()?;
    Ok(())
}
