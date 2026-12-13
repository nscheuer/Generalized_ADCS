#[path = "_bfield_goal.rs"]
pub mod bfield_goal_base;
#[path = "_orbit_goal.rs"]
mod orbit_goal_base;

pub mod along_track_goal;
pub mod angular_rate_goal;
pub mod anti_bfield_goal;
pub mod bfield_goal;
pub mod coordinate_fmc_goal;
pub mod coordinate_goal;
pub mod cross_track_goal;
pub mod goal;
pub mod goals_py;
// Two-body Kepler step shared with the orbital propagators (same source file).
#[path = "../../../propagation/orbital_propagators/keplerian_orbital_propagator.rs"]
mod kepler;
pub mod nadir_goal;
pub mod no_goal;
pub mod perp_bfield_goal;
pub mod quaternion_goal;
pub mod sun_goal;
pub mod two_vector_goal;
pub mod vector_goal;
pub mod velocity_goal;
pub mod zenith_goal;

pub use along_track_goal::AlongTrackGoal;
pub use angular_rate_goal::AngularRateGoal;
pub use anti_bfield_goal::AntiBFieldGoal;
pub use bfield_goal::BFieldGoal;
pub use bfield_goal_base::{
    bfield_reference, field_and_rate, shared_field_model, GoalFieldModel, MagneticFieldGoal,
    MagneticFieldGoalMode, FIELD_RATE_STEP_S, PERP_FALLBACK_TOLERANCE,
};
pub use coordinate_fmc_goal::CoordinateFMCGoal;
pub use coordinate_goal::CoordinateGoal;
pub use cross_track_goal::CrossTrackGoal;
pub use goal::{
    validate_quaternion, validate_reference_state, validate_vector, Goal, GoalReference,
    DEFAULT_MU,
};
pub use nadir_goal::NadirGoal;
pub use no_goal::NoGoal;
pub use perp_bfield_goal::PerpBFieldGoal;
pub use quaternion_goal::QuaternionGoal;
pub use sun_goal::SunGoal;
pub use two_vector_goal::TwoVectorGoal;
pub use vector_goal::VectorGoal;
pub use velocity_goal::VelocityGoal;
pub use zenith_goal::ZenithGoal;

#[cfg(test)]
#[path = "../../../../../tests/backends/rust/hardware/ADCS_subsystem/goals/test_goals.rs"]
mod test_goals;

#[cfg(test)]
#[path = "../../../../../tests/backends/rust/hardware/ADCS_subsystem/goals/test_bfield_goals.rs"]
mod test_bfield_goals;
