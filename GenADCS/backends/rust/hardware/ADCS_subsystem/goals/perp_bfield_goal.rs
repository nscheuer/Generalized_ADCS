use super::bfield_goal_base::{define_magnetic_field_goal, MagneticFieldGoalMode};

define_magnetic_field_goal!(
    PerpBFieldGoal,
    MagneticFieldGoalMode::Perpendicular,
    "Point body +Z (or the boresight) along `unit(B_hat x v_hat)`, perpendicular to the local field; +X follows the orbit tangent."
);
