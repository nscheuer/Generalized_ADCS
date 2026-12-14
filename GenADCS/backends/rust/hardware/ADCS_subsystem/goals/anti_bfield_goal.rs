use super::bfield_goal_base::{define_magnetic_field_goal, MagneticFieldGoalMode};

define_magnetic_field_goal!(
    AntiBFieldGoal,
    MagneticFieldGoalMode::Against,
    "Point body +Z (or the boresight) against the local magnetic field, `-B / |B|`; +X follows the orbit tangent."
);
