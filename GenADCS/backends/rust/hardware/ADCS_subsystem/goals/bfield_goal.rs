use super::bfield_goal_base::{define_magnetic_field_goal, MagneticFieldGoalMode};

define_magnetic_field_goal!(
    BFieldGoal,
    MagneticFieldGoalMode::Along,
    "Point body +Z (or the boresight) along the local magnetic field, `B / |B|`; +X follows the orbit tangent."
);
