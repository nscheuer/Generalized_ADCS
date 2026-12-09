#ifndef ADCS_OMNI_HARDWARE_ADCS_SUBSYSTEM_GOALS_PERP_BFIELD_GOAL_HPP
#define ADCS_OMNI_HARDWARE_ADCS_SUBSYSTEM_GOALS_PERP_BFIELD_GOAL_HPP

#include "_bfield_goal.hpp"

namespace omni::hardware::goals {

/// Point body +Z (or ``boresight``) along ``unit(B_hat x v_hat)``,
/// perpendicular to the local magnetic field.
class PerpBFieldGoal final : public MagneticFieldGoal {
public:
  explicit PerpBFieldGoal(std::optional<Vector3> boresight = std::nullopt,
                          bool constrain_roll = false)
      : MagneticFieldGoal(MagneticFieldGoalMode::Perpendicular, boresight,
                          constrain_roll) {}
};

} // namespace omni::hardware::goals

#endif
