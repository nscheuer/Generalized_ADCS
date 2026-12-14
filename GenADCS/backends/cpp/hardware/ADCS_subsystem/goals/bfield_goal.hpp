#ifndef ADCS_OMNI_HARDWARE_ADCS_SUBSYSTEM_GOALS_BFIELD_GOAL_HPP
#define ADCS_OMNI_HARDWARE_ADCS_SUBSYSTEM_GOALS_BFIELD_GOAL_HPP

#include "_bfield_goal.hpp"

namespace omni::hardware::goals {

/// Point body +Z (or ``boresight``) along the local magnetic field,
/// ``B / |B|``.
class BFieldGoal final : public MagneticFieldGoal {
public:
  explicit BFieldGoal(std::optional<Vector3> boresight = std::nullopt,
                      bool constrain_roll = false)
      : MagneticFieldGoal(MagneticFieldGoalMode::Along, boresight,
                          constrain_roll) {}
};

} // namespace omni::hardware::goals

#endif
