#ifndef ADCS_OMNI_HARDWARE_ADCS_SUBSYSTEM_GOALS_ANTI_BFIELD_GOAL_HPP
#define ADCS_OMNI_HARDWARE_ADCS_SUBSYSTEM_GOALS_ANTI_BFIELD_GOAL_HPP

#include "_bfield_goal.hpp"

namespace omni::hardware::goals {

/// Point body +Z (or ``boresight``) against the local magnetic field,
/// ``-B / |B|``.
class AntiBFieldGoal final : public MagneticFieldGoal {
public:
  explicit AntiBFieldGoal(std::optional<Vector3> boresight = std::nullopt)
      : MagneticFieldGoal(MagneticFieldGoalMode::Against, boresight) {}
};

} // namespace omni::hardware::goals

#endif
