#ifndef ADCS_OMNI_HARDWARE_ADCS_SUBSYSTEM_GOALS_SUN_GOAL_HPP
#define ADCS_OMNI_HARDWARE_ADCS_SUBSYSTEM_GOALS_SUN_GOAL_HPP

#include "_orbit_goal.hpp"

namespace omni::hardware::goals {

class SunGoal final : public OrbitGoal {
public:
  explicit SunGoal(std::optional<Vector3> boresight = std::nullopt,
                   bool constrain_roll = false)
      : OrbitGoal(OrbitGoalMode::Sun, boresight, constrain_roll) {}
};

} // namespace omni::hardware::goals

#endif
