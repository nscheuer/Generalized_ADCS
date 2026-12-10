#ifndef ADCS_OMNI_HARDWARE_ADCS_SUBSYSTEM_GOALS_CROSS_TRACK_GOAL_HPP
#define ADCS_OMNI_HARDWARE_ADCS_SUBSYSTEM_GOALS_CROSS_TRACK_GOAL_HPP

#include "_orbit_goal.hpp"

namespace omni::hardware::goals {

class CrossTrackGoal final : public OrbitGoal {
public:
  explicit CrossTrackGoal(std::optional<Vector3> boresight = std::nullopt,
                          bool constrain_roll = false)
      : OrbitGoal(OrbitGoalMode::CrossTrack, boresight, constrain_roll) {}
};

} // namespace omni::hardware::goals

#endif
