#ifndef ADCS_OMNI_HARDWARE_ADCS_SUBSYSTEM_GOALS_SUN_GOAL_HPP
#define ADCS_OMNI_HARDWARE_ADCS_SUBSYSTEM_GOALS_SUN_GOAL_HPP

#include "_orbit_goal.hpp"

#include <stdexcept>
#include <string_view>

namespace omni::hardware::goals {

class SunGoal final : public OrbitGoal {
public:
  explicit SunGoal(std::optional<Vector3> boresight = std::nullopt,
                   bool constrain_roll = false,
                   std::string_view roll_reference = "along_track")
      : OrbitGoal(sun_mode(roll_reference, constrain_roll), boresight,
                  constrain_roll) {}

  const char *roll_reference() const {
    return mode() == OrbitGoalMode::SunOrbitNormal ? "orbit_normal" : "along_track";
  }

private:
  static OrbitGoalMode sun_mode(std::string_view reference, bool constrain_roll) {
    if (reference == "along_track")
      return OrbitGoalMode::Sun;
    if (reference != "orbit_normal")
      throw std::invalid_argument(
          "roll_reference must be 'along_track' or 'orbit_normal'");
    if (!constrain_roll)
      throw std::invalid_argument("orbit_normal requires constrain_roll=True");
    return OrbitGoalMode::SunOrbitNormal;
  }
};

} // namespace omni::hardware::goals

#endif
