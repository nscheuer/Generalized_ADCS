#ifndef ADCS_OMNI_HARDWARE_ADCS_SUBSYSTEM_GOALS_COORDINATE_FMC_GOAL_HPP
#define ADCS_OMNI_HARDWARE_ADCS_SUBSYSTEM_GOALS_COORDINATE_FMC_GOAL_HPP

#include "coordinate_goal.hpp"

namespace omni::hardware::goals {

/// Forward-motion compensation over a geodetic coordinate.
///
/// With t_c the closest WGS84 ground-track approach, body +Z points at the
/// ground point that the target's along-track position had at the slowed time
/// tau = t_c + (t - t_c) / fmc_level. The footprint follows the ground track
/// at 1 / fmc_level of the ground speed and crosses the target at t_c.
/// Outside the pass window (target above the horizon, line of sight within
/// max_off_nadir_deg of nadir and at least 1 degree inside the limb) the goal
/// returns nadir pointing. Body +X follows the velocity projected normal to
/// the line of sight; with constrain_roll = false roll is free, as in
/// CoordinateGoal.
class CoordinateFMCGoal final : public CoordinateGoal {
public:
  /// Imagers need the footprint motion along a known body axis (+X).
  static constexpr bool kDefaultConstrainRoll = true;

  CoordinateFMCGoal(double lat, double lon, double alt_km = 0.0,
                    double fmc_level = 1.0, double max_off_nadir_deg = 45.0,
                    bool constrain_roll = kDefaultConstrainRoll);

  GoalReference reference(const Eigen::Ref<const Eigen::VectorXd> &state,
                          double epoch_jd,
                          const GoalRuntime &runtime = {}) const override;

  double fmc_level() const { return fmc_level_; }
  double max_off_nadir_deg() const { return max_off_nadir_deg_; }

private:
  double fmc_level_;
  double max_off_nadir_deg_;
};

} // namespace omni::hardware::goals

#endif
