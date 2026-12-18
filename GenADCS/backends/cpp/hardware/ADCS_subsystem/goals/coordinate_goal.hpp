#ifndef ADCS_OMNI_HARDWARE_ADCS_SUBSYSTEM_GOALS_COORDINATE_GOAL_HPP
#define ADCS_OMNI_HARDWARE_ADCS_SUBSYSTEM_GOALS_COORDINATE_GOAL_HPP

#include "goal.hpp"
#include "helpers/math/rotations/rotation_types.hpp"

#include <Eigen/Geometry>
#include <optional>
#include <stdexcept>

namespace omni::hardware::goals {

class CoordinateGoal : public Goal {
public:
  /// Leave roll free unless asked, as the orbit-relative goals do.
  static constexpr bool kDefaultConstrainRoll = false;

  /// @param boresight Body axis pointed at the coordinate (normalized;
  /// default +Z). The +Z pointing frame is rotated by the minimal rotation
  /// taking +Z to this axis, as in the orbit-relative goals.
  /// @param constrain_roll With true, body +X follows the velocity projected
  /// normal to the line of sight. With false, the shortest-arc rotation from
  /// the current attitude leaves roll free and the rate is that of the line
  /// of sight alone (detail::pointing_reference).
  CoordinateGoal(double lat, double lon, double alt_km = 0.0,
                 std::optional<Vector3> boresight = std::nullopt,
                 bool constrain_roll = kDefaultConstrainRoll);

  GoalReference reference(const Eigen::Ref<const Eigen::VectorXd> &state,
                          double epoch_jd,
                          const GoalRuntime &runtime = {}) const override;

  double lat_deg() const { return lat_deg_; }
  double lon_deg() const { return lon_deg_; }
  double alt_km() const { return alt_km_; }
  const Vector3 &target_ecef_m() const { return target_ecef_m_; }
  Vector3 pointing_axis() const override { return boresight_; }
  const Vector3 &boresight() const { return boresight_; }
  bool constrain_roll() const { return constrain_roll_; }
  bool rate_requires_attitude() const override { return !constrain_roll(); }

  static Vector3 geodetic_to_ecef(double lat_deg, double lon_deg, double alt_km);

private:
  double lat_deg_;
  double lon_deg_;
  double alt_km_;
  Vector3 target_ecef_m_;
  Vector3 boresight_;
  bool constrain_roll_;
};
} // namespace omni::hardware::goals

#endif
