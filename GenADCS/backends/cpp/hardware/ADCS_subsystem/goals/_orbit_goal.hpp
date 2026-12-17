#ifndef ADCS_OMNI_HARDWARE_ADCS_SUBSYSTEM_GOALS_ORBIT_GOAL_HPP
#define ADCS_OMNI_HARDWARE_ADCS_SUBSYSTEM_GOALS_ORBIT_GOAL_HPP

#include "goal.hpp"

#include <Eigen/Core>
#include <optional>
#include <utility>

namespace omni::hardware::goals {

namespace detail {

/// Unit vector of ``vector`` and its time derivative given ``derivative``.
std::pair<Vector3, Vector3> unit_rate(const Vector3 &vector,
                                      const Vector3 &derivative);

/// Normalized boresight (default body +Z); throws on zero or non-finite input.
Vector3 validate_boresight(const std::optional<Vector3> &boresight);

/// Rotation mapping body +Z onto the unit ``boresight``.
Eigen::Matrix3d boresight_rotation(const Vector3 &boresight);

/// Radial and along-track unit vectors with their two-body time derivatives.
struct OrbitAxes {
  Vector3 radial;
  Vector3 radial_dot;
  Vector3 tangent;
  Vector3 tangent_dot;
  Vector3 acceleration;
};
OrbitAxes orbit_axes(const Vector3 &position, const Vector3 &velocity,
                     double mu);

/// Reference quaternion and exact body rate of the frame whose +Z is ``z``
/// and whose +X is ``x_raw`` projected normal to ``z``, rotated so that +Z
/// lands on ``boresight``.
GoalReference frame_reference(const Vector3 &z, const Vector3 &z_dot,
                              const Vector3 &x_raw, const Vector3 &x_dot_raw,
                              const Vector3 &boresight);

/// Reference for pointing ``boresight`` along ``z``. With ``constrain_roll``
/// it is ``frame_reference``; without, the shortest-arc rotation from the
/// current attitude in ``state`` with rate ``z x z_dot`` in body axes.
GoalReference pointing_reference(const Eigen::Ref<const Eigen::VectorXd> &state,
                                 const Vector3 &z, const Vector3 &z_dot,
                                 const Vector3 &x_raw, const Vector3 &x_dot_raw,
                                 const Vector3 &boresight, bool constrain_roll);

} // namespace detail

enum class OrbitGoalMode {
  Nadir = 0,
  Zenith = 1,
  AlongTrack = 2,
  CrossTrack = 3,
  Velocity = 4,
  Sun = 5,
  SunOrbitNormal = 6,
};

class OrbitGoal : public Goal {
public:
  GoalReference reference(const Eigen::Ref<const Eigen::VectorXd> &state,
                          double epoch_jd,
                          const GoalRuntime &runtime = {}) const override;

  Vector3 pointing_axis() const override { return boresight_; }
  const Vector3 &boresight() const { return boresight_; }
  bool constrain_roll() const { return constrain_roll_; }
  bool rate_requires_attitude() const override { return !constrain_roll(); }

protected:
  OrbitGoalMode mode() const { return mode_; }

  explicit OrbitGoal(OrbitGoalMode mode,
                     std::optional<Vector3> boresight = std::nullopt,
                     bool constrain_roll = false);

private:
  OrbitGoalMode mode_;
  Vector3 boresight_;
  bool constrain_roll_;
};

} // namespace omni::hardware::goals

#endif
