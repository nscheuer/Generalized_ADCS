#include "hardware/ADCS_subsystem/state_layout.hpp"

#include "_bfield_goal.hpp"

#include "_orbit_goal.hpp"
#include "environment/native_models.hpp"

#include <Eigen/Geometry>
#include <cmath>
#include <stdexcept>
#include <tuple>

namespace omni::hardware::goals {

namespace {

constexpr const char *kMissingModel =
    "BFieldGoal, AntiBFieldGoal and PerpBFieldGoal require "
    "environment.magnetic_field (IGRF14, CHAOS8 or WMM)";

} // namespace

GoalReference bfield_reference(const Eigen::Ref<const Eigen::VectorXd> &state,
                               const Vector3 &b_eci, const Vector3 &b_dot_eci,
                               MagneticFieldGoalMode mode,
                               const Vector3 &boresight, double mu,
                               bool constrain_roll) {
  validate_reference_state(state);
  const Vector3 position = state.segment<3>(layout::POSITION);
  const Vector3 velocity = state.segment<3>(layout::VELOCITY);
  const detail::OrbitAxes axes = detail::orbit_axes(position, velocity, mu);
  if (!b_eci.allFinite() || !b_dot_eci.allFinite()) {
    throw std::invalid_argument("magnetic field vector must be finite");
  }
  if (b_eci.norm() <= 0.0) {
    throw std::invalid_argument("magnetic field vector must be nonzero");
  }
  const auto [b_hat, b_hat_dot] = detail::unit_rate(b_eci, b_dot_eci);

  Vector3 z;
  Vector3 z_dot;
  switch (mode) {
  case MagneticFieldGoalMode::Along:
    z = b_hat;
    z_dot = b_hat_dot;
    break;
  case MagneticFieldGoalMode::Against:
    z = -b_hat;
    z_dot = -b_hat_dot;
    break;
  case MagneticFieldGoalMode::Perpendicular: {
    const auto [v_hat, v_hat_dot] =
        detail::unit_rate(velocity, axes.acceleration);
    Vector3 perp = b_hat.cross(v_hat);
    Vector3 perp_dot = b_hat_dot.cross(v_hat) + b_hat.cross(v_hat_dot);
    if (perp.norm() < kPerpFallbackTolerance) {
      Vector3 axis = Vector3::UnitX();
      perp = b_hat.cross(axis);
      perp_dot = b_hat_dot.cross(axis);
      if (perp.norm() < kPerpFallbackTolerance) {
        axis = Vector3::UnitY();
        perp = b_hat.cross(axis);
        perp_dot = b_hat_dot.cross(axis);
      }
    }
    std::tie(z, z_dot) = detail::unit_rate(perp, perp_dot);
    break;
  }
  default:
    throw std::invalid_argument("unknown magnetic field goal mode");
  }

  Vector3 x_raw = axes.tangent;
  Vector3 x_dot_raw = axes.tangent_dot;
  if ((x_raw - x_raw.dot(z) * z).norm() < 1e-10) {
    x_raw = axes.radial;
    x_dot_raw = axes.radial_dot;
  }
  return detail::pointing_reference(state, z, z_dot, x_raw, x_dot_raw,
                                    boresight, constrain_roll);
}

MagneticFieldGoal::MagneticFieldGoal(MagneticFieldGoalMode mode,
                                     std::optional<Vector3> boresight,
                                     bool constrain_roll)
    : mode_(mode), boresight_(detail::validate_boresight(boresight)),
      constrain_roll_(constrain_roll) {}

GoalReference
MagneticFieldGoal::reference(const Eigen::Ref<const Eigen::VectorXd> &state,
                             double epoch_jd,
                             const GoalRuntime &runtime) const {
  if (!std::isfinite(epoch_jd)) {
    throw std::invalid_argument("epoch_jd must be finite");
  }
  validate_reference_state(state);
  if (!runtime.magnetic) {
    throw std::invalid_argument(kMissingModel);
  }
  if (state.segment<3>(layout::POSITION).norm() <= 0.0) {
    throw std::invalid_argument("orbital frame is undefined at zero position");
  }
  // B and its exact rate along the motion (no finite difference).
  const auto [b, b_dot] = runtime.magnetic->field_and_rate_inertial_tesla(
      state.segment<3>(layout::POSITION), state.segment<3>(layout::VELOCITY), epoch_jd);
  return bfield_reference(state, b, b_dot, mode_, boresight_, runtime.mu,
                          constrain_roll_);
}

} // namespace omni::hardware::goals
