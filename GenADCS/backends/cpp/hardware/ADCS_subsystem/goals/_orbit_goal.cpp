#include "hardware/ADCS_subsystem/state_layout.hpp"

#include "_orbit_goal.hpp"

#include "environment/ephemeris/de421/de421.hpp"
#include "helpers/math/rotations/rotation_types.hpp"
#include "helpers/math/time/conversions.hpp"

#include <Eigen/Geometry>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <tuple>
#include <utility>

namespace omni::hardware::goals {
namespace {

const omni::environment::DE421 &default_de421() {
  static const omni::environment::DE421 instance;
  return instance;
}

} // namespace

namespace detail {

std::pair<Vector3, Vector3> unit_rate(const Vector3 &vector,
                                      const Vector3 &derivative) {
  const double length = vector.norm();
  if (length <= 0.0) {
    throw std::invalid_argument("reference direction is undefined");
  }
  const Vector3 unit = vector / length;
  return {unit, (derivative - unit.dot(derivative) * unit) / length};
}

Vector3 validate_boresight(const std::optional<Vector3> &boresight) {
  if (!boresight.has_value()) {
    return Vector3(0.0, 0.0, 1.0);
  }
  if (!boresight->allFinite()) {
    throw std::invalid_argument("boresight must be finite");
  }
  const double norm = boresight->norm();
  if (norm <= 0.0) {
    throw std::invalid_argument("boresight must be non-zero");
  }
  return *boresight / norm;
}

Eigen::Matrix3d boresight_rotation(const Vector3 &boresight) {
  const double bx = boresight[0];
  const double by = boresight[1];
  const double bz = boresight[2];
  const double scale = std::max(std::abs(bx), std::abs(by));
  // Roundoff such as sin(pi) must not select the roll at the -Z antipode.
  constexpr double pole_tolerance = 4.0 * std::numeric_limits<double>::epsilon();
  if (scale == 0.0 || (bz < 0.0 && std::hypot(bx, by) <= pole_tolerance)) {
    Eigen::Matrix3d rot = Eigen::Matrix3d::Identity();
    if (bz < 0.0) {
      rot(1, 1) = -1.0;
      rot(2, 2) = -1.0;
    }
    return rot;
  }

  // Rodrigues about (-by, bx, 0). Scale before squaring and use 1 - cos
  // directly, since 1 + bz can round to zero for a tilted boresight.
  const double x = bx / scale;
  const double y = by / scale;
  const double k = (1.0 - bz) / (x * x + y * y);
  Eigen::Matrix3d rot;
  rot << 1.0 - k * x * x, -k * x * y, bx, //
      -k * x * y, 1.0 - k * y * y, by,    //
      -bx, -by, bz;
  return rot;
}

OrbitAxes orbit_axes(const Vector3 &position, const Vector3 &velocity,
                     double mu) {
  const double radius = position.norm();
  if (radius <= 0.0) {
    throw std::invalid_argument("orbital frame is undefined at zero position");
  }
  OrbitAxes axes;
  axes.acceleration = -mu * position / (radius * radius * radius);
  std::tie(axes.radial, axes.radial_dot) = unit_rate(position, velocity);
  const Vector3 tangent_raw =
      velocity - velocity.dot(axes.radial) * axes.radial;
  const Vector3 tangent_dot_raw =
      axes.acceleration -
      (axes.acceleration.dot(axes.radial) +
       velocity.dot(axes.radial_dot)) *
          axes.radial -
      velocity.dot(axes.radial) * axes.radial_dot;
  std::tie(axes.tangent, axes.tangent_dot) =
      unit_rate(tangent_raw, tangent_dot_raw);
  return axes;
}

GoalReference frame_reference(const Vector3 &z, const Vector3 &z_dot,
                              const Vector3 &x_raw, const Vector3 &x_dot_raw,
                              const Vector3 &boresight) {
  // Project the secondary axis into the plane normal to body +Z and include
  // the derivative of the projection so the reference rate tracks the frame.
  const double scalar = x_raw.dot(z);
  const double scalar_dot = x_dot_raw.dot(z) + x_raw.dot(z_dot);
  const Vector3 x_projected = x_raw - scalar * z;
  const Vector3 x_projected_dot = x_dot_raw - scalar_dot * z - scalar * z_dot;
  const auto [x, x_dot] = unit_rate(x_projected, x_projected_dot);

  const Vector3 y_raw = z.cross(x);
  const Vector3 y_dot_raw = z_dot.cross(x) + z.cross(x_dot);
  const auto [body_y, body_y_dot] = unit_rate(y_raw, y_dot_raw);

  const Vector3 body_x = body_y.cross(z);
  const Vector3 body_x_dot = body_y_dot.cross(z) + body_y.cross(z_dot);

  Eigen::Matrix3d dcm;
  dcm.row(0) = body_x;
  dcm.row(1) = body_y;
  dcm.row(2) = z;

  Vector3 rate;
  rate[0] = body_y_dot.dot(z);
  rate[1] = z_dot.dot(body_x);
  rate[2] = body_x_dot.dot(body_y);

  if (boresight != Vector3::UnitZ()) {
    const Eigen::Matrix3d rot = boresight_rotation(boresight);
    dcm = rot * dcm;
    rate = rot * rate;
  }

  const Quaternion quaternion = omni::rotations::dcm_to_quaternion(dcm);
  return {quaternion, rate};
}

GoalReference pointing_reference(const Eigen::Ref<const Eigen::VectorXd> &state,
                                 const Vector3 &z, const Vector3 &z_dot,
                                 const Vector3 &x_raw, const Vector3 &x_dot_raw,
                                 const Vector3 &boresight, bool constrain_roll) {
  if (!constrain_roll) {
    const Quaternion quaternion =
        shortest_arc_goal_quaternion(state.head<4>(), z, boresight);
    const Vector3 w_inertial = z.cross(z_dot);
    const Vector3 rate =
        omni::rotations::quaternion_to_dcm(quaternion) * w_inertial;
    return {quaternion, rate};
  }
  return frame_reference(z, z_dot, x_raw, x_dot_raw, boresight);
}

} // namespace detail

using detail::unit_rate;

OrbitGoal::OrbitGoal(OrbitGoalMode mode, std::optional<Vector3> boresight,
                     bool constrain_roll)
    : mode_(mode), boresight_(detail::validate_boresight(boresight)),
      constrain_roll_(constrain_roll) {}

GoalReference OrbitGoal::reference(const Eigen::Ref<const Eigen::VectorXd> &state,
                                   double epoch_jd,
                                   const GoalRuntime &runtime) const {
  if (!std::isfinite(epoch_jd)) {
    throw std::invalid_argument("epoch_jd must be finite");
  }
  validate_reference_state(state);

  const Vector3 position = state.segment<3>(layout::POSITION);
  const Vector3 velocity = state.segment<3>(layout::VELOCITY);
  const detail::OrbitAxes axes =
      detail::orbit_axes(position, velocity, runtime.mu);
  const Vector3 &acceleration = axes.acceleration;
  const Vector3 &radial = axes.radial;
  const Vector3 &radial_dot = axes.radial_dot;
  const Vector3 &tangent = axes.tangent;
  const Vector3 &tangent_dot = axes.tangent_dot;

  const Vector3 orbit_normal_raw = position.cross(velocity);
  const Vector3 orbit_normal_dot_raw = position.cross(acceleration);
  const auto [orbit_normal, orbit_normal_dot] =
      unit_rate(orbit_normal_raw, orbit_normal_dot_raw);

  Vector3 z = Vector3::Zero();
  Vector3 z_dot = Vector3::Zero();
  Vector3 x_raw = Vector3::Zero();
  Vector3 x_dot_raw = Vector3::Zero();

  switch (mode_) {
  case OrbitGoalMode::Nadir:
    z = -radial;
    z_dot = -radial_dot;
    x_raw = tangent;
    x_dot_raw = tangent_dot;
    break;
  case OrbitGoalMode::Zenith:
    z = radial;
    z_dot = radial_dot;
    x_raw = tangent;
    x_dot_raw = tangent_dot;
    break;
  case OrbitGoalMode::AlongTrack:
    z = tangent;
    z_dot = tangent_dot;
    x_raw = radial;
    x_dot_raw = radial_dot;
    break;
  case OrbitGoalMode::CrossTrack:
    z = orbit_normal;
    z_dot = orbit_normal_dot;
    x_raw = radial;
    x_dot_raw = radial_dot;
    break;
  case OrbitGoalMode::Velocity: {
    const auto [vel_unit, vel_dot] = unit_rate(velocity, acceleration);
    z = vel_unit;
    z_dot = vel_dot;
    x_raw = radial;
    x_dot_raw = radial_dot;
    break;
  }
  case OrbitGoalMode::Sun:
  case OrbitGoalMode::SunOrbitNormal: {
    const double tdb_jd = omni::time::utc_jd_to_tdb_jd(epoch_jd);
    const omni::environment::DE421 &ephem =
        runtime.ephemeris != nullptr ? *runtime.ephemeris : default_de421();
    const Vector3 sun = ephem.position(0, tdb_jd) * 1000.0;
    const Vector3 sun_velocity = ephem.velocity(0, tdb_jd) * 1000.0;
    const auto [sun_unit, sun_dot] =
        unit_rate(sun - position, sun_velocity - velocity);
    z = sun_unit;
    z_dot = sun_dot;
    const bool normal = mode_ == OrbitGoalMode::SunOrbitNormal;
    x_raw = normal ? orbit_normal : tangent;
    x_dot_raw = normal ? orbit_normal_dot : tangent_dot;
    const Vector3 projected = x_raw - x_raw.dot(z) * z;
    if (projected.norm() < 1e-10) {
      x_raw = radial;
      x_dot_raw = radial_dot;
    }
    break;
  }
  }

  return detail::pointing_reference(state, z, z_dot, x_raw, x_dot_raw,
                                    boresight_, constrain_roll_);
}

} // namespace omni::hardware::goals
