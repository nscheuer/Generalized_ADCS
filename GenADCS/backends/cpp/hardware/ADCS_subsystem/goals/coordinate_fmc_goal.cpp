#include "hardware/ADCS_subsystem/state_layout.hpp"

#include "coordinate_fmc_goal.hpp"

#include "../../../helpers/earth_constants.hpp"
#include "_orbit_goal.hpp"
#include "helpers/math/frames/conversions.hpp"
#include "propagation/orbital_propagators/keplerian_orbit_propagator.hpp"

#include <Eigen/Geometry>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <tuple>

namespace omni::hardware::goals {
namespace {

constexpr double kPi = 3.14159265358979323846;
// Earth rotation rate relative to inertial space, as in the atmosphere model.
constexpr double kEarthRotationRateRadPerS =
    omni::frames::kEarthRotationRateRadPerS;
constexpr double kWgs84SemiMajorM = omni::constants::EARTH_EQUATORIAL_RADIUS_M;
constexpr double kWgs84SemiMinorM =
    kWgs84SemiMajorM * (1.0 - 1.0 / omni::constants::WGS84_INVERSE_FLATTENING);
// Limb margin: the spacecraft is at least 1 degree above the horizon as seen
// from the aim point (sin(1 deg)).
constexpr double kMinSinElevation = 0.01745240643728351;
constexpr int kNewtonIterations = 20;
constexpr double kNewtonToleranceS = 1e-9;

Vector3 rotate_about_z(const Vector3 &vector, double angle) {
  const double c = std::cos(angle);
  const double s = std::sin(angle);
  return Vector3(c * vector[0] - s * vector[1], s * vector[0] + c * vector[1],
                 vector[2]);
}

// Multiply by D = diag(1, 1, a²/b²) for the WGS84 quadric.
Vector3 wgs84_metric(const Vector3 &v) {
  constexpr double ratio = kWgs84SemiMajorM / kWgs84SemiMinorM;
  return Vector3(v[0], v[1], v[2] * (ratio * ratio));
}

struct GroundKinematics {
  Vector3 position;
  Vector3 velocity;
  Vector3 acceleration;
};

// Radial WGS84 intercept and its two time derivatives in inertial axes.
GroundKinematics ground_kinematics(const Vector3 &r, const Vector3 &v) {
  // Project p = a r / sqrt(r.Dr). The radial Kepler acceleration cancels.
  const Vector3 dr = wgs84_metric(r);
  const double rr = r.dot(dr);
  const double scale = kWgs84SemiMajorM / std::sqrt(rr);
  const double alpha = v.dot(dr) / rr;
  const double beta = v.dot(wgs84_metric(v)) / rr;
  return {scale * r, scale * (v - alpha * r),
          scale * ((3.0 * alpha * alpha - beta) * r - 2.0 * alpha * v)};
}

struct LineOfSight {
  bool valid = false;
  Vector3 direction = Vector3::Zero();
  Vector3 rate = Vector3::Zero();
  double cos_off_nadir = 0.0;
  double sin_elevation = 0.0;
};

// Convert a moving Earth-fixed aim direction into a sightline and its inertial rate.
LineOfSight fmc_aim(const Vector3 &position, const Vector3 &velocity, const Vector3 &aim_unit,
                    const Vector3 &aim_unit_dot, double height_m) {
  LineOfSight result;
  const Vector3 earth_rate(0.0, 0.0, kEarthRotationRateRadPerS);
  // Add geodetic height along the local vertical at the new surface point.
  const Vector3 gradient = wgs84_metric(aim_unit);
  const Vector3 gradient_dot = wgs84_metric(aim_unit_dot);
  const double quadric = aim_unit.dot(gradient);
  const double radius = kWgs84SemiMajorM / std::sqrt(quadric);
  const double radius_dot = -radius * aim_unit_dot.dot(gradient) / quadric;
  const auto [normal, normal_dot] = detail::unit_rate(gradient, gradient_dot);
  const Vector3 aim = radius * aim_unit + height_m * normal;
  const Vector3 aim_dot = radius_dot * aim_unit + radius * aim_unit_dot + height_m * normal_dot;

  // Line of sight, off-nadir angle and elevation at the aim point. The
  //    spacecraft moves at v - w x r in Earth-fixed axes, and the Earth-fixed
  //    line of sight turns with the Earth in the inertial frame.
  const Vector3 relative = aim - position;
  const double distance = relative.norm();
  if (distance == 0.0) {
    return result;
  }
  result.cos_off_nadir = -relative.dot(position) / (distance * position.norm());
  result.sin_elevation = -relative.dot(normal) / distance;
  const auto [direction, fixed_rate] =
      detail::unit_rate(relative, aim_dot - velocity + earth_rate.cross(position));
  result.direction = direction;
  result.rate = fixed_rate + earth_rate.cross(direction);
  result.valid = true;
  return result;
}

// Forward-motion-compensation line of sight and its rate for one state.
//
// position and velocity are in an inertial frame whose axes coincide with the
// Earth-fixed axes now; an Earth-fixed vector p sits at Rz(rate * s) p after
// s seconds. The orbit is moved to other times with a two-body Kepler step.
//
// The rate is the exact time derivative along the two-body orbit. The
// closest-approach time t_c solves F(x(t), t_c) = 0 on the Kepler flow, which
// is invariant under the flow, so by the implicit-function theorem
// d(t_c - t)/dt = -1: t_c and the closest-approach sub-point stay fixed and
// only the slowed time t_c + (t - t_c) / n moves, at 1 / n.
LineOfSight fmc_line_of_sight(const Vector3 &position, const Vector3 &velocity,
                              const Vector3 &target_ground, double height_m, double mu,
                              double fmc_level, double offset_guess) {
  LineOfSight result;
  // The ground longitude of a circular equatorial orbit drifts uniformly.
  // Avoid subtracting two large phase advances near synchronous motion.
  const double radius = position.norm();
  constexpr double tol = 32.0 * std::numeric_limits<double>::epsilon();
  if (std::abs(position[2]) <= tol * radius) {
    const double motion =
        std::copysign(std::sqrt(mu / (radius * radius * radius)), position.cross(velocity)[2]);
    const Vector3 circular = motion * Vector3(-position[1], position[0], 0.0);
    if ((velocity - circular).norm() <= tol * std::abs(motion) * radius) {
      const double drift = motion - kEarthRotationRateRadPerS;
      if (std::abs(drift) <= tol * kEarthRotationRateRadPerS)
        return result; // A stationary ground track has no unique closest pass.
      const double phase =
          std::atan2(target_ground[0] * position[1] - target_ground[1] * position[0],
                     target_ground[0] * position[0] + target_ground[1] * position[1]);
      const Vector3 aim = rotate_about_z(target_ground.normalized(), phase / fmc_level);
      const Vector3 aim_dot = (drift / fmc_level) * Vector3(-aim[1], aim[0], 0.0);
      return fmc_aim(position, velocity, aim, aim_dot, height_m);
    }
  }

  // 1. Newton on the squared chord between two WGS84 surface points.
  double offset = offset_guess;
  bool converged = false;
  for (int i = 0; i < kNewtonIterations; ++i) {
    Vector3 closest_velocity;
    const Vector3 closest_position = omni::propagation::keplerian_position_velocity_step(
        position, velocity, mu, offset, closest_velocity);
    const Vector3 target = rotate_about_z(target_ground, kEarthRotationRateRadPerS * offset);
    const Vector3 target_velocity(-kEarthRotationRateRadPerS * target[1],
                                  kEarthRotationRateRadPerS * target[0], 0.0);
    const Vector3 target_acceleration(
        -kEarthRotationRateRadPerS * target_velocity[1],
        kEarthRotationRateRadPerS * target_velocity[0], 0.0);
    const auto ground = ground_kinematics(closest_position, closest_velocity);
    const Vector3 separation = ground.position - target;
    const Vector3 separation_rate = ground.velocity - target_velocity;
    const double slope = separation_rate.squaredNorm() +
                         separation.dot(ground.acceleration - target_acceleration);
    if (!(slope > 0.0)) {
      return result;
    }
    double change = separation.dot(separation_rate) / slope;
    // Near the horizon Newton can overshoot the pass into negative
    // curvature. Limit the local Earth-fixed ground arc to a quarter turn.
    const Vector3 rotation(-ground.position[1], ground.position[0], 0.0);
    const double speed = (ground.velocity - kEarthRotationRateRadPerS * rotation).norm();
    const double arc = 0.5 * kPi * ground.position.norm();
    if (std::abs(change) * speed > arc) {
      change = std::copysign(arc / speed, change);
    }
    offset -= change;
    if (std::abs(change) <= kNewtonToleranceS) {
      converged = true;
      break;
    }
    if (i == kNewtonIterations - 1 && speed > 0.0) {
      // Near synchronous motion two large phase advances nearly cancel.
      // Accept only a ground correction within a few rounding units of
      // the inertial arc, capped at 1 ns of inertial ground motion.
      const double rounding = 8.0 * std::numeric_limits<double>::epsilon() * std::abs(offset);
      const double tolerance = std::min(rounding, kNewtonToleranceS);
      converged = std::abs(change) * speed <= tolerance * ground.velocity.norm();
    }
  }
  if (!converged) {
    return result;
  }

  // 2. Earth-fixed sub-satellite directions at closest approach and at the
  //    slowed time tau = t_c + (t - t_c) / n, i.e. (1 - 1/n) of the way from
  //    now to closest approach. The slowed sub-point moves at 1/n of the
  //    Earth-fixed ground rate there.
  Vector3 unused_velocity;
  const Vector3 closest_position =
      omni::propagation::keplerian_position_velocity_step(
          position, velocity, mu, offset, unused_velocity);
  const Vector3 sub_closest =
      rotate_about_z(closest_position, -kEarthRotationRateRadPerS * offset).normalized();
  const double slowed_offset = offset * (1.0 - 1.0 / fmc_level);
  Vector3 slowed_velocity;
  const Vector3 slowed_position = omni::propagation::keplerian_position_velocity_step(
      position, velocity, mu, slowed_offset, slowed_velocity);
  const Vector3 earth_rate(0.0, 0.0, kEarthRotationRateRadPerS);
  const auto [sub_slowed, sub_slowed_dot] =
      detail::unit_rate(rotate_about_z(slowed_position, -kEarthRotationRateRadPerS * slowed_offset),
                        rotate_about_z(slowed_velocity - earth_rate.cross(slowed_position),
                                       -kEarthRotationRateRadPerS * slowed_offset) /
                            fmc_level);

  // 3. Carry the target along the ground track by the rotation that takes the
  //    closest-approach sub-point to the slowed sub-point.
  const Vector3 target_unit = target_ground.normalized();
  const Vector3 axis = sub_closest.cross(sub_slowed);
  const Vector3 axis_dot = sub_closest.cross(sub_slowed_dot);
  const double cos_arc = sub_closest.dot(sub_slowed);
  const double cos_arc_dot = sub_closest.dot(sub_slowed_dot);
  const double along = axis.dot(target_unit) / (1.0 + cos_arc);
  const double along_dot = (axis_dot.dot(target_unit) - along * cos_arc_dot) / (1.0 + cos_arc);
  const auto [aim_unit, aim_unit_dot] =
      detail::unit_rate(cos_arc * target_unit + axis.cross(target_unit) + axis * along,
                        cos_arc_dot * target_unit + axis_dot.cross(target_unit) + axis_dot * along +
                            axis * along_dot);
  return fmc_aim(position, velocity, aim_unit, aim_unit_dot, height_m);
}

} // namespace

CoordinateFMCGoal::CoordinateFMCGoal(double lat, double lon, double alt_km,
                                     double fmc_level,
                                     double max_off_nadir_deg,
                                     bool constrain_roll)
    : CoordinateGoal(lat, lon, alt_km, std::nullopt, constrain_roll),
      fmc_level_(fmc_level),
      max_off_nadir_deg_(max_off_nadir_deg) {
  if (!std::isfinite(fmc_level) || fmc_level < 1.0) {
    throw std::invalid_argument(
        "fmc_level must be a finite number of at least 1");
  }
  if (!(max_off_nadir_deg > 0.0 && max_off_nadir_deg < 90.0)) {
    throw std::invalid_argument(
        "max_off_nadir_deg must be greater than 0 and less than 90");
  }
}

GoalReference CoordinateFMCGoal::reference(
    const Eigen::Ref<const Eigen::VectorXd> &state, double epoch_jd,
    const GoalRuntime &runtime) const {
  validate_reference_state(state);
  if (!std::isfinite(epoch_jd)) {
    throw std::invalid_argument("epoch_jd must be finite");
  }
  const Vector3 position_gcrf = state.segment<3>(layout::POSITION);
  const Vector3 velocity_gcrf = state.segment<3>(layout::VELOCITY);
  if (position_gcrf.norm() == 0.0) {
    throw std::invalid_argument(
        "coordinate FMC goal is undefined at zero position");
  }
  // Work in the inertial frame that coincides with the Earth-fixed frame now.
  const Eigen::Matrix3d frame_to_gcrf = omni::frames::ecef_to_gcrf_matrix(epoch_jd, epoch_jd);
  const Eigen::Matrix3d gcrf_to_frame = frame_to_gcrf.transpose();
  const Vector3 position = gcrf_to_frame * position_gcrf;
  const Vector3 velocity = gcrf_to_frame * velocity_gcrf;
  const Vector3 ground = geodetic_to_ecef(lat_deg(), lon_deg(), 0.0);
  const double height_m = alt_km() * 1000.0;
  const double mu = runtime.mu;

  bool in_pass = false;
  Vector3 z_axis = Vector3::Zero();
  Vector3 z_dot = Vector3::Zero();
  // Use the WGS84 tangent plane at the specified target.
  const Vector3 up = wgs84_metric(ground);
  if ((position - ground).dot(up) >= height_m * up.norm()) {
    const LineOfSight now =
        fmc_line_of_sight(position, velocity, ground, height_m, mu, fmc_level_, 0.0);
    in_pass = now.valid && now.cos_off_nadir >= std::cos(max_off_nadir_deg_ * kPi / 180.0) &&
              now.sin_elevation >= kMinSinElevation;
    z_axis = now.direction;
    z_dot = now.rate;
  }
  if (!in_pass) {
    std::tie(z_axis, z_dot) = detail::unit_rate(-position, -velocity);
  }

  const Vector3 z_gcrf = frame_to_gcrf * z_axis;
  const Vector3 z_dot_gcrf = frame_to_gcrf * z_dot;
  if (!constrain_roll()) {
    // Free roll uses no roll axis.
    const Vector3 unused = Vector3::Zero();
    return detail::pointing_reference(state, z_gcrf, z_dot_gcrf, unused, unused,
                                      boresight(), false);
  }

  // Body +X follows the velocity projected normal to the line of sight, or
  // the radial direction when they are parallel; the rate is exact.
  Vector3 x_raw = velocity_gcrf;
  Vector3 x_dot_raw = -mu * position_gcrf / (position_gcrf.norm() * position_gcrf.squaredNorm());
  if ((x_raw - x_raw.dot(z_gcrf) * z_gcrf).norm() < 1e-12) {
    std::tie(x_raw, x_dot_raw) = detail::unit_rate(position_gcrf, velocity_gcrf);
    if ((x_raw - x_raw.dot(z_gcrf) * z_gcrf).norm() < 1e-12) {
      throw std::invalid_argument("coordinate FMC roll reference is degenerate");
    }
  }
  return detail::frame_reference(z_gcrf, z_dot_gcrf, x_raw, x_dot_raw, Vector3::UnitZ());
}

} // namespace omni::hardware::goals
