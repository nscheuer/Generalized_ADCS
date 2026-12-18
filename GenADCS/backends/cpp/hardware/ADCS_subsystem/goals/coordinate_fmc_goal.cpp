#include "coordinate_fmc_goal.hpp"

#include "../../../helpers/earth_constants.hpp"
#include "_orbit_goal.hpp"
#include "helpers/math/frames/conversions.hpp"
#include "propagation/orbital_propagators/keplerian_orbit_propagator.hpp"

#include <Eigen/Geometry>
#include <cmath>
#include <stdexcept>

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

// Frame with body +Z on z_axis and +X along the projected velocity.
Eigen::Matrix3d line_of_sight_dcm(const Vector3 &position,
                                  const Vector3 &velocity,
                                  const Vector3 &z_axis) {
  Vector3 x_raw = velocity - velocity.dot(z_axis) * z_axis;
  double x_norm = x_raw.norm();
  if (x_norm < 1e-12) {
    const Vector3 radial = position / position.norm();
    x_raw = radial - radial.dot(z_axis) * z_axis;
    x_norm = x_raw.norm();
  }
  if (x_norm < 1e-12) {
    throw std::invalid_argument("coordinate FMC roll reference is degenerate");
  }
  return detail::build_triad_dcm(z_axis, x_raw / x_norm);
}

struct LineOfSight {
  bool valid = false;
  Vector3 direction = Vector3::Zero();
  double cos_off_nadir = 0.0;
  double sin_elevation = 0.0;
  double closest_offset = 0.0;
};

// Forward-motion-compensation line of sight for one orbit state.
//
// position and velocity are in an inertial frame whose axes coincide with the
// Earth-fixed axes when earth_angle is zero; an Earth-fixed vector p sits at
// Rz(earth_angle + rate * s) p after s seconds. The orbit is moved to other
// times with a two-body Kepler step.
LineOfSight fmc_line_of_sight(const Vector3 &position, const Vector3 &velocity,
                              double earth_angle, const Vector3 &target_ground,
                              double height_m, double mu, double fmc_level,
                              double offset_guess) {
  LineOfSight result;
  // 1. Newton on the squared chord between two WGS84 surface points.
  double offset = offset_guess;
  bool converged = false;
  for (int i = 0; i < kNewtonIterations; ++i) {
    Vector3 closest_velocity;
    const Vector3 closest_position =
        omni::propagation::keplerian_position_velocity_step(
            position, velocity, mu, offset, closest_velocity);
    const Vector3 target = rotate_about_z(
        target_ground, earth_angle + kEarthRotationRateRadPerS * offset);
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
      result.closest_offset = offset;
      return result;
    }
    const double change = separation.dot(separation_rate) / slope;
    offset -= change;
    if (std::abs(change) <= kNewtonToleranceS) {
      converged = true;
      break;
    }
  }
  result.closest_offset = offset;
  if (!converged) {
    return result;
  }

  // 2. Earth-fixed sub-satellite directions at closest approach and at the
  //    slowed time tau = t_c + (t - t_c) / n, i.e. (1 - 1/n) of the way from
  //    now to closest approach.
  Vector3 unused_velocity;
  const Vector3 closest_position =
      omni::propagation::keplerian_position_velocity_step(
          position, velocity, mu, offset, unused_velocity);
  const Vector3 sub_closest =
      rotate_about_z(closest_position,
                     -(earth_angle + kEarthRotationRateRadPerS * offset))
          .normalized();
  const double slowed_offset = offset * (1.0 - 1.0 / fmc_level);
  const Vector3 slowed_position =
      omni::propagation::keplerian_position_velocity_step(
          position, velocity, mu, slowed_offset, unused_velocity);
  const Vector3 sub_slowed =
      rotate_about_z(slowed_position,
                     -(earth_angle + kEarthRotationRateRadPerS * slowed_offset))
          .normalized();

  // 3. Carry the target along the ground track by the rotation that takes the
  //    closest-approach sub-point to the slowed sub-point.
  const Vector3 target_unit = target_ground.normalized();
  const Vector3 axis = sub_closest.cross(sub_slowed);
  const double cos_arc = sub_closest.dot(sub_slowed);
  const Vector3 aim_unit =
      (cos_arc * target_unit + axis.cross(target_unit) +
       axis * (axis.dot(target_unit) / (1.0 + cos_arc)))
          .normalized();
  // Add geodetic height along the local vertical at the new surface point.
  const Vector3 gradient = wgs84_metric(aim_unit);
  const double radius = kWgs84SemiMajorM / std::sqrt(aim_unit.dot(gradient));
  const Vector3 normal = gradient.normalized();
  const Vector3 aim = radius * aim_unit + height_m * normal;

  // 4. Line of sight, off-nadir angle and elevation at the aim point.
  const Vector3 position_fixed = rotate_about_z(position, -earth_angle);
  const Vector3 relative = aim - position_fixed;
  const double distance = relative.norm();
  if (distance == 0.0) {
    return result;
  }
  result.cos_off_nadir =
      -relative.dot(position_fixed) / (distance * position.norm());
  result.sin_elevation = -relative.dot(normal) / distance;
  result.direction = rotate_about_z(relative / distance, earth_angle);
  result.valid = true;
  return result;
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
  const Vector3 position_gcrf = state.segment<3>(7);
  const Vector3 velocity_gcrf = state.segment<3>(10);
  if (position_gcrf.norm() == 0.0) {
    throw std::invalid_argument(
        "coordinate FMC goal is undefined at zero position");
  }
  // Work in the inertial frame that coincides with the Earth-fixed frame now.
  const Eigen::Matrix3d gcrf_to_frame =
      omni::frames::ecef_to_gcrf_matrix(epoch_jd, epoch_jd).transpose();
  const Vector3 position = gcrf_to_frame * position_gcrf;
  const Vector3 velocity = gcrf_to_frame * velocity_gcrf;
  const Vector3 ground = geodetic_to_ecef(lat_deg(), lon_deg(), 0.0);
  const double height_m = alt_km() * 1000.0;
  const double mu = runtime.mu;

  // Half-width of the central difference that gives the reference rate.
  constexpr double step = 0.25;
  Vector3 plus_velocity;
  Vector3 minus_velocity;
  const Vector3 plus_position =
      omni::propagation::keplerian_position_velocity_step(position, velocity,
                                                          mu, step,
                                                          plus_velocity);
  const Vector3 minus_position =
      omni::propagation::keplerian_position_velocity_step(position, velocity,
                                                          mu, -step,
                                                          minus_velocity);

  bool in_pass = false;
  Vector3 z_axis = Vector3::Zero();
  Vector3 z_plus = Vector3::Zero();
  Vector3 z_minus = Vector3::Zero();
  // Use the WGS84 tangent plane at the specified target.
  const Vector3 up = wgs84_metric(ground);
  if ((position - ground).dot(up) >= height_m * up.norm()) {
    const LineOfSight now = fmc_line_of_sight(
        position, velocity, 0.0, ground, height_m, mu, fmc_level_, 0.0);
    if (now.valid &&
        now.cos_off_nadir >= std::cos(max_off_nadir_deg_ * kPi / 180.0) &&
        now.sin_elevation >= kMinSinElevation) {
      const LineOfSight plus = fmc_line_of_sight(
          plus_position, plus_velocity, kEarthRotationRateRadPerS * step,
          ground, height_m, mu, fmc_level_, now.closest_offset - step);
      const LineOfSight minus = fmc_line_of_sight(
          minus_position, minus_velocity, -kEarthRotationRateRadPerS * step,
          ground, height_m, mu, fmc_level_, now.closest_offset + step);
      in_pass = plus.valid && minus.valid;
      z_axis = now.direction;
      z_plus = plus.direction;
      z_minus = minus.direction;
    }
  }
  if (!in_pass) {
    z_axis = -position.normalized();
    z_plus = -plus_position.normalized();
    z_minus = -minus_position.normalized();
  }

  if (!constrain_roll()) {
    const Eigen::Matrix3d frame_to_gcrf = gcrf_to_frame.transpose();
    const Vector3 z_gcrf = frame_to_gcrf * z_axis;
    const Vector3 z_dot_gcrf =
        frame_to_gcrf * ((z_plus - z_minus) / (2.0 * step));
    // Free roll uses no roll axis.
    const Vector3 unused = Vector3::Zero();
    return detail::pointing_reference(state, z_gcrf, z_dot_gcrf, unused, unused,
                                      boresight(), false);
  }

  const Eigen::Matrix3d dcm = line_of_sight_dcm(position, velocity, z_axis);
  const Eigen::Matrix3d dcm_plus =
      line_of_sight_dcm(plus_position, plus_velocity, z_plus);
  const Eigen::Matrix3d dcm_minus =
      line_of_sight_dcm(minus_position, minus_velocity, z_minus);
  const Eigen::Matrix3d dcm_dot = (dcm_plus - dcm_minus) / (2.0 * step);
  const Eigen::Matrix3d omega_skew_body = -dcm_dot * dcm.transpose();
  const Vector3 body_rate(
      0.5 * (omega_skew_body(2, 1) - omega_skew_body(1, 2)),
      0.5 * (omega_skew_body(0, 2) - omega_skew_body(2, 0)),
      0.5 * (omega_skew_body(1, 0) - omega_skew_body(0, 1)));
  const Eigen::Matrix3d inertial_to_body = dcm * gcrf_to_frame;
  const Quaternion quaternion =
      omni::rotations::dcm_to_quaternion(inertial_to_body);
  return {quaternion, body_rate};
}

} // namespace omni::hardware::goals
