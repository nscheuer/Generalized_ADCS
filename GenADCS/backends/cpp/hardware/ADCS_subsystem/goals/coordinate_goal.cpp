#include "coordinate_goal.hpp"

#include "_orbit_goal.hpp"
#include "helpers/math/frames/conversions.hpp"

#include <cmath>
#include <stdexcept>

namespace omni::hardware::goals {
namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kDegreesToRadians = kPi / 180.0;

// Inertial unit vector from the spacecraft to the target.
Vector3 coordinate_line_of_sight(const Vector3 &position, double epoch_jd,
                                 const Vector3 &target_ecef) {
  const Vector3 target =
      omni::frames::ecef_to_gcrf_matrix(epoch_jd, epoch_jd) * target_ecef;
  const Vector3 relative = target - position;
  const double distance = relative.norm();
  if (distance == 0.0) {
    throw std::invalid_argument(
        "spacecraft position coincides with coordinate target");
  }
  return relative / distance;
}

Eigen::Matrix3d coordinate_dcm(const Vector3 &position, const Vector3 &velocity,
                               double epoch_jd, const Vector3 &target_ecef) {
  const Vector3 z_axis =
      coordinate_line_of_sight(position, epoch_jd, target_ecef);

  Vector3 x_raw = velocity - velocity.dot(z_axis) * z_axis;
  double x_norm = x_raw.norm();
  if (x_norm < 1e-12) {
    const double position_norm = position.norm();
    if (position_norm == 0.0) {
      throw std::invalid_argument("coordinate goal roll reference is degenerate");
    }
    const Vector3 radial = position / position_norm;
    x_raw = radial - radial.dot(z_axis) * z_axis;
    x_norm = x_raw.norm();
  }
  if (x_norm < 1e-12) {
    throw std::invalid_argument("coordinate goal roll reference is degenerate");
  }
  return detail::build_triad_dcm(z_axis, x_raw / x_norm);
}

// Free roll: shortest arc to the line of sight, with the line-of-sight rate
// from the same +/-1 s two-body central difference as the constrained frame.
GoalReference
free_roll_reference(const Eigen::Ref<const Eigen::VectorXd> &state,
                    double epoch_jd, double mu, const Vector3 &target_ecef,
                    const Vector3 &boresight) {
  const Vector3 position = state.segment<3>(7);
  const Vector3 velocity = state.segment<3>(10);
  const double radius = position.norm();
  if (radius == 0.0) {
    throw std::invalid_argument("coordinate goal is undefined at zero position");
  }
  const Vector3 acceleration = -mu * position / (radius * radius * radius);
  constexpr double step = 1.0;
  constexpr double day_step = step / 86400.0;
  const Vector3 plus_position =
      position + step * velocity + 0.5 * step * step * acceleration;
  const Vector3 minus_position =
      position - step * velocity + 0.5 * step * step * acceleration;
  const Vector3 z = coordinate_line_of_sight(position, epoch_jd, target_ecef);
  const Vector3 z_plus =
      coordinate_line_of_sight(plus_position, epoch_jd + day_step, target_ecef);
  const Vector3 z_minus = coordinate_line_of_sight(
      minus_position, epoch_jd - day_step, target_ecef);
  const Vector3 z_dot = (z_plus - z_minus) / (2.0 * step);
  // Free roll uses no roll axis.
  const Vector3 unused = Vector3::Zero();
  return detail::pointing_reference(state, z, z_dot, unused, unused, boresight,
                                    false);
}

// Minimal rotation taking +Z to the unit boresight (Rodrigues), with the
// 180 degree flip about +X for -Z. Same matrix as the orbit goals use.
Eigen::Matrix3d coordinate_boresight_rotation(const Vector3 &boresight) {
  const double bx = boresight[0];
  const double by = boresight[1];
  const double bz = boresight[2];
  if (bz < -1.0 + 1e-12) {
    return Eigen::Vector3d(1.0, -1.0, -1.0).asDiagonal();
  }
  const double vx = -by;
  const double vy = bx;
  const double k = 1.0 / (1.0 + bz);
  Eigen::Matrix3d rot;
  rot << 1.0 - vy * vy * k, vx * vy * k, vy, //
      vx * vy * k, 1.0 - vx * vx * k, -vx,  //
      -vy, vx, 1.0 - (vx * vx + vy * vy) * k;
  return rot;
}

} // namespace

Vector3 CoordinateGoal::geodetic_to_ecef(double lat_deg, double lon_deg,
                                         double alt_km) {
  const double lat = lat_deg * kDegreesToRadians;
  const double lon = lon_deg * kDegreesToRadians;
  constexpr double semi_major = 6378137.0;
  constexpr double flattening = 1.0 / 298.257223563;
  constexpr double eccentricity_sq = flattening * (2.0 - flattening);
  const double altitude_m = alt_km * 1000.0;
  const double sin_lat = std::sin(lat);
  const double prime_vertical =
      semi_major / std::sqrt(1.0 - eccentricity_sq * sin_lat * sin_lat);
  return Vector3(
      (prime_vertical + altitude_m) * std::cos(lat) * std::cos(lon),
      (prime_vertical + altitude_m) * std::cos(lat) * std::sin(lon),
      (prime_vertical * (1.0 - eccentricity_sq) + altitude_m) * sin_lat);
}

CoordinateGoal::CoordinateGoal(double lat, double lon, double alt_km,
                               std::optional<Vector3> boresight,
                               bool constrain_roll)
    : lat_deg_(lat), lon_deg_(lon), alt_km_(alt_km), boresight_(0.0, 0.0, 1.0),
      constrain_roll_(constrain_roll) {
  if (!std::isfinite(lat) || !std::isfinite(lon) || !std::isfinite(alt_km)) {
    throw std::invalid_argument(
        "latitude, longitude, and altitude must be finite");
  }
  if (lat < -90.0 || lat > 90.0) {
    throw std::invalid_argument("latitude must be between -90 and 90 degrees");
  }
  if (lon < -180.0 || lon > 180.0) {
    throw std::invalid_argument(
        "longitude must be between -180 and 180 degrees");
  }
  if (alt_km < -6378.137) {
    throw std::invalid_argument(
        "altitude is below the WGS84 ellipsoid center");
  }
  target_ecef_m_ = geodetic_to_ecef(lat, lon, alt_km);
  if (boresight.has_value()) {
    if (!boresight->allFinite()) {
      throw std::invalid_argument("boresight must be finite");
    }
    const double norm = boresight->norm();
    if (norm <= 0.0) {
      throw std::invalid_argument("boresight must be non-zero");
    }
    boresight_ = *boresight / norm;
  }
}

GoalReference CoordinateGoal::reference(
    const Eigen::Ref<const Eigen::VectorXd> &state, double epoch_jd,
    const GoalRuntime &runtime) const {
  validate_reference_state(state);
  if (!std::isfinite(epoch_jd)) {
    throw std::invalid_argument("epoch_jd must be finite");
  }
  if (!constrain_roll_) {
    return free_roll_reference(state, epoch_jd, runtime.mu, target_ecef_m_,
                               boresight_);
  }
  GoalReference ref = detail::central_difference_reference(
      state, epoch_jd, runtime.mu,
      [this](const Vector3 &pos, const Vector3 &vel, double jd) {
        return coordinate_dcm(pos, vel, jd, target_ecef_m_);
      },
      "coordinate goal is undefined at zero position");
  if (boresight_[2] < 1.0 - 1e-12) {
    const Eigen::Matrix3d rot = coordinate_boresight_rotation(boresight_);
    const Eigen::Matrix3d dcm = coordinate_dcm(
        state.segment<3>(7), state.segment<3>(10), epoch_jd, target_ecef_m_);
    ref.first = omni::rotations::dcm_to_quaternion(rot * dcm);
    ref.second = rot * *ref.second;
  }
  return ref;
}

} // namespace omni::hardware::goals
