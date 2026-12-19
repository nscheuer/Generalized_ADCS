#include "hardware/ADCS_subsystem/state_layout.hpp"

#include "coordinate_goal.hpp"

#include "../../../helpers/earth_constants.hpp"
#include "_orbit_goal.hpp"
#include "helpers/math/frames/conversions.hpp"

#include <cmath>
#include <stdexcept>
#include <tuple>

namespace omni::hardware::goals {
namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kDegreesToRadians = kPi / 180.0;

// Exact reference: the line of sight differentiates the target through the
// complete Earth-orientation matrix (GMST, precession, nutation) and the
// spacecraft along its two-body orbit. With constrain_roll body +X follows
// the velocity projected normal to the line of sight (the radial direction
// when they are parallel), and the rate is the exact rate of that frame.
GoalReference coordinate_reference(const Eigen::Ref<const Eigen::VectorXd> &state, double epoch_jd,
                                   double mu, const Vector3 &target_ecef, const Vector3 &boresight,
                                   bool constrain_roll) {
  const Vector3 position = state.segment<3>(layout::POSITION);
  const Vector3 velocity = state.segment<3>(layout::VELOCITY);
  const double radius = position.norm();
  if (radius == 0.0) {
    throw std::invalid_argument("coordinate goal is undefined at zero position");
  }
  const auto [rotation, rotation_rate] =
      omni::frames::gcrf_to_ecef_matrix_and_rate(epoch_jd, epoch_jd);
  const Vector3 relative = rotation.transpose() * target_ecef - position;
  if (relative.norm() == 0.0) {
    throw std::invalid_argument("spacecraft position coincides with coordinate target");
  }
  const auto [z_axis, z_dot] =
      detail::unit_rate(relative, rotation_rate.transpose() * target_ecef - velocity);
  if (!constrain_roll) {
    // Free roll uses no roll axis.
    const Vector3 unused = Vector3::Zero();
    return detail::pointing_reference(state, z_axis, z_dot, unused, unused, boresight, false);
  }
  Vector3 x_raw = velocity;
  Vector3 x_dot_raw = -mu * position / (radius * radius * radius);
  if ((x_raw - x_raw.dot(z_axis) * z_axis).norm() < 1e-12) {
    std::tie(x_raw, x_dot_raw) = detail::unit_rate(position, velocity);
    if ((x_raw - x_raw.dot(z_axis) * z_axis).norm() < 1e-12) {
      throw std::invalid_argument("coordinate goal roll reference is degenerate");
    }
  }
  return detail::frame_reference(z_axis, z_dot, x_raw, x_dot_raw, boresight);
}

} // namespace

Vector3 CoordinateGoal::geodetic_to_ecef(double lat_deg, double lon_deg,
                                         double alt_km) {
  const double lat = lat_deg * kDegreesToRadians;
  const double lon = lon_deg * kDegreesToRadians;
  constexpr double semi_major = omni::constants::EARTH_EQUATORIAL_RADIUS_M;
  constexpr double flattening = 1.0 / omni::constants::WGS84_INVERSE_FLATTENING;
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
  if (alt_km < -omni::constants::EARTH_EQUATORIAL_RADIUS_M / 1000.0) {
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
  return coordinate_reference(state, epoch_jd, runtime.mu, target_ecef_m_, boresight_,
                              constrain_roll_);
}

} // namespace omni::hardware::goals
