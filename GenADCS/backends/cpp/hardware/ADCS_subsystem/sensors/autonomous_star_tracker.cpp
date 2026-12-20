#include "autonomous_star_tracker.hpp"
#include "../../../helpers/earth_constants.hpp"
#include "kernels.hpp"
#include "philox.hpp"
#include "sensor_kernels.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace omni::hardware::sensors {
namespace {
AutonomousStarTracker::QuatArray conjugate(const AutonomousStarTracker::QuatArray &q) {
  return {{q[0], -q[1], -q[2], -q[3]}};
}
} // namespace

AutonomousStarTracker::AutonomousStarTracker(V p, QuatArray o, QuatArray m, double saturation,
                                             M covariance, V b, double fov, bool est_bias,
                                             double limb_margin)
    : position(p), bias(b), orientation(kernels::normalize(o)), misalignment(kernels::normalize(m)),
      noise(covariance), noise_cholesky(kernels::cholesky(kernels::checked_symmetric(covariance))),
      saturation_value(saturation), fov_half_angle(fov), earth_limb_margin(limb_margin),
      estimate_bias(est_bias) {
  if (!(saturation_value > 0.0)) {
    throw std::invalid_argument("saturation_value must be positive");
  }
  if (!std::isfinite(fov_half_angle) || fov_half_angle <= 0.0 ||
      fov_half_angle > std::acos(-1.0)) {
    throw std::invalid_argument("fov_half_angle must be in (0, pi]");
  }
  if (!(earth_limb_margin >= 0.0 && earth_limb_margin <= std::acos(-1.0))) {
    throw std::invalid_argument("earth_limb_margin must be in [0, pi]");
  }
}
void AutonomousStarTracker::set_star_gates(
    std::size_t stars, double star_fov,
    std::shared_ptr<const omni::environment::StarCatalogue> catalogue,
    double moon_angle) {
  const double pi = std::acos(-1.0);
  if (!std::isfinite(star_fov) || star_fov <= 0.0 || star_fov > pi) {
    throw std::invalid_argument("star_fov_half_angle must be in (0, pi]");
  }
  if (!std::isfinite(moon_angle) || moon_angle < 0.0 || moon_angle > pi) {
    throw std::invalid_argument("moon_exclusion_half_angle must be in [0, pi]");
  }
  use_environment_catalogue = !catalogue && stars > 0;
  if (use_environment_catalogue) {
    catalogue = std::make_shared<const omni::environment::StarCatalogue>(
        omni::environment::StarCatalogue::default_catalogue());
  }
  min_stars = stars;
  star_fov_half_angle = star_fov;
  star_catalogue = std::move(catalogue);
  moon_exclusion_half_angle = moon_angle;
}
AutonomousStarTracker::V
AutonomousStarTracker::boresight_inertial(const QuatArray &attitude) const {
  V boresight{};
  for (std::size_t j = 0; j < 3; ++j) {
    V unit{};
    unit[j] = 1.0;
    boresight[j] = kernels::rotate_inertial_to_sensor(unit, attitude,
                                                      orientation,
                                                      misalignment)[2];
  }
  return boresight;
}
AutonomousStarTracker::QuatArray
AutonomousStarTracker::noiseless_biasfree_measurement(const QuatArray &attitude) const {
  return kernels::normalize(kernels::multiply(
      misalignment, kernels::multiply(orientation, attitude)));
}
AutonomousStarTracker::QuatArray
AutonomousStarTracker::noiseless_biased_measurement(const QuatArray &q) const {
  return noiseless_biasfree_measurement(q);
}
AutonomousStarTracker::QuatArray
AutonomousStarTracker::noisy_biasfree_measurement(const QuatArray &attitude) {
  const auto draws = omni::helpers::random::standard_normals(
      seed, random_tick++, random_stream, 3);
  V eta{};
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j <= i; ++j) {
      eta[i] += noise_cholesky[i][j] * draws[j];
    }
  }
  const double norm = std::sqrt(1.0 + 0.25 * (eta[0] * eta[0] + eta[1] * eta[1] + eta[2] * eta[2]));
  const QuatArray nq{{1.0 / norm, .5 * eta[0] / norm, .5 * eta[1] / norm, .5 * eta[2] / norm}};
  return kernels::normalize(kernels::multiply(nq, noiseless_biasfree_measurement(attitude)));
}
AutonomousStarTracker::QuatArray
AutonomousStarTracker::noisy_biased_measurement(const QuatArray &q) {
  return noisy_biasfree_measurement(q);
}
AutonomousStarTracker::V AutonomousStarTracker::residual(const QuatArray &measured,
                                                         const QuatArray &estimated) const {
  QuatArray relative = kernels::normalize(kernels::multiply(measured, conjugate(estimated)));
  if (relative[0] < 0.0) {
    for (double &value : relative) {
      value = -value;
    }
  }
  return {{2 * relative[1], 2 * relative[2], 2 * relative[3]}};
}
AutonomousStarTracker::M
AutonomousStarTracker::jacobian_relative_quaternion() const {
  auto r = kernels::identity();
  for (auto &row : r) {
    for (double &x : row) {
      x *= 2.0;
    }
  }
  return r;
}
AutonomousStarTracker::M
AutonomousStarTracker::jacobian_relative_mrp(const V &d) const {
  const double s = d[0] * d[0] + d[1] * d[1] + d[2] * d[2],
               factor = 4.0 / ((1 + s) * (1 + s));
  M r{};
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      r[i][j] = factor * ((i == j ? 1 + s : 0) - 2 * d[i] * d[j]);
    }
  }
  return r;
}
AutonomousStarTracker::M
AutonomousStarTracker::jacobian_relative_angle_vector(const V &d) const {
  const double a = std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
  double x, y;
  if (a < 1e-7) {
    x = 1 - a * a / 24;
    y = -1.0 / 12 + a * a / 480;
  } else {
    x = 2 * std::sin(a / 2) / a;
    y = std::cos(a / 2) / (a * a) - 2 * std::sin(a / 2) / (a * a * a);
  }
  M r{};
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      r[i][j] = x * (i == j) + y * d[i] * d[j];
    }
  }
  return r;
}
bool AutonomousStarTracker::availability(std::optional<QuatArray> attitude, std::optional<V> earth,
                                         std::optional<V> sun, std::optional<V> moon,
                                         std::optional<V> spacecraft_position,
                                         double earth_radius) const {
  if (!enabled) {
    return false;
  }
  if (!attitude) {
    return true;
  }
  if (earth) {
    constexpr double kEarthRadiusM = omni::constants::EARTH_EQUATORIAL_RADIUS_M;
    const auto &r = *earth;
    const double range = std::sqrt(r[0] * r[0] + r[1] * r[1] + r[2] * r[2]);
    if (!std::isfinite(range) || range <= kEarthRadiusM) {
      return false;
    }
    const V v = kernels::rotate_inertial_to_sensor(r, *attitude, orientation,
                                                   misalignment);
    // The limb plus clearance can extend behind the tracker. Include tangency
    // within the roundoff of the frame rotations.
    const double limit = std::asin(kEarthRadiusM / range) + earth_limb_margin;
    if (std::atan2(std::hypot(v[0], v[1]), v[2]) <= limit + 1e-14) {
      return false;
    }
  }
  if (sun && *sun != V{}) {
    const V v = kernels::rotate_inertial_to_sensor(*sun, *attitude, orientation, misalignment);
    if (std::atan2(std::hypot(v[0], v[1]), v[2]) < fov_half_angle) {
      return false;
    }
  }
  if (moon && moon_exclusion_half_angle > 0.0) {
    const V v = kernels::rotate_inertial_to_sensor(*moon, *attitude,
                                                   orientation, misalignment);
    if ((v[0] * v[0] + v[1] * v[1] + v[2] * v[2]) > 0.0 &&
        std::atan2(std::sqrt(v[0] * v[0] + v[1] * v[1]), v[2]) <
            moon_exclusion_half_angle) {
      return false;
    }
  }
  if (min_stars > 0 && star_catalogue) {
    const std::size_t count = star_catalogue->count_visible_stars(
        boresight_inertial(*attitude), star_fov_half_angle,
        spacecraft_position ? *spacecraft_position : V{}, earth_radius,
        moon ? *moon : V{}, min_stars);
    if (count < min_stars) {
      return false;
    }
  }
  return true;
}
AutonomousStarTracker::M
AutonomousStarTracker::fisher_information_matrix() const {
  if (!enabled) {
    return {};
  }
  const M rotation =
      kernels::quaternion_matrix(kernels::multiply(misalignment, orientation));
  return kernels::multiply(
      kernels::transpose(rotation),
      kernels::multiply(kernels::inverse_from_cholesky(noise_cholesky),
                        rotation));
}
} // namespace omni::hardware::sensors
