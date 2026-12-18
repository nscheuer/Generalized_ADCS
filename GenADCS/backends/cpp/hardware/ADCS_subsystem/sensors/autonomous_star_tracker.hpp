#ifndef GENADCS_HARDWARE_SENSORS_AUTONOMOUS_STAR_TRACKER_HPP
#define GENADCS_HARDWARE_SENSORS_AUTONOMOUS_STAR_TRACKER_HPP

#include "../../../environment/star_catalogue/star_catalogue.hpp"

#include "sensor_stream.hpp"

#include <array>
#include <cstdint>
#include <memory>
#include <optional>

namespace omni::hardware::sensors {
struct AutonomousStarTracker {
  using V = std::array<double, 3>;
  using QuatArray = std::array<double, 4>;
  using M = std::array<std::array<double, 3>, 3>;

  static constexpr double kDefaultSunExclusionRad = 3.14159265358979323846 / 6.0;
  AutonomousStarTracker(V position, QuatArray orientation, QuatArray misalignment,
                        double saturation_value, M noise, V bias,
                        double fov_half_angle = kDefaultSunExclusionRad, bool estimate_bias = false,
                        double earth_limb_margin = 0.0);
  /// Star-field gates (all off by default): a Moon exclusion cone around
  /// +Z, and at least `min_stars` catalogue stars within
  /// `star_fov_half_angle` of +Z and outside the Earth and Moon discs. A
  /// null catalogue with min_stars > 0 uses StarCatalogue::default_catalogue.
  /// Exclusion cones and star counts follow Liebe (2002), IEEE TAES 38(2).
  void set_star_gates(std::size_t min_stars, double star_fov_half_angle,
                      std::shared_ptr<const omni::environment::StarCatalogue>
                          star_catalogue,
                      double moon_exclusion_half_angle);
  QuatArray noiseless_biasfree_measurement(const QuatArray &attitude) const;
  QuatArray noiseless_biased_measurement(const QuatArray &attitude) const;
  QuatArray noisy_biasfree_measurement(const QuatArray &attitude);
  QuatArray noisy_biased_measurement(const QuatArray &attitude);
  V residual(const QuatArray &measured_attitude, const QuatArray &estimated_attitude) const;
  M jacobian_relative_quaternion() const;
  M jacobian_relative_mrp(const V &delta_mrp) const;
  M jacobian_relative_angle_vector(const V &delta_angle) const;
  /// earth/sun/moon point from the spacecraft to each body [m] (earth to
  /// the Earth's centre); position is the spacecraft position [m] for Earth
  /// occlusion of stars.
  bool availability(std::optional<QuatArray> attitude = std::nullopt,
                    std::optional<V> earth_inertial = std::nullopt,
                    std::optional<V> sun_inertial = std::nullopt,
                    std::optional<V> moon_inertial = std::nullopt,
                    std::optional<V> position = std::nullopt,
                    double earth_radius =
                        omni::environment::STAR_EARTH_RADIUS_M) const;
  /// Inertial direction of the tracker's +Z axis at `attitude`.
  V boresight_inertial(const QuatArray &attitude) const;
  bool needs_moon() const {
    return min_stars > 0 || moon_exclusion_half_angle > 0.0;
  }
  M fisher_information_matrix() const;

  V position{}, bias{};
  QuatArray orientation{}, misalignment{};
  M noise{}, noise_cholesky{};
  double saturation_value, fov_half_angle;
  // Clearance in radians beyond Earth's apparent disk; 0 rejects the disk.
  double earth_limb_margin = 0.0;
  std::size_t min_stars = 0;
  bool use_environment_catalogue = false;
  double star_fov_half_angle = 0.17453292519943295; // 10 deg
  double moon_exclusion_half_angle = 0.0;
  std::shared_ptr<const omni::environment::StarCatalogue> star_catalogue;
  bool enabled = true;
  bool estimate_bias = false;
  // Philox counter word for the noise draw; simulate() sets it to the
  // sensor's list position.
  std::uint32_t random_stream = standalone::autonomous_star_tracker;
  std::uint64_t seed = 0, random_tick = 0;
};
} // namespace omni::hardware::sensors
#endif
