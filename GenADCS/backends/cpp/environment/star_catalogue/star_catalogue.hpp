#ifndef GENADCS_ENVIRONMENT_STAR_CATALOGUE_HPP
#define GENADCS_ENVIRONMENT_STAR_CATALOGUE_HPP

#include "../../helpers/earth_constants.hpp"

#include <array>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

namespace omni::environment {
/// Mean lunar radius [m], as GenADCS 0.2.2 (1737.4 km).
inline constexpr double MOON_RADIUS_M = 1737400.0;
inline constexpr double STAR_EARTH_RADIUS_M = omni::constants::EARTH_EQUATORIAL_RADIUS_M;

/// Cosine of the angular radius of a sphere seen from `distance`,
/// sqrt(1 - (radius / distance)^2) = cos(asin(radius / distance)).
double disc_cosine(double body_radius, double distance);

/// Fixed inertial star directions with visual magnitudes, sorted by
/// (vmag, id) so the first visible star is the brightest (Vallado 2013
/// for RA/Dec to unit vector; Hoffleit and Warren 1991 for BSC5).
class StarCatalogue {
public:
  using V = std::array<double, 3>;

  StarCatalogue(std::vector<V> directions, std::vector<double> vmag,
                std::vector<std::int64_t> ids = {},
                std::vector<std::string> names = {});
  static StarCatalogue from_ra_dec(const std::vector<double> &ra,
                                   const std::vector<double> &dec,
                                   std::vector<double> vmag,
                                   std::vector<std::int64_t> ids = {},
                                   std::vector<std::string> names = {});
  /// The 30 bright navigation stars of GenADCS 0.2.2 (HIP ids).
  static StarCatalogue default_catalogue();
  /// The CDS V/50 Bright Star Catalogue (HR ids), stars with Vmag <=
  /// max_vmag (all when nullopt). An empty path reads the bundled file.
  static StarCatalogue bright_star(std::optional<double> max_vmag = 6.5,
                                   const std::filesystem::path &path = {});
  static std::filesystem::path bright_star_path();

  std::size_t size() const { return directions_.size(); }
  const std::vector<V> &directions() const { return directions_; }
  const std::vector<double> &vmag() const { return vmag_; }
  const std::vector<std::int64_t> &ids() const { return ids_; }
  const std::vector<std::string> &names() const { return names_; }
  std::vector<double> ra() const;
  std::vector<double> dec() const;

  std::vector<std::size_t>
  stars_in_cone(const V &direction, double radius,
                std::optional<double> max_vmag = std::nullopt) const;
  std::vector<std::size_t>
  stars_in_region(double ra_min, double ra_max, double dec_min, double dec_max,
                  std::optional<double> max_vmag = std::nullopt) const;
  /// Stars within fov_half_angle of boresight and outside the Earth disc
  /// (position: spacecraft [m], zero = no test) and Moon disc (moon: Moon
  /// relative to the spacecraft [m], zero = no test).
  std::vector<std::size_t>
  visible_stars(const V &boresight, double fov_half_angle, const V &position,
                double earth_radius, const V &moon) const;
  /// Number of visible stars; counting stops at stop_at when it is positive.
  std::size_t count_visible_stars(const V &boresight, double fov_half_angle,
                                  const V &position, double earth_radius,
                                  const V &moon, std::size_t stop_at = 0) const;

  /// "default", "bright_star" or "" (custom arrays); max_vmag for
  /// bright_star (NaN = no limit). Used to save configurations.
  std::string source_kind;
  double source_max_vmag = 0.0;

private:
  std::vector<V> directions_;
  std::vector<double> vmag_;
  std::vector<std::int64_t> ids_;
  std::vector<std::string> names_;
};
} // namespace omni::environment
#endif
