#ifndef ADCS_OMNI_ORBITAL_STATE_HPP
#define ADCS_OMNI_ORBITAL_STATE_HPP

#include "state_types.hpp"

#include <map>
#include <memory>
#include <optional>
#include <string>
#include <utility>

namespace omni {
/// Abstract interface for querying celestial body positions at a Julian date.
class EphemerisProvider {
public:
  virtual ~EphemerisProvider() = default;
  /// Return the position vector (in meters) of a celestial body at a given Julian date.
  virtual Vector3 position(int body_id, double julian_date) const = 0;
};

/// Spacecraft orbital state with Cartesian vectors, epoch, and optional ephemeris.
struct OrbitalState {
  /// Optional Cartesian position vector in meters.
  std::optional<Vector3> position;
  /// Optional Cartesian velocity vector in m/s.
  std::optional<Vector3> velocity;
  /// Epoch Julian date.
  double julian_date;
  /// Optional ephemeris provider for celestial body queries.
  std::shared_ptr<const EphemerisProvider> ephemeris;
  /// Cached celestial body positions keyed by body name.
  std::map<std::string, Vector3> body_positions;
  /// Optional classical Keplerian orbital elements.
  std::optional<KeplerianElements> keplerian_elements;

  /// Construct an OrbitalState from optional Cartesian vectors, epoch, Keplerian elements, and ephemeris.
  OrbitalState(
      const std::optional<Vector3> &position_value,
      const std::optional<Vector3> &velocity_value, double julian_date_value,
      const std::optional<KeplerianElements> &elements = std::nullopt,
      std::shared_ptr<const EphemerisProvider> ephemeris_value = nullptr);
  /// Return the Cartesian position vector in meters.
  Vector3 cartesian_position() const;
  /// Return the Cartesian velocity vector in m/s.
  Vector3 cartesian_velocity() const;
  /// Return the cached or ephemeris-computed position of a celestial body.
  Vector3 body_position(const std::string &cache_key, int body_id);
  /// Evaluate a TLE with SGP4 at @p julian_date (UTC; default the TLE epoch)
  /// and return the GCRF state in metres and m/s.
  static OrbitalState from_tle(const std::string &line1, const std::string &line2,
                               std::optional<double> julian_date = std::nullopt);
  /// Format the osculating state as an approximate TLE with B* = 0 (not an
  /// SGP4 fit; see omni::propagation::fit_tle).
  std::pair<std::string, std::string> to_tle(int satellite_number = 99999,
                                             char classification = 'U') const;
};
} // namespace omni

#endif // ADCS_OMNI_ORBITAL_STATE_HPP
