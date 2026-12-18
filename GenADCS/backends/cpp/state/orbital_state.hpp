#ifndef ADCS_OMNI_ORBITAL_STATE_HPP
#define ADCS_OMNI_ORBITAL_STATE_HPP

#include "../helpers/earth_constants.hpp"
#include "state_types.hpp"

#include <map>
#include <memory>
#include <optional>
#include <string>
#include <utility>

namespace omni {
/// Standard Earth gravitational parameter $\mu$ in m^3/s^2, the IERS
/// Conventions (2010) section 1.2 TT-compatible value.
inline constexpr double kEarthMu = omni::constants::EARTH_MU_M3_S2;

/// Convert classical Keplerian elements `[a, e, i, raan, argp, nu]` (m, rad) to
/// Cartesian `(position, velocity)` (Vallado 2013, Algorithm 10, COE2RV).
/// Throws std::invalid_argument for elements that do not describe a conic.
std::pair<Vector3, Vector3> keplerian_to_cartesian(const KeplerianElements &elements,
                                                   double mu);

/// Convert a Cartesian state (m, m/s) to classical elliptic elements
/// `[a, e, i, raan, argp, nu]` (Vallado 2013, Algorithm 9, RV2COE), with the
/// GenADCS 0.2.2 convention for circular and equatorial orbits. Throws
/// std::invalid_argument for a zero position, a radial state or an unbound orbit.
KeplerianElements cartesian_to_keplerian(const Vector3 &position,
                                         const Vector3 &velocity, double mu);

/// Abstract interface for querying celestial body positions at a Julian date.
class EphemerisProvider {
public:
  virtual ~EphemerisProvider() = default;
  /// Return the Earth-centered position vector (in km) of a celestial body at a given TDB Julian date.
  virtual Vector3 position(int body_id, double julian_date) const = 0;
};

/// Spacecraft orbital state with Cartesian vectors, epoch, and optional ephemeris.
struct OrbitalState {
  /// Optional Cartesian position vector in meters.
  std::optional<Vector3> position;
  /// Optional Cartesian velocity vector in m/s.
  std::optional<Vector3> velocity;
  /// Epoch Julian date (UTC).
  double julian_date;
  /// Optional ephemeris provider for celestial body queries.
  std::shared_ptr<const EphemerisProvider> ephemeris;
  /// Cached celestial body positions in meters keyed by body name.
  std::map<std::string, Vector3> body_positions;
  /// Epoch Julian date the cached body positions were computed for.
  double body_positions_julian_date;
  /// Ephemeris provider the cached body positions were computed with.
  std::shared_ptr<const EphemerisProvider> body_positions_ephemeris;
  /// Optional classical Keplerian orbital elements.
  std::optional<KeplerianElements> keplerian_elements;
  /// Standalone SGP4's rounded UTC Julian date and signed remainder in seconds.
  std::optional<std::pair<double, double>> sgp4_epoch;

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
  /// Return the Cartesian `(position, velocity)`, converting Keplerian elements
  /// with kEarthMu when the state has no vectors.
  std::pair<Vector3, Vector3> cartesian() const;
  /// Return the classical elements `[a, e, i, raan, argp, nu]` of the state.
  KeplerianElements to_keplerian(double mu = kEarthMu) const;
  /// Return the Earth-centered position (in meters) of a celestial body at the state epoch.
  /// The UTC epoch is converted to TDB for the ephemeris query; the cache is cleared when the epoch or ephemeris changes.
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
