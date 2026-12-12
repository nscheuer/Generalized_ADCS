#include "orbital_state.hpp"

#include "state_validation.hpp"
#include "../propagation/orbital_propagators/tle.hpp"
#include "../helpers/math/time/conversions.hpp"

#include <cmath>
#include <stdexcept>
#include <utility>

namespace omni {
namespace {
constexpr double kKmToM = 1000.0;
} // namespace

OrbitalState::OrbitalState(
    const std::optional<Vector3> &position_value,
    const std::optional<Vector3> &velocity_value, double julian_date_value,
    const std::optional<KeplerianElements> &elements,
    std::shared_ptr<const EphemerisProvider> ephemeris_value)
    : position(position_value), velocity(velocity_value),
      julian_date(julian_date_value), ephemeris(std::move(ephemeris_value)),
      body_positions_julian_date(julian_date),
      body_positions_ephemeris(ephemeris), keplerian_elements(elements) {
  if (!std::isfinite(julian_date)) {
    throw std::invalid_argument("julian_date must be finite");
  }
  if (position.has_value()) {
    detail::require_finite(position.value(), "position");
  }
  if (velocity.has_value()) {
    detail::require_finite(velocity.value(), "velocity");
  }
}

Vector3 OrbitalState::cartesian_position() const {
  if (!position.has_value() || !velocity.has_value()) {
    throw std::logic_error(
        "Keplerian to Cartesian conversion is not implemented");
  }
  return position.value();
}

Vector3 OrbitalState::cartesian_velocity() const {
  if (!position.has_value() || !velocity.has_value()) {
    throw std::logic_error(
        "Keplerian to Cartesian conversion is not implemented");
  }
  return velocity.value();
}

Vector3 OrbitalState::body_position(const std::string &cache_key, int body_id) {
  if (body_positions_julian_date != julian_date ||
      body_positions_ephemeris != ephemeris) {
    body_positions.clear();
    body_positions_julian_date = julian_date;
    body_positions_ephemeris = ephemeris;
  }
  const auto cached = body_positions.find(cache_key);
  if (cached != body_positions.end()) {
    return cached->second;
  }
  if (!ephemeris) {
    throw std::logic_error("an ephemeris must be configured");
  }
  Vector3 result =
      kKmToM * ephemeris->position(body_id, time::utc_jd_to_tdb_jd(julian_date));
  detail::require_finite(result, "body position");
  body_positions.emplace(cache_key, result);
  return result;
}
OrbitalState OrbitalState::from_tle(const std::string &line1,
                                    const std::string &line2,
                                    std::optional<double> julian_date) {
  const propagation::Sgp4Record record = propagation::tle_record(line1, line2);
  const double jd = julian_date.value_or(record.elements.epoch_jd);
  Vector3 position_m, velocity_m_s;
  propagation::throw_if_sgp4_error(
      propagation::sgp4_gcrf(record, jd, position_m, velocity_m_s));
  return OrbitalState(position_m, velocity_m_s, jd);
}

std::pair<std::string, std::string>
OrbitalState::to_tle(int satellite_number, char classification) const {
  return propagation::osculating_tle(cartesian_position(), cartesian_velocity(),
                                     julian_date, satellite_number,
                                     classification);
}
} // namespace omni
