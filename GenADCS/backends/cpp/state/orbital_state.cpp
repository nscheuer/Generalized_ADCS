#include "orbital_state.hpp"

#include "state_validation.hpp"
#include "../helpers/math/time/conversions.hpp"

#include <cmath>
#include <stdexcept>
#include <utility>

namespace omni {
namespace {
constexpr double kKmToM = 1000.0;
constexpr double kEarthMu = 3.986004418e14;

// Convert classical Keplerian elements [a, e, i, raan, argp, nu] to ECI
// position (m) and velocity (m/s), matching the Python and Rust backends.
std::pair<Vector3, Vector3> keplerian_to_cartesian(
    const KeplerianElements &elements, double mu = kEarthMu) {
  if (!std::isfinite(mu) || mu <= 0.0) {
    throw std::invalid_argument(
        "gravitational parameter must be positive and finite");
  }
  for (int k = 0; k < 6; ++k) {
    if (!std::isfinite(elements(k))) {
      throw std::invalid_argument("Keplerian elements must be finite");
    }
  }
  const double a = elements(0);
  const double e = elements(1);
  const double inc = elements(2);
  const double raan = elements(3);
  const double argp = elements(4);
  const double nu = elements(5);
  if (e < 0.0) {
    throw std::invalid_argument("eccentricity must be non-negative");
  }
  const double p = a * (1.0 - e * e);
  if (!std::isfinite(p) || p <= 0.0) {
    throw std::invalid_argument(
        "semi_major_axis and eccentricity must yield a positive semi-latus rectum");
  }
  const double cos_nu = std::cos(nu);
  const double sin_nu = std::sin(nu);
  const double denom = 1.0 + e * cos_nu;
  if (!std::isfinite(denom) || denom <= 0.0) {
    throw std::invalid_argument("true_anomaly is out of bounds for orbit");
  }
  const double r_mag = p / denom;
  const double v_scale = std::sqrt(mu / p);
  const Vector3 r_pf(r_mag * cos_nu, r_mag * sin_nu, 0.0);
  const Vector3 v_pf(-v_scale * sin_nu, v_scale * (e + cos_nu), 0.0);

  const double cO = std::cos(raan), sO = std::sin(raan);
  const double ci = std::cos(inc), si = std::sin(inc);
  const double cw = std::cos(argp), sw = std::sin(argp);
  const Vector3 row0(cO * cw - sO * sw * ci, -cO * sw - sO * cw * ci, sO * si);
  const Vector3 row1(sO * cw + cO * sw * ci, -sO * sw + cO * cw * ci, -cO * si);
  const Vector3 row2(sw * si, cw * si, ci);

  return {Vector3(row0.dot(r_pf), row1.dot(r_pf), row2.dot(r_pf)),
          Vector3(row0.dot(v_pf), row1.dot(v_pf), row2.dot(v_pf))};
}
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
  if (position.has_value() && velocity.has_value()) {
    return position.value();
  }
  if (keplerian_elements.has_value()) {
    return keplerian_to_cartesian(*keplerian_elements).first;
  }
  throw std::logic_error(
      "orbital state has neither Cartesian vectors nor Keplerian elements");
}

Vector3 OrbitalState::cartesian_velocity() const {
  if (position.has_value() && velocity.has_value()) {
    return velocity.value();
  }
  if (keplerian_elements.has_value()) {
    return keplerian_to_cartesian(*keplerian_elements).second;
  }
  throw std::logic_error(
      "orbital state has neither Cartesian vectors nor Keplerian elements");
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
} // namespace omni
