#include "orbital_state.hpp"

#include "state_validation.hpp"
#include "../propagation/orbital_propagators/tle.hpp"
#include "../helpers/math/time/conversions.hpp"

#include <Eigen/Geometry>

#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace omni {
namespace {
constexpr double kKmToM = 1000.0;

// Tolerance on the eccentricity (dimensionless) and on |n|/|h| below which an
// orbit is treated as circular or equatorial (same values as GenADCS 0.2.2).
constexpr double kSingularTolerance = 1e-12;
// Wrapped angles within this many radians of 2*pi are snapped to 0.
constexpr double kWrapSnap = 1e-9;
constexpr double kTwoPi = 6.28318530717958647692;

// Wrap to [0, 2*pi) and snap values within rounding of 2*pi back to 0.
double wrap_angle(double angle) {
  double wrapped = std::fmod(angle, kTwoPi);
  if (wrapped < 0.0) {
    wrapped += kTwoPi;
  }
  return (kTwoPi - wrapped < kWrapSnap) ? 0.0 : wrapped;
}

void require_mu(double mu) {
  if (!std::isfinite(mu) || mu <= 0.0) {
    throw std::invalid_argument(
        "gravitational parameter must be positive and finite");
  }
}
} // namespace

std::pair<Vector3, Vector3> keplerian_to_cartesian(const KeplerianElements &elements,
                                                   double mu) {
  // Perifocal (PQW) form of Vallado, Fundamentals of Astrodynamics and
  // Applications, 4th ed., 2013, Algorithm 10 (COE2RV).
  require_mu(mu);
  if (!elements.allFinite()) {
    throw std::invalid_argument("Keplerian elements must be finite");
  }
  const double a = elements[0];
  const double e = elements[1];
  const double inc = elements[2];
  const double raan = elements[3];
  const double argp = elements[4];
  const double nu = elements[5];
  if (e < 0.0) {
    throw std::invalid_argument("eccentricity must be non-negative");
  }
  const double p = a * (1.0 - e * e);
  if (!std::isfinite(p) || p <= 0.0) {
    throw std::invalid_argument(
        "semi_major_axis and eccentricity must yield a positive semi-latus "
        "rectum");
  }
  const double sin_nu = std::sin(nu);
  const double cos_nu = std::cos(nu);
  const double denom = 1.0 + e * cos_nu;
  if (!std::isfinite(denom) || denom <= 0.0) {
    throw std::invalid_argument("true_anomaly is out of bounds for orbit");
  }
  const double r = p / denom;
  const double sqrt_mu_p = std::sqrt(mu / p);
  const double r_p = r * cos_nu;
  const double r_q = r * sin_nu;
  const double v_p = -sqrt_mu_p * sin_nu;
  const double v_q = sqrt_mu_p * (e + cos_nu);
  const double sin_i = std::sin(inc);
  const double cos_i = std::cos(inc);
  const double sin_o = std::sin(raan);
  const double cos_o = std::cos(raan);
  const double sin_w = std::sin(argp);
  const double cos_w = std::cos(argp);
  Vector3 p_vec;
  p_vec << cos_o * cos_w - sin_o * sin_w * cos_i,
      sin_o * cos_w + cos_o * sin_w * cos_i, sin_w * sin_i;
  Vector3 q_vec;
  q_vec << -cos_o * sin_w - sin_o * cos_w * cos_i,
      -sin_o * sin_w + cos_o * cos_w * cos_i, cos_w * sin_i;
  return {p_vec * r_p + q_vec * r_q, p_vec * v_p + q_vec * v_q};
}

KeplerianElements cartesian_to_keplerian(const Vector3 &position,
                                         const Vector3 &velocity, double mu) {
  // Vallado, Fundamentals of Astrodynamics and Applications, 4th ed., 2013,
  // Algorithm 9 (RV2COE), with the GenADCS 0.2.2 singular-orbit convention:
  // undefined angles are 0 and the remaining angle keeps the state.
  require_mu(mu);
  if (!position.allFinite() || !velocity.allFinite()) {
    throw std::invalid_argument("position and velocity must be finite");
  }
  const double r_norm = position.norm();
  if (r_norm == 0.0) {
    throw std::invalid_argument("position must be nonzero");
  }
  const Vector3 h = position.cross(velocity);
  const double h_norm = h.norm();
  if (h_norm == 0.0) {
    throw std::invalid_argument(
        "Keplerian elements are undefined for a radial state");
  }
  const double potential = mu / r_norm;
  const double energy = 0.5 * velocity.squaredNorm() - potential;
  // Near escape speed the two terms can cancel to either sign.
  if (!std::isfinite(energy) ||
      energy >= -8.0 * std::numeric_limits<double>::epsilon() * potential) {
    throw std::invalid_argument(
        "classical elliptic elements require a bound orbit");
  }
  const double a = -mu / (2.0 * energy);
  const Vector3 e_vec = velocity.cross(h) / mu - position / r_norm;
  const double e = e_vec.norm();
  const Vector3 node(-h[1], h[0], 0.0);
  // atan2(|n|, h_z) = acos(h_z/|h|) but keeps inclinations below ~1e-8 rad
  // (and within ~1e-8 rad of pi) that acos rounds to exactly 0 (or pi).
  const double inc = std::atan2(node.norm(), h[2]);
  const bool equatorial = node.norm() <= kSingularTolerance * h_norm;
  // Sense of motion about +z (only used when equatorial).
  const double direction = h[2] >= 0.0 ? 1.0 : -1.0;
  const double raan = equatorial ? 0.0 : std::atan2(node[1], node[0]);
  double argp = 0.0;
  double nu = 0.0;
  if (e > kSingularTolerance) {
    if (equatorial) {
      // Longitude of periapsis from +x, in the orbit's own sense.
      argp = std::atan2(direction * e_vec[1], e_vec[0]);
    } else {
      argp = std::atan2(node.cross(e_vec).dot(h) / h_norm, node.dot(e_vec));
    }
    nu = std::atan2(e_vec.cross(position).dot(h) / h_norm, e_vec.dot(position));
  } else if (equatorial) {
    // True longitude from +x, in the orbit's own sense.
    nu = std::atan2(direction * position[1], position[0]);
  } else {
    // Argument of latitude from the ascending node.
    nu = std::atan2(node.cross(position).dot(h) / h_norm, node.dot(position));
  }
  KeplerianElements elements;
  elements << a, e, inc, wrap_angle(raan), wrap_angle(argp), wrap_angle(nu);
  return elements;
}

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

std::pair<Vector3, Vector3> OrbitalState::cartesian() const {
  if (position.has_value() && velocity.has_value()) {
    return {position.value(), velocity.value()};
  }
  if (!keplerian_elements.has_value()) {
    throw std::logic_error(
        "orbital state has neither Cartesian vectors nor Keplerian elements");
  }
  return keplerian_to_cartesian(keplerian_elements.value(), kEarthMu);
}

Vector3 OrbitalState::cartesian_position() const { return cartesian().first; }

Vector3 OrbitalState::cartesian_velocity() const { return cartesian().second; }

KeplerianElements OrbitalState::to_keplerian(double mu) const {
  const auto state = cartesian();
  return cartesian_to_keplerian(state.first, state.second, mu);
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
