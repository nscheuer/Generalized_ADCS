#include "ephemeris_model.hpp"
#include "../native_helpers.hpp"
#include <algorithm>
#include <cmath>
#include <limits>

namespace omni::environment {
namespace {
constexpr double kPi = 3.14159265358979323846;

// Area cut from a unit disc by a chord subtending 2 * theta.
double segment_area(double theta) {
  // The direct expression loses its cubic leading term near tangency.
  if (theta < 0.01) {
    const double t2 = theta * theta;
    return theta * t2 * (2.0 / 3.0 + t2 * (-2.0 / 15.0 + t2 * (4.0 / 315.0)));
  }
  return theta - 0.5 * std::sin(2.0 * theta);
}
} // namespace

std::tuple<double, bool, bool> eclipse_state(const Eigen::Vector3d &r,
                                             const Eigen::Vector3d &sun,
                                             double body_radius,
                                             double sun_radius) {
  const Eigen::Vector3d s = sun - r, b = -r;
  const double ds = s.norm(), db = b.norm();
  if (ds <= sun_radius || db <= body_radius) {
    return {0.0, true, false};
  }
  const double sun_angle = std::asin(std::min(1.0, sun_radius / ds));
  const double body_angle = std::asin(std::min(1.0, body_radius / db));
  const double separation = std::atan2(s.cross(b).norm(), s.dot(b));
  const double outer = body_angle + sun_angle;
  const double difference = body_angle - sun_angle;
  // Allow a few rounding errors in the three angles at exact contact.
  constexpr double roundoff = 8.0 * std::numeric_limits<double>::epsilon();
  if (separation >= outer - roundoff) {
    return {1.0, false, false};
  }
  if (separation <= std::abs(difference) + roundoff) {
    if (difference >= -roundoff * outer) {
      return {0.0, true, false};
    }
    return {std::min(1.0, -difference * outer / (sun_angle * sun_angle)), false, true};
  }

  // Triangle half-angle formulas retain the small gaps to both contacts.
  const double gap = outer - separation, span = outer + separation;
  const double left = separation - difference, right = separation + difference;
  const double sun_numerator = std::sqrt(right * gap);
  const double sun_denominator = std::sqrt(left * span);
  const double body_arc =
      2.0 * std::atan2(std::sqrt(left * gap), std::sqrt(right * span));
  const double ratio = body_angle / sun_angle;
  const double body_area = ratio * ratio * segment_area(body_arc);

  // Use the visible solar segment directly near totality.
  double illumination;
  if (sun_numerator > sun_denominator) {
    const double visible_arc = 2.0 * std::atan2(sun_denominator, sun_numerator);
    illumination = (segment_area(visible_arc) - body_area) / kPi;
  } else {
    const double covered_arc = 2.0 * std::atan2(sun_numerator, sun_denominator);
    illumination = 1.0 - (segment_area(covered_arc) + body_area) / kPi;
  }
  return {std::clamp(illumination, 0.0, 1.0), false, true};
}

} // namespace omni::environment
