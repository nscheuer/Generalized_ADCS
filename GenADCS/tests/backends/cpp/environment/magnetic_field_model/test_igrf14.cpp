#include "check.hpp"
#include "environment/native_models.hpp"
#include "richardson.hpp"
#include <cmath>
#include <stdexcept>

using namespace omni::environment;

int main() {
  const IGRF14 model;
  const Eigen::Vector3d p(6'778'137.0, 0.0, 0.0);
  const Eigen::Vector3d field = model.field(p, 2458849.5);
  CHECK(field.allFinite() && field.norm() > 1e-5 && field.norm() < 7e-5);
  CHECK((field - model.field(p, 2458849.5)).norm() == 0.0);
  bool old_epoch = false;
  try {
    (void)model.field(p, 2414650.5);
  } catch (const std::invalid_argument &) {
    old_epoch = true;
  }
  CHECK(old_epoch);
  bool zero_position = false;
  try {
    (void)model.field(Eigen::Vector3d::Zero(), 2458849.5);
  } catch (const std::invalid_argument &) {
    zero_position = true;
  }
  CHECK(zero_position);
  // The analytic rate along the motion against Richardson-extrapolated
  // central differences in position and (exact, power-of-two) Julian date.
  {
    const Eigen::Vector3d r(5'100'000.0, -3'900'000.0, 2'700'000.0);
    const Eigen::Vector3d v(4'100.0, 3'800.0, -5'200.0);
    const double jd = 2458849.8125;
    const auto [b, b_dot] = model.field_and_rate_inertial_tesla(r, v, jd);
    CHECK((b - model.field(r, jd)).norm() <= 1e-15 * b.norm());
    const Eigen::Vector3d along_orbit = richardson_derivative(
        [&](double s) { return Eigen::Vector3d(model.field(r + v * s, jd)); }, 4.0, 6);
    const Eigen::Vector3d in_time =
        richardson_derivative(
            [&](double days) { return Eigen::Vector3d(model.field(r, jd + days)); },
            std::ldexp(1.0, -8), 5) /
        86400.0;
    CHECK((b_dot - along_orbit - in_time).norm() < 1e-8 * b_dot.norm());
    bool rejected = false;
    try {
      (void)model.field_and_rate_inertial_tesla(r, Eigen::Vector3d(std::nan(""), 0.0, 0.0), jd);
    } catch (const std::invalid_argument &) {
      rejected = true;
    }
    CHECK(rejected);
  }
  return 0;
}
