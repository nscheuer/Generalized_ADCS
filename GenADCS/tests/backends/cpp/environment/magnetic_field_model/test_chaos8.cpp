#include "check.hpp"
#include "environment/native_models.hpp"
#include "richardson.hpp"
#include <cmath>
#include <stdexcept>

using namespace omni::environment;

int main() {
  const Eigen::Vector3d p(6'778'137.0, 0.0, 0.0);
  const CHAOS8 core(false), full(true);
  const Eigen::Vector3d core_field = core.field(p, 2458849.5);
  const Eigen::Vector3d full_field = full.field(p, 2458849.5);
  CHECK(core_field.allFinite() && core_field.norm() > 1e-5 &&
        core_field.norm() < 7e-5);
  CHECK(full_field.allFinite() && (full_field - core_field).norm() > 0.0);
  bool out_of_range = false;
  try {
    (void)core.field(p, 2378496.5);
  } catch (const std::invalid_argument &) {
    out_of_range = true;
  }
  CHECK(out_of_range);
  // The analytic rate along the motion against Richardson-extrapolated
  // central differences in position and (exact, power-of-two) Julian date.
  {
    const Eigen::Vector3d r(5'100'000.0, -3'900'000.0, 2'700'000.0);
    const Eigen::Vector3d v(4'100.0, 3'800.0, -5'200.0);
    const double jd = 2458849.8125;
    const auto [b, b_dot] = core.field_and_rate_inertial_tesla(r, v, jd);
    CHECK((b - core.field(r, jd)).norm() <= 1e-15 * b.norm());
    const Eigen::Vector3d along_orbit = richardson_derivative(
        [&](double s) { return Eigen::Vector3d(core.field(r + v * s, jd)); }, 2.0, 6);
    const Eigen::Vector3d in_time =
        richardson_derivative(
            [&](double days) { return Eigen::Vector3d(core.field(r, jd + days)); },
            std::ldexp(1.0, -12), 5) /
        86400.0;
    CHECK((b_dot - along_orbit - in_time).norm() < 1e-8 * b_dot.norm());
    bool rejected = false;
    try {
      (void)core.field_and_rate_inertial_tesla(r, Eigen::Vector3d(std::nan(""), 0.0, 0.0), jd);
    } catch (const std::invalid_argument &) {
      rejected = true;
    }
    CHECK(rejected);
  }

  // The analytic rate along the motion against Richardson-extrapolated
  // central differences in position and (exact, power-of-two) Julian date.
  {
    const Eigen::Vector3d r(5'100'000.0, -3'900'000.0, 2'700'000.0);
    const Eigen::Vector3d v(4'100.0, 3'800.0, -5'200.0);
    const double jd = 2458849.8125;
    const auto [b, b_dot] = full.field_and_rate_inertial_tesla(r, v, jd);
    CHECK((b - full.field(r, jd)).norm() <= 1e-15 * b.norm());
    const Eigen::Vector3d along_orbit = richardson_derivative(
        [&](double s) { return Eigen::Vector3d(full.field(r + v * s, jd)); }, 0.25, 6);
    const Eigen::Vector3d in_time =
        richardson_derivative(
            [&](double days) { return Eigen::Vector3d(full.field(r, jd + days)); },
            std::ldexp(1.0, -14), 5) /
        86400.0;
    CHECK((b_dot - along_orbit - in_time).norm() < 1e-8 * b_dot.norm());
    bool rejected = false;
    try {
      (void)full.field_and_rate_inertial_tesla(r, Eigen::Vector3d(std::nan(""), 0.0, 0.0), jd);
    } catch (const std::invalid_argument &) {
      rejected = true;
    }
    CHECK(rejected);
  }
  return 0;
}
