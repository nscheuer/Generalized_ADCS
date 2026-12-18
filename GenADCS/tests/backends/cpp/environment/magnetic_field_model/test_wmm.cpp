#include "check.hpp"
#include "environment/native_models.hpp"
#include "helpers/math/frames/conversions.hpp"
#include "richardson.hpp"
#include <cmath>
#include <stdexcept>

using namespace omni::environment;

namespace {
// NOAA WMM2025 test values (WMM2025_TEST_VALUES.txt, published with the
// WMM2025 report): decimal year, height above the WGS84 ellipsoid [km],
// geodetic latitude and longitude [deg], X north, Y east, Z down [nT].
struct TestValue {
  double year, height_km, lat_deg, lon_deg, x, y, z;
};
constexpr TestValue kNoaa[] = {
    {2025.0, 0.0, 80.0, 0.0, 6521.6, 145.9, 54791.5},
    {2025.0, 0.0, 0.0, 120.0, 39677.8, -109.6, -10580.2},
    {2025.0, 0.0, -80.0, 240.0, 6117.5, 15751.9, -52022.5},
    {2025.0, 100.0, 80.0, 0.0, 6216.0, 92.4, 52598.8},
    {2025.0, 100.0, 0.0, 120.0, 37688.6, -96.2, -10152.1},
    {2025.0, 100.0, -80.0, 240.0, 5907.6, 14780.3, -49540.7},
    {2027.5, 0.0, 80.0, 0.0, 6500.8, 294.5, 54869.4},
    {2027.5, 0.0, 0.0, 120.0, 39701.6, -167.4, -10381.8},
    {2027.5, 0.0, -80.0, 240.0, 6200.7, 15730.3, -51783.7},
    {2027.5, 100.0, 80.0, 0.0, 6196.7, 233.8, 52670.5},
    {2027.5, 100.0, 0.0, 120.0, 37711.5, -148.7, -9969.8},
    {2027.5, 100.0, -80.0, 240.0, 5984.0, 14760.1, -49317.7},
};
constexpr double kPi = 3.14159265358979323846;
// UTC Julian dates of 2025.0 and 2027.5 (2027-07-02T12:00, half of 365 days).
double utc_jd(double year) { return year == 2025.0 ? 2460676.5 : 2461589.0; }
} // namespace

int main() {
  const WMM model;
  const double a = 6378.137, f = 1.0 / 298.257223563, e2 = f * (2.0 - f);
  for (const auto &t : kNoaa) {
    const double lat = t.lat_deg * kPi / 180.0, lon = t.lon_deg * kPi / 180.0;
    const double n = a / std::sqrt(1.0 - e2 * std::sin(lat) * std::sin(lat));
    const Eigen::Vector3d ecef =
        1000.0 * Eigen::Vector3d((n + t.height_km) * std::cos(lat) *
                                     std::cos(lon),
                                 (n + t.height_km) * std::cos(lat) *
                                     std::sin(lon),
                                 (n * (1.0 - e2) + t.height_km) *
                                     std::sin(lat));
    const double jd = utc_jd(t.year);
    // The model rotates GCRF to ECEF internally; the same rotation round-trips
    // the test point, so only the field model itself is compared.
    const Eigen::Matrix3d rot =
        omni::frames::gcrf_to_ecef_matrix(jd, jd + 69.184 / 86400.0);
    const Eigen::Vector3d b =
        1e9 * (rot * model.field(rot.transpose() * ecef, jd));
    const Eigen::Vector3d north(-std::sin(lat) * std::cos(lon),
                                -std::sin(lat) * std::sin(lon), std::cos(lat));
    const Eigen::Vector3d east(-std::sin(lon), std::cos(lon), 0.0);
    const Eigen::Vector3d down(-std::cos(lat) * std::cos(lon),
                               -std::cos(lat) * std::sin(lon), -std::sin(lat));
    // Published values are rounded to 0.1 nT.
    CHECK(std::abs(b.dot(north) - t.x) < 0.06);
    CHECK(std::abs(b.dot(east) - t.y) < 0.06);
    CHECK(std::abs(b.dot(down) - t.z) < 0.06);
  }
  const Eigen::Vector3d p(6'778'137.0, 0.0, 0.0);
  for (const double jd : {2460676.0, 2462502.5}) { // 2024-12-31T12, 2030-01-01
    bool rejected = false;
    try {
      (void)model.field(p, jd);
    } catch (const std::domain_error &) {
      rejected = true;
    }
    CHECK(rejected);
  }
  bool zero_position = false;
  try {
    (void)model.field(Eigen::Vector3d::Zero(), 2460676.5);
  } catch (const std::invalid_argument &) {
    zero_position = true;
  }
  CHECK(zero_position);
  // The analytic rate along the motion against Richardson-extrapolated
  // central differences in position and (exact, power-of-two) Julian date.
  {
    const Eigen::Vector3d r(5'100'000.0, -3'900'000.0, 2'700'000.0);
    const Eigen::Vector3d v(4'100.0, 3'800.0, -5'200.0);
    const double jd = 2461000.6875;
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
