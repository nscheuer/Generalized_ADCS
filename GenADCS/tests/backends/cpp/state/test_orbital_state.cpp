#include "check.hpp"
#include "orbital_state.hpp"

#include <cmath>
#include <limits>
#include <memory>

using namespace omni;

namespace {
class CountingEphemeris final : public EphemerisProvider {
public:
  Vector3 position(int body_id, double julian_date) const override {
    ++calls;
    Vector3 result;
    result << static_cast<double>(body_id), julian_date,
        -static_cast<double>(body_id);
    return result;
  }

  mutable int calls = 0;
};
} // namespace

int main() {
  Vector3 position;
  position << 7e6, 0, 0;
  Vector3 velocity;
  velocity << 0, 7.5e3, 0;
  OrbitalState orbit(position, velocity, 2451545.0);
  CHECK(orbit.cartesian_position()[0] == 7e6);
  CHECK(orbit.cartesian_velocity()[1] == 7.5e3);
  position[0] = 1;
  CHECK(orbit.cartesian_position()[0] == 7e6);
  CHECK(!orbit.ephemeris);
  CHECK(orbit.body_positions.empty());

  expect_throw<std::invalid_argument>([&] {
    OrbitalState bad(position, velocity,
                     std::numeric_limits<double>::infinity());
  });
  Vector3 invalid = position;
  invalid[0] = std::numeric_limits<double>::quiet_NaN();
  expect_throw<std::invalid_argument>(
      [&] { OrbitalState bad(invalid, velocity, 2451545.0); });
  invalid = velocity;
  invalid[1] = std::numeric_limits<double>::infinity();
  expect_throw<std::invalid_argument>(
      [&] { OrbitalState bad(position, invalid, 2451545.0); });

  OrbitalState keplerian(std::nullopt, std::nullopt, 2451545.0);
  expect_throw<std::logic_error>([&] { (void)keplerian.cartesian_position(); });
  expect_throw<std::logic_error>([&] { (void)keplerian.cartesian_velocity(); });
  expect_throw<std::logic_error>(
      [&] { (void)keplerian.body_position("sun", 0); });

  auto ephemeris = std::make_shared<CountingEphemeris>();
  OrbitalState with_ephemeris(position, velocity, 2451545.0, std::nullopt,
                              ephemeris);
  const Vector3 sun = with_ephemeris.body_position("str:sun", 0);
  CHECK(sun[0] == 0 && sun[1] == 2451545.0 && sun[2] == 0);
  CHECK(with_ephemeris.body_position("str:sun", 0) == sun);
  CHECK(ephemeris->calls == 1);
  (void)with_ephemeris.body_position("int:0", 0);
  CHECK(ephemeris->calls == 2);
  CHECK(with_ephemeris.body_positions.size() == 2);

  // from_tle: reference is Skyfield 1.55 EarthSatellite.at GCRS position of
  // SGP4-VER case 00005 at its epoch (tests/conformance/propagation/sgp4_reference.py).
  const std::string l1 =
      "1 00005U 58002B   00179.78495062  .00000023  00000-0  28098-4 0  4753";
  const std::string l2 =
      "2 00005  34.2682 348.7242 1859667 331.7664  19.3264 10.82419157413667";
  const OrbitalState tle_state = OrbitalState::from_tle(l1, l2);
  CHECK(std::abs(tle_state.julian_date - 2451723.28495062) < 1e-9);
  const Vector3 tle_expected(7022312.4694, -1400849.3105, -110.8066);
  CHECK((tle_state.cartesian_position() - tle_expected).norm() <
        0.17 * 3.14159265358979323846 / 648000.0 * tle_expected.norm() + 1.0);
  // to_tle formats the osculating elements in the 0.2.2 layout (B* = 0).
  const auto lines = tle_state.to_tle(5, 'U');
  CHECK(lines.first.rfind(
            "1 00005U 00000A   00179.78495062  .00000000  00000-0  00000-0 0  999", 0) == 0);
  CHECK(lines.second.rfind("2 00005 ", 0) == 0);
  CHECK(lines.first.size() == 69 && lines.second.size() == 69);
  expect_throw<std::invalid_argument>(
      [&] { (void)OrbitalState::from_tle(l1.substr(0, 68) + "4", l2); });
}
