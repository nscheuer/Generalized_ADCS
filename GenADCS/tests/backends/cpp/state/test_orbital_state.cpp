#include "check.hpp"
#include "environment/native_models.hpp"
#include "orbital_state.hpp"

#include <array>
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

class DE421Ephemeris final : public EphemerisProvider {
public:
  Vector3 position(int body_id, double julian_date) const override {
    return model.position(body_id, julian_date);
  }

  omni::environment::DE421 model;
};

struct ReferenceBodyPositions {
  double julian_date;
  std::array<double, 3> sun;
  std::array<double, 3> moon;
};

// Earth-centered geometric DE421 positions [m] at UTC epochs, from skyfield
// 1.55 ((planets[body] - planets["earth"]).at(ts.utc(...))), which agrees with
// a direct jplephem 2.24 evaluation at the same TDB to 3e-5 m.
const std::array<ReferenceBodyPositions, 5> kReference{{
    // 2000-01-01 12:00:00 UTC
    {2451545.0,
     {26500945939.68152, -132757095281.54182, -57556578789.70814},
     {-291567077.19938827, -266759581.68177307, -76121826.45191997}},
    // 2015-06-30 18:00:00 UTC
    {2457204.25,
     {-22285898657.654213, 138029481012.1382, 59838149107.21806},
     {-58343186.8047826, -356029118.214339, -119190499.97474998}},
    // 2020-03-20 03:45:00 UTC
    {2458928.65625,
     {148985362475.2461, -656327978.8272297, -285229385.91299105},
     {273436922.1352041, -258089786.05053458, -135914068.99482548}},
    // 2024-10-02 18:45:00 UTC
    {2460586.28125,
     {-147556178069.057, -23193103374.585884, -10053007870.017498},
     {-400717181.7148328, -61853935.99290773, -29230344.619490206}},
    // 2030-12-21 06:00:00 UTC
    {2462856.75,
     {-2651219005.301361, -135010952420.00002, -58523358776.15565},
     {-278614822.4926819, -211377848.77574444, -107956429.93348092}},
}};
// One double step of a TDB Julian date is 40 microseconds: 1.2 m of Sun motion
// and 0.04 m of Moon motion. Evaluating at UTC instead of TDB moves the Sun by
// about 2000 km and the Moon by about 70 km.
constexpr double kSunToleranceM = 10.0;
constexpr double kMoonToleranceM = 1.0;
// TDB - UTC at JD 2451545.0 UTC (skyfield): 32 leap seconds + 32.184 s - 0.1 ms.
constexpr double kTdbJd = 2451545.0 + 64.18390426 / 86400.0;

double distance(const Vector3 &value, const std::array<double, 3> &reference) {
  return (value - Vector3(reference[0], reference[1], reference[2])).norm();
}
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
  // The provider is queried at TDB and returns km; the state returns meters.
  const Vector3 sun = with_ephemeris.body_position("str:sun", 0);
  CHECK(sun[0] == 0 && std::abs(sun[1] - 1000.0 * kTdbJd) < 1e-6 && sun[2] == 0);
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

  // The cache follows the epoch and the ephemeris provider.
  with_ephemeris.julian_date += 10.0;
  const Vector3 moved = with_ephemeris.body_position("str:sun", 0);
  CHECK(ephemeris->calls == 3);
  CHECK(std::abs(moved[1] - sun[1] - 10.0 * 1000.0) < 1e-5);
  CHECK(with_ephemeris.body_positions.size() == 1);
  CHECK(with_ephemeris.body_position("str:sun", 0) == moved);
  CHECK(ephemeris->calls == 3);
  auto replacement = std::make_shared<CountingEphemeris>();
  with_ephemeris.ephemeris = replacement;
  (void)with_ephemeris.body_position("str:sun", 0);
  CHECK(ephemeris->calls == 3 && replacement->calls == 1);

  const auto de421 = std::make_shared<DE421Ephemeris>();
  for (const auto &reference : kReference) {
    OrbitalState state(position, velocity, reference.julian_date, std::nullopt,
                       de421);
    CHECK(distance(state.body_position("sun", 0), reference.sun) <
          kSunToleranceM);
    CHECK(distance(state.body_position("moon", 2), reference.moon) <
          kMoonToleranceM);
    CHECK(state.body_position("earth", 1).norm() == 0.0);
  }
}
