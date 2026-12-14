#include "check.hpp"
#include "environment/native_models.hpp"
#include "orbital_state.hpp"

#include <Eigen/Geometry>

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

constexpr double kMu = 3.986004415e14;
constexpr double kPi = 3.14159265358979323846;

double angle_error(double actual, double expected) {
  return std::abs(std::remainder(actual - expected, 2.0 * kPi));
}

bool close(double actual, double expected, double rel) {
  return std::abs(actual - expected) <= rel * std::abs(expected);
}

Vector3 vec(double x, double y, double z) {
  Vector3 out;
  out << x, y, z;
  return out;
}

KeplerianElements elements_of(double a, double e, double i, double node,
                              double argp, double nu) {
  KeplerianElements out;
  out << a, e, i, node, argp, nu;
  return out;
}

// Keplerian -> Cartesian against vis-viva, |h| and closed-form circular states.
void test_keplerian_to_cartesian() {
  const double a = 7.0e6;
  const double e = 0.01;
  const double inc = 0.2;
  OrbitalState orbit(std::nullopt, std::nullopt, 2451545.0,
                     elements_of(a, e, inc, 0.3, 0.4, 0.5));
  CHECK(!orbit.position.has_value() && !orbit.velocity.has_value());
  const Vector3 r = orbit.cartesian_position();
  const Vector3 v = orbit.cartesian_velocity();
  CHECK(close(v.squaredNorm(), kMu * (2.0 / r.norm() - 1.0 / a), 1e-13));
  const Vector3 h = r.cross(v);
  CHECK(close(h.norm(), std::sqrt(kMu * a * (1.0 - e * e)), 1e-13));
  CHECK(std::abs(std::acos(h[2] / h.norm()) - inc) < 1e-12);
  CHECK(close(r.norm(), a * (1.0 - e * e) / (1.0 + e * std::cos(0.5)), 1e-14));

  const double vc = std::sqrt(kMu / a);
  const auto equatorial =
      keplerian_to_cartesian(elements_of(a, 0, 0, 0, 0, 0), kMu);
  CHECK((equatorial.first - vec(a, 0, 0)).norm() < 1e-6);
  CHECK((equatorial.second - vec(0, vc, 0)).norm() < 1e-9);
  const auto polar = keplerian_to_cartesian(
      elements_of(a, 0, kPi / 2, kPi / 2, 0, 0), kMu);
  CHECK((polar.first - vec(0, a, 0)).norm() < 1e-6);
  CHECK((polar.second - vec(0, 0, vc)).norm() < 1e-9);

  expect_throw<std::invalid_argument>(
      [&] { (void)keplerian_to_cartesian(elements_of(a, -0.1, 0, 0, 0, 0), kMu); });
  expect_throw<std::invalid_argument>(
      [&] { (void)keplerian_to_cartesian(elements_of(a, 1.0, 0, 0, 0, 0), kMu); });
  expect_throw<std::invalid_argument>([&] {
    (void)keplerian_to_cartesian(elements_of(-a, 2.0, 0, 0, 0, kPi), kMu);
  });
  expect_throw<std::invalid_argument>(
      [&] { (void)keplerian_to_cartesian(elements_of(a, 0, 0, 0, 0, 0), 0.0); });
  OrbitalState invalid(std::nullopt, std::nullopt, 2451545.0,
                       elements_of(a, -0.1, 0, 0, 0, 0));
  expect_throw<std::invalid_argument>([&] { (void)invalid.cartesian_position(); });
}

// Cartesian -> Keplerian on hand-built states with closed-form elements.
void test_cartesian_to_keplerian() {
  const double a = 7.0e6;
  const double vc = std::sqrt(kMu / a);
  for (double theta : {0.0, 0.7, 2.5, 4.0, 6.0}) {
    // Circular equatorial, prograde: true longitude from +x.
    KeplerianElements k = cartesian_to_keplerian(
        vec(a * std::cos(theta), a * std::sin(theta), 0),
        vec(-vc * std::sin(theta), vc * std::cos(theta), 0), kMu);
    CHECK(close(k[0], a, 1e-13) && k[1] < 1e-12);
    CHECK(k[2] == 0.0 && k[3] == 0.0 && k[4] == 0.0);
    CHECK(angle_error(k[5], theta) < 1e-12);
    // Retrograde: true longitude measured clockwise.
    k = cartesian_to_keplerian(
        vec(a * std::cos(theta), -a * std::sin(theta), 0),
        vec(-vc * std::sin(theta), -vc * std::cos(theta), 0), kMu);
    CHECK(std::abs(k[2] - kPi) < 1e-15 && k[3] == 0.0 && k[4] == 0.0);
    CHECK(angle_error(k[5], theta) < 1e-12);
  }
  for (double u : {0.0, 0.4, 2.0, 5.5}) {
    // Polar circular, node on +x: true anomaly is the argument of latitude.
    const KeplerianElements k = cartesian_to_keplerian(
        vec(a * std::cos(u), 0, a * std::sin(u)),
        vec(-vc * std::sin(u), 0, vc * std::cos(u)), kMu);
    CHECK(close(k[0], a, 1e-13) && k[1] < 1e-12);
    CHECK(std::abs(k[2] - kPi / 2) < 1e-15 && k[3] == 0.0 && k[4] == 0.0);
    CHECK(angle_error(k[5], u) < 1e-12);
  }
  const double sma = 8.0e6;
  const double ecc = 0.2;
  const double rp = sma * (1.0 - ecc);
  const double vp = std::sqrt(kMu / (sma * (1.0 - ecc * ecc))) * (1.0 + ecc);
  for (double varpi : {0.0, 1.0, 3.5}) {
    // Elliptic equatorial at periapsis: argp is the longitude of periapsis.
    KeplerianElements k = cartesian_to_keplerian(
        vec(rp * std::cos(varpi), rp * std::sin(varpi), 0),
        vec(-vp * std::sin(varpi), vp * std::cos(varpi), 0), kMu);
    CHECK(close(k[0], sma, 1e-13) && close(k[1], ecc, 1e-13));
    CHECK(k[2] == 0.0 && k[3] == 0.0);
    CHECK(angle_error(k[4], varpi) < 1e-12 && angle_error(k[5], 0) < 1e-12);
    k = cartesian_to_keplerian(
        vec(rp * std::cos(varpi), -rp * std::sin(varpi), 0),
        vec(-vp * std::sin(varpi), -vp * std::cos(varpi), 0), kMu);
    CHECK(std::abs(k[2] - kPi) < 1e-15 && k[3] == 0.0);
    CHECK(angle_error(k[4], varpi) < 1e-12 && angle_error(k[5], 0) < 1e-12);
  }

  // General orbit against conserved quantities.
  const Vector3 r = vec(6.8e6, 1.2e6, -0.9e6);
  const Vector3 v = vec(-1.1e3, 6.9e3, 2.3e3);
  OrbitalState general(r, v, 2451545.0);
  const KeplerianElements k = general.to_keplerian();
  const Vector3 h = r.cross(v);
  CHECK(close(k[0], 1.0 / (2.0 / r.norm() - v.squaredNorm() / kMu), 1e-13));
  CHECK(close(k[1], std::sqrt(1.0 - h.squaredNorm() / (kMu * k[0])), 1e-12));
  CHECK(std::abs(k[2] - std::acos(h[2] / h.norm())) < 1e-14);
  CHECK(close(r.norm(), h.squaredNorm() / kMu / (1.0 + k[1] * std::cos(k[5])),
              1e-12));
  CHECK((r.dot(v) > 0) == (k[5] > 0 && k[5] < kPi));
  // Custom mu: the same circular speed about 4 mu gives a = r / 1.75.
  OrbitalState circular(vec(a, 0, 0), vec(0, vc, 0), 2451545.0);
  CHECK(close(circular.to_keplerian(4 * kMu)[0], a / 1.75, 1e-13));

  const Vector3 rx = vec(7e6, 0, 0);
  expect_throw<std::invalid_argument>(
      [&] { (void)cartesian_to_keplerian(rx, vec(3e3, 0, 0), kMu); });
  expect_throw<std::invalid_argument>([&] {
    (void)cartesian_to_keplerian(rx, vec(0, std::sqrt(2 * kMu / 7e6), 0), kMu);
  });
  expect_throw<std::invalid_argument>(
      [&] { (void)cartesian_to_keplerian(rx, vec(0, 1.2e4, 0), kMu); });
  expect_throw<std::invalid_argument>(
      [&] { (void)cartesian_to_keplerian(vec(0, 0, 0), vec(0, 7.5e3, 0), kMu); });
  for (double mu : {0.0, -kMu, std::numeric_limits<double>::quiet_NaN()}) {
    expect_throw<std::invalid_argument>(
        [&] { (void)cartesian_to_keplerian(rx, vec(0, 7.5e3, 0), mu); });
  }
}

// from_keplerian -> to_keplerian returns the elements of a regular orbit.
void test_round_trip() {
  const KeplerianElements in = elements_of(7.2e6, 0.3, 1.1, 4.0, 2.2, 5.9);
  OrbitalState orbit(std::nullopt, std::nullopt, 2451545.0, in);
  const KeplerianElements out = orbit.to_keplerian();
  CHECK(close(out[0], in[0], 1e-12) && close(out[1], in[1], 1e-12));
  for (int k = 2; k < 6; ++k) {
    CHECK(angle_error(out[k], in[k]) < 1e-10);
  }
}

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

  // Circular equatorial orbit: position [a, 0, 0] and velocity
  // [0, sqrt(mu/a), 0] with mu = 3.986004415e14 m^3/s^2 and a = 7e6 m.
  KeplerianElements circular;
  circular << 7e6, 0.0, 0.0, 0.0, 0.0, 0.0;
  OrbitalState kep_orbit(std::nullopt, std::nullopt, 2451545.0, circular);
  const Vector3 kep_pos = kep_orbit.cartesian_position();
  const Vector3 kep_vel = kep_orbit.cartesian_velocity();
  CHECK(std::abs(kep_pos[0] - 7e6) < 1e-6 && kep_pos[1] == 0 && kep_pos[2] == 0);
  CHECK(kep_vel[0] == 0 && std::abs(kep_vel[1] - 7546.053287267836) < 1e-6 &&
        kep_vel[2] == 0);

  // General elements, cross-checked against the Python backend reference.
  KeplerianElements general;
  general << 7000, 0.01, 0.2, 0.3, 0.4, 0.5;
  OrbitalState gen_orbit(std::nullopt, std::nullopt, 2451545.0, general);
  const Vector3 gen_pos = gen_orbit.cartesian_position();
  const Vector3 gen_vel = gen_orbit.cartesian_velocity();
  const std::array<double, 3> ref_pos{2546.20293391, 6363.36885215,
                                      1079.77636529};
  const std::array<double, 3> ref_vel{-223071.53302689, 85431.21452227,
                                      29907.37282828};
  for (int k = 0; k < 3; ++k) {
    CHECK(std::abs(gen_pos[k] - ref_pos[k]) <= 1e-6 * std::max(1.0, std::abs(ref_pos[k])));
    CHECK(std::abs(gen_vel[k] - ref_vel[k]) <= 1e-6 * std::max(1.0, std::abs(ref_vel[k])));
  }

  // Invalid elements raise on access.
  KeplerianElements negative_ecc;
  negative_ecc << 7e6, -0.1, 0.0, 0.0, 0.0, 0.0;
  OrbitalState bad_orbit(std::nullopt, std::nullopt, 2451545.0, negative_ecc);
  expect_throw<std::invalid_argument>([&] { (void)bad_orbit.cartesian_position(); });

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

  test_keplerian_to_cartesian();
  test_cartesian_to_keplerian();
  test_round_trip();
}
